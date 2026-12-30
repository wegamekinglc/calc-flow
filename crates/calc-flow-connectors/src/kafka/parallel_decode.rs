//! Persistent multi-core decode worker pool for high-throughput Kafka
//! ready-batching (`decode_concurrency > 1`).
//!
//! Uses a hybrid spin-then-park wakeup protocol (0% idle CPU, sub-microsecond
//! burst wakeup) in 100% safe Rust (`unsafe_code = "forbid"`). The caller
//! decodes chunk 0 directly from borrowed slices while `workers - 1` warm
//! background threads decode chunks `1..K` from one reused contiguous slab.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use calc_flow::ArrowFieldSpec;

use super::avro::{AvroGroupDecoder, Reader as AvroReader, Writer as AvroWriter};
use crate::fixed_json::FixedGroupDecoder;
use crate::protobuf::{ProtoGroupDecoder, ProtobufCodec};

pub(super) const PARALLEL_MIN_MESSAGES: usize = 128;
const WORKER_SPIN_ITERS: usize = 2048;

type ChunkOutcome = Option<(RecordBatch, Vec<usize>)>;

enum JobKind {
    FixedJson {
        schema: SchemaRef,
        max_rows: usize,
    },
    Protobuf {
        codec: ProtobufCodec,
        spec: Arc<[ArrowFieldSpec]>,
        max_rows: usize,
    },
    Avro {
        reader: Arc<AvroReader>,
        writer: Arc<AvroWriter>,
        max_rows: usize,
        byte_limit: usize,
    },
}

struct DispatchData {
    slab: Arc<Vec<u8>>,
    ranges: Arc<Vec<(usize, usize)>>,
    kind: Arc<JobKind>,
    chunk_bounds: Vec<(usize, usize)>,
}

struct PoolShared {
    generation: AtomicU64,
    remaining: AtomicUsize,
    parked: AtomicUsize,
    shutdown: AtomicBool,
    job: Mutex<Option<Arc<DispatchData>>>,
    results: Box<[Mutex<ChunkOutcome>]>,
    park_lock: Mutex<()>,
    work_ready: Condvar,
    done_lock: Mutex<()>,
    done_ready: Condvar,
}

struct WorkerLocal {
    fixed: Option<FixedGroupDecoder>,
    proto: Option<ProtoGroupDecoder>,
    avro: Option<AvroGroupDecoder>,
}

impl WorkerLocal {
    const fn new() -> Self {
        Self {
            fixed: None,
            proto: None,
            avro: None,
        }
    }

    fn run_borrowed(&mut self, payloads: &[&[u8]], kind: &JobKind) -> ChunkOutcome {
        match kind {
            JobKind::FixedJson { schema, max_rows } => {
                self.run_fixed_borrowed(payloads, schema, *max_rows)
            }
            JobKind::Protobuf {
                codec,
                spec,
                max_rows,
            } => self.run_proto_borrowed(payloads, codec, spec, *max_rows),
            JobKind::Avro {
                reader,
                writer,
                max_rows,
                byte_limit,
            } => self.run_avro_borrowed(payloads, reader, writer, *max_rows, *byte_limit),
        }
    }

    fn run_fixed_borrowed(
        &mut self,
        payloads: &[&[u8]],
        schema: &SchemaRef,
        max_rows: usize,
    ) -> ChunkOutcome {
        let mut decoder = self
            .fixed
            .take()
            .or_else(|| FixedGroupDecoder::new(schema, max_rows))?;
        let mut rem = max_rows;
        let mut row_counts = Vec::with_capacity(payloads.len());
        for &payload in payloads {
            let rows = decoder.push_payload(payload, schema, rem)?;
            rem = rem.checked_sub(rows)?;
            row_counts.push(rows);
        }
        let batch = decoder.flush()?;
        self.fixed = Some(decoder);
        Some((batch, row_counts))
    }

    fn run_proto_borrowed(
        &mut self,
        payloads: &[&[u8]],
        codec: &ProtobufCodec,
        spec: &[ArrowFieldSpec],
        max_rows: usize,
    ) -> ChunkOutcome {
        let mut decoder = self
            .proto
            .take()
            .or_else(|| codec.group_decoder(spec, max_rows).ok())?;
        for &payload in payloads {
            decoder.push_payload(payload).ok()?;
        }
        let batch = decoder.flush()?;
        self.proto = Some(decoder);
        Some((batch, vec![1; payloads.len()]))
    }

    fn take_avro_decoder(
        &mut self,
        reader: &Arc<AvroReader>,
        max_rows: usize,
    ) -> Option<AvroGroupDecoder> {
        let cached = self
            .avro
            .take()
            .filter(|dec| Arc::ptr_eq(dec.reader(), reader));
        cached.or_else(|| AvroGroupDecoder::new(Arc::clone(reader), max_rows).ok())
    }

    fn run_avro_borrowed(
        &mut self,
        payloads: &[&[u8]],
        reader: &Arc<AvroReader>,
        writer: &AvroWriter,
        max_rows: usize,
        byte_limit: usize,
    ) -> ChunkOutcome {
        let mut decoder = self.take_avro_decoder(reader, max_rows)?;
        for &payload in payloads {
            decoder.push_record(writer, payload, byte_limit).ok()?;
        }
        let batch = decoder.flush()?;
        self.avro = Some(decoder);
        Some((batch, vec![1; payloads.len()]))
    }

    fn run_chunk(
        &mut self,
        slab: &[u8],
        ranges: &[(usize, usize)],
        kind: &JobKind,
    ) -> ChunkOutcome {
        match kind {
            JobKind::FixedJson { schema, max_rows } => {
                self.run_fixed_chunk(slab, ranges, schema, *max_rows)
            }
            JobKind::Protobuf {
                codec,
                spec,
                max_rows,
            } => self.run_proto_chunk(slab, ranges, codec, spec, *max_rows),
            JobKind::Avro {
                reader,
                writer,
                max_rows,
                byte_limit,
            } => self.run_avro_chunk(slab, ranges, reader, writer, *max_rows, *byte_limit),
        }
    }

    fn run_fixed_chunk(
        &mut self,
        slab: &[u8],
        ranges: &[(usize, usize)],
        schema: &SchemaRef,
        max_rows: usize,
    ) -> ChunkOutcome {
        let mut decoder = self
            .fixed
            .take()
            .or_else(|| FixedGroupDecoder::new(schema, max_rows))?;
        let mut rem = max_rows;
        let mut row_counts = Vec::with_capacity(ranges.len());
        for &(start, end) in ranges {
            let rows = decoder.push_payload(&slab[start..end], schema, rem)?;
            rem = rem.checked_sub(rows)?;
            row_counts.push(rows);
        }
        let batch = decoder.flush()?;
        self.fixed = Some(decoder);
        Some((batch, row_counts))
    }

    fn run_proto_chunk(
        &mut self,
        slab: &[u8],
        ranges: &[(usize, usize)],
        codec: &ProtobufCodec,
        spec: &[ArrowFieldSpec],
        max_rows: usize,
    ) -> ChunkOutcome {
        let mut decoder = self
            .proto
            .take()
            .or_else(|| codec.group_decoder(spec, max_rows).ok())?;
        for &(start, end) in ranges {
            decoder.push_payload(&slab[start..end]).ok()?;
        }
        let batch = decoder.flush()?;
        self.proto = Some(decoder);
        Some((batch, vec![1; ranges.len()]))
    }

    fn run_avro_chunk(
        &mut self,
        slab: &[u8],
        ranges: &[(usize, usize)],
        reader: &Arc<AvroReader>,
        writer: &AvroWriter,
        max_rows: usize,
        byte_limit: usize,
    ) -> ChunkOutcome {
        let mut decoder = self.take_avro_decoder(reader, max_rows)?;
        for &(start, end) in ranges {
            decoder
                .push_record(writer, &slab[start..end], byte_limit)
                .ok()?;
        }
        let batch = decoder.flush()?;
        self.avro = Some(decoder);
        Some((batch, vec![1; ranges.len()]))
    }
}

fn wait_next_generation(shared: &PoolShared, seen_gen: u64) -> Option<u64> {
    for _ in 0..WORKER_SPIN_ITERS {
        let current = shared.generation.load(Ordering::Acquire);
        if current != seen_gen {
            return Some(current);
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return None;
        }
        std::hint::spin_loop();
    }
    park_until_generation(shared, seen_gen)
}

fn park_until_generation(shared: &PoolShared, seen_gen: u64) -> Option<u64> {
    shared.parked.fetch_add(1, Ordering::AcqRel);
    let mut guard = shared.park_lock.lock().expect("decode pool park lock");
    loop {
        let current = shared.generation.load(Ordering::Acquire);
        if current != seen_gen {
            drop(guard);
            shared.parked.fetch_sub(1, Ordering::AcqRel);
            return Some(current);
        }
        if shared.shutdown.load(Ordering::Acquire) {
            drop(guard);
            shared.parked.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        guard = shared.work_ready.wait(guard).expect("decode pool condvar");
    }
}

fn worker_loop(worker_id: usize, shared: &PoolShared) {
    let mut local = WorkerLocal::new();
    let mut seen_gen = 0_u64;
    while let Some(next_gen) = wait_next_generation(shared, seen_gen) {
        seen_gen = next_gen;
        let data = shared.job.lock().expect("decode pool job lock").clone();
        if let Some(data) = data
            && let Some(&(s, e)) = data.chunk_bounds.get(worker_id)
        {
            let outcome = local.run_chunk(&data.slab, &data.ranges[s..e], &data.kind);
            *shared.results[worker_id].lock().expect("worker slot lock") = outcome;
            drop(data);
            if shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = shared.done_lock.lock().expect("decode pool done lock");
                shared.done_ready.notify_one();
            }
        }
    }
}

pub(crate) struct DecodePool {
    total_lanes: usize,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    caller_local: WorkerLocal,
    slab: Arc<Vec<u8>>,
    ranges: Arc<Vec<(usize, usize)>>,
}

impl DecodePool {
    pub(crate) fn new(concurrency: usize) -> Self {
        let total_lanes = concurrency.clamp(2, 16);
        let bg_workers = total_lanes - 1;
        let results: Vec<Mutex<ChunkOutcome>> = (0..bg_workers).map(|_| Mutex::new(None)).collect();
        let shared = Arc::new(PoolShared {
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: Mutex::new(None),
            results: results.into_boxed_slice(),
            park_lock: Mutex::new(()),
            work_ready: Condvar::new(),
            done_lock: Mutex::new(()),
            done_ready: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(bg_workers);
        for id in 0..bg_workers {
            let s = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || worker_loop(id, &s)));
        }
        Self {
            total_lanes,
            shared,
            handles,
            caller_local: WorkerLocal::new(),
            slab: Arc::new(Vec::new()),
            ranges: Arc::new(Vec::new()),
        }
    }

    pub(crate) fn decode_fixed_json(
        &mut self,
        schema: &SchemaRef,
        payloads: &[&[u8]],
        max_rows: usize,
        byte_budget: usize,
    ) -> Option<(Vec<RecordBatch>, Vec<usize>)> {
        let kind = Arc::new(JobKind::FixedJson {
            schema: Arc::clone(schema),
            max_rows,
        });
        self.dispatch(payloads, &kind, max_rows, byte_budget)
    }

    pub(crate) fn decode_protobuf(
        &mut self,
        codec: &ProtobufCodec,
        spec: &[ArrowFieldSpec],
        payloads: &[&[u8]],
        max_rows: usize,
        byte_budget: usize,
    ) -> Option<(Vec<RecordBatch>, Vec<usize>)> {
        let kind = Arc::new(JobKind::Protobuf {
            codec: codec.clone(),
            spec: Arc::from(spec),
            max_rows,
        });
        self.dispatch(payloads, &kind, max_rows, byte_budget)
    }

    pub(crate) fn decode_avro(
        &mut self,
        reader: &Arc<AvroReader>,
        writer: &Arc<AvroWriter>,
        bodies: &[&[u8]],
        max_rows: usize,
        byte_budget: usize,
    ) -> Option<(Vec<RecordBatch>, Vec<usize>)> {
        let kind = Arc::new(JobKind::Avro {
            reader: Arc::clone(reader),
            writer: Arc::clone(writer),
            max_rows,
            byte_limit: byte_budget,
        });
        self.dispatch(bodies, &kind, max_rows, byte_budget)
    }

    fn dispatch(
        &mut self,
        payloads: &[&[u8]],
        kind: &Arc<JobKind>,
        max_rows: usize,
        byte_budget: usize,
    ) -> Option<(Vec<RecordBatch>, Vec<usize>)> {
        let lanes = self.total_lanes.min(payloads.len().div_ceil(64)).max(1);
        let bounds = split_bounds(payloads.len(), lanes);
        let (c0_start, c0_end) = bounds[0];
        let bg_count = lanes - 1;
        if bg_count > 0 {
            self.launch_background(&payloads[c0_end..], Arc::clone(kind), &bounds[1..], c0_end);
        }
        // Caller decodes chunk 0 directly from borrowed slices (zero memcpy!).
        let first = self
            .caller_local
            .run_borrowed(&payloads[c0_start..c0_end], kind);
        if bg_count > 0 {
            self.wait_background();
        }
        self.collect_all(first, bg_count, payloads.len(), max_rows, byte_budget)
    }

    fn launch_background(
        &mut self,
        tail_payloads: &[&[u8]],
        kind: Arc<JobKind>,
        tail_bounds: &[(usize, usize)],
        base_offset: usize,
    ) {
        self.pack_tail(tail_payloads);
        let bg_bounds: Vec<(usize, usize)> = tail_bounds
            .iter()
            .map(|&(s, e)| (s - base_offset, e - base_offset))
            .collect();
        let dispatch = Arc::new(DispatchData {
            slab: Arc::clone(&self.slab),
            ranges: Arc::clone(&self.ranges),
            kind,
            chunk_bounds: bg_bounds,
        });
        *self.shared.job.lock().expect("decode pool job lock") = Some(dispatch);
        self.shared
            .remaining
            .store(tail_bounds.len(), Ordering::Release);
        self.shared.generation.fetch_add(1, Ordering::AcqRel);
        if self.shared.parked.load(Ordering::Acquire) > 0 {
            let _guard = self.shared.park_lock.lock().expect("decode pool park lock");
            self.shared.work_ready.notify_all();
        }
    }

    fn pack_tail(&mut self, payloads: &[&[u8]]) {
        let total_bytes: usize = payloads.iter().map(|p| p.len()).sum();
        let slab = Arc::make_mut(&mut self.slab);
        slab.clear();
        slab.reserve(total_bytes);
        let ranges = Arc::make_mut(&mut self.ranges);
        ranges.clear();
        ranges.reserve(payloads.len());
        for payload in payloads {
            let start = slab.len();
            slab.extend_from_slice(payload);
            ranges.push((start, slab.len()));
        }
    }

    fn wait_background(&mut self) {
        for _ in 0..64 {
            if self.shared.remaining.load(Ordering::Acquire) == 0 {
                *self.shared.job.lock().expect("decode pool job lock") = None;
                return;
            }
            std::hint::spin_loop();
        }
        let guard = self.shared.done_lock.lock().expect("decode pool done lock");
        let _guard = self
            .shared
            .done_ready
            .wait_while(guard, |()| {
                self.shared.remaining.load(Ordering::Acquire) != 0
            })
            .expect("decode pool done condvar");
        *self.shared.job.lock().expect("decode pool job lock") = None;
    }

    fn collect_all(
        &self,
        first: ChunkOutcome,
        bg_count: usize,
        msg_count: usize,
        max_rows: usize,
        byte_budget: usize,
    ) -> Option<(Vec<RecordBatch>, Vec<usize>)> {
        let mut batches = Vec::with_capacity(bg_count + 1);
        let mut row_counts = Vec::with_capacity(msg_count);
        let mut total_rows = 0_usize;
        let mut total_bytes = 0_usize;
        append_outcome(
            first?,
            &mut batches,
            &mut row_counts,
            &mut total_rows,
            &mut total_bytes,
            max_rows,
            byte_budget,
        )?;
        for slot in self.shared.results.iter().take(bg_count) {
            let outcome = slot.lock().expect("worker slot lock").take()?;
            append_outcome(
                outcome,
                &mut batches,
                &mut row_counts,
                &mut total_rows,
                &mut total_bytes,
                max_rows,
                byte_budget,
            )?;
        }
        Some((batches, row_counts))
    }
}

impl Drop for DecodePool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _guard = self.shared.park_lock.lock().expect("decode pool park lock");
            self.shared.work_ready.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn append_outcome(
    (batch, counts): (RecordBatch, Vec<usize>),
    batches: &mut Vec<RecordBatch>,
    row_counts: &mut Vec<usize>,
    total_rows: &mut usize,
    total_bytes: &mut usize,
    max_rows: usize,
    byte_budget: usize,
) -> Option<()> {
    *total_rows = total_rows.checked_add(batch.num_rows())?;
    *total_bytes = total_bytes.checked_add(batch.get_array_memory_size())?;
    if *total_rows > max_rows || *total_bytes > byte_budget {
        return None;
    }
    batches.push(batch);
    row_counts.extend(counts);
    Some(())
}

fn split_bounds(total: usize, chunks: usize) -> Vec<(usize, usize)> {
    let mut bounds = Vec::with_capacity(chunks);
    let base = total / chunks;
    let rem = total % chunks;
    let mut start = 0_usize;
    for i in 0..chunks {
        let len = base + usize::from(i < rem);
        bounds.push((start, start + len));
        start += len;
    }
    bounds
}

#[cfg(test)]
mod tests {
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;

    #[test]
    fn decode_pool_preserves_exact_fifo_order_and_fails_closed_on_bad_chunk() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let msgs: Vec<Vec<u8>> = (0..256)
            .map(|i| format!("{{\"id\":{i},\"tag\":\"t{i}\"}}").into_bytes())
            .collect();
        let refs: Vec<&[u8]> = msgs.iter().map(Vec::as_slice).collect();
        let mut pool = DecodePool::new(4);

        // Run twice to exercise warm worker decoder reuse & Arc::make_mut slab reuse.
        for _ in 0..2 {
            let (batches, counts) = pool
                .decode_fixed_json(&schema, &refs, 1024, 8 * 1024 * 1024)
                .unwrap();
            assert_eq!(counts.len(), 256);
            assert!(counts.iter().all(|&c| c == 1));
            let ids: Vec<i64> = batches
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            let expected: Vec<i64> = (0..256).collect();
            assert_eq!(ids, expected);
        }

        // Poison record returns None so ReadyBatching replays safely.
        let mut bad_refs = refs.clone();
        bad_refs[200] = b"{\"id\":\"bad\"}";
        assert!(
            pool.decode_fixed_json(&schema, &bad_refs, 1024, 8 * 1024 * 1024)
                .is_none()
        );
        // Tight row/byte budget fails closed cleanly.
        assert!(
            pool.decode_fixed_json(&schema, &refs, 100, 8 * 1024 * 1024)
                .is_none()
        );
    }

    #[test]
    fn decode_pool_handles_protobuf_and_wakes_parked_workers() {
        let dir = tempfile::tempdir().unwrap();
        let path = crate::protobuf::fixtures::write_descriptor_set(dir.path());
        let codec = ProtobufCodec::new(
            crate::protobuf::IDENTITY_VERSION,
            &path,
            crate::protobuf::fixtures::ORDER_MESSAGE,
        )
        .unwrap();
        let spec = vec![
            ArrowFieldSpec {
                name: "id".into(),
                data_type: "int64".into(),
                nullable: false,
            },
            ArrowFieldSpec {
                name: "label".into(),
                data_type: "string".into(),
                nullable: false,
            },
        ];
        let msgs: Vec<Vec<u8>> = (0..160)
            .map(|i| {
                crate::protobuf::fixtures::order_payload(&[
                    ("id", prost_reflect::Value::I64(i)),
                    ("label", prost_reflect::Value::String(format!("v{i}"))),
                ])
            })
            .collect();
        let refs: Vec<&[u8]> = msgs.iter().map(Vec::as_slice).collect();
        let mut pool = DecodePool::new(3);
        // Brief sleep lets workers transition from spin into Condvar park.
        std::thread::sleep(std::time::Duration::from_millis(5));
        let (batches, counts) = pool
            .decode_protobuf(&codec, &spec, &refs, 256, 8 * 1024 * 1024)
            .unwrap();
        assert_eq!(counts.len(), 160);
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 160);
    }

    #[test]
    fn decode_pool_handles_avro_in_fifo_order_and_fails_closed_on_poison() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let reader = Arc::new(AvroReader::new(schema, std::collections::BTreeMap::new()).unwrap());
        let writer = Arc::new(
            reader
                .compile(
                    "Event",
                    r#"{"type":"record","name":"Event","fields":[{"name":"id","type":"long"},{"name":"tag","type":["null","string"]}]}"#,
                )
                .unwrap(),
        );
        let encode_zigzag = |v: i64| -> Vec<u8> {
            let mut zz = ((v << 1) ^ (v >> 63)).cast_unsigned();
            let mut out = Vec::new();
            loop {
                let mut byte = (zz & 0x7f) as u8;
                zz >>= 7;
                if zz != 0 {
                    byte |= 0x80;
                }
                out.push(byte);
                if zz == 0 {
                    break;
                }
            }
            out
        };
        let msgs: Vec<Vec<u8>> = (0..192_i64)
            .map(|i| {
                let mut buf = encode_zigzag(i);
                let tag = format!("t{i}");
                buf.extend_from_slice(&encode_zigzag(1)); // string branch
                buf.extend_from_slice(&encode_zigzag(i64::try_from(tag.len()).unwrap()));
                buf.extend_from_slice(tag.as_bytes());
                buf
            })
            .collect();
        let refs: Vec<&[u8]> = msgs.iter().map(Vec::as_slice).collect();
        let mut pool = DecodePool::new(4);
        for _ in 0..2 {
            let (batches, counts) = pool
                .decode_avro(&reader, &writer, &refs, 256, 8 * 1024 * 1024)
                .unwrap();
            assert_eq!(counts.len(), 192);
            let ids: Vec<i64> = batches
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            let expected: Vec<i64> = (0..192).collect();
            assert_eq!(ids, expected);
        }
        // Corrupt message returns None so ReadyBatching isolates valid prefix 0..k.
        let mut bad_refs = refs.clone();
        bad_refs[150] = &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
        assert!(
            pool.decode_avro(&reader, &writer, &bad_refs, 256, 8 * 1024 * 1024)
                .is_none()
        );
        // Tight row budget returns None cleanly.
        assert!(
            pool.decode_avro(&reader, &writer, &refs, 100, 8 * 1024 * 1024)
                .is_none()
        );
    }
}
