use calc_flow::{
    Batch, BatchMetadata, CancellationToken, EdgeCollector, JoinStateLimits, JoinTimeBounds,
    JsonMap, OperatorMetadata, StreamJobContext, StreamJoinOperator, StreamJoinSpec,
    StreamOperator, StreamOperatorContext,
};
use calc_flow::{EdgeBudget, StreamCollector};
use datafusion::arrow::{
    array::{Int64Array, TimestampMicrosecondArray},
    datatypes::{DataType, Field, Schema, TimeUnit},
    record_batch::RecordBatch,
};
use std::io::{self, BufRead, Write};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const SEED: usize = 1024;
const PAIRS: usize = SEED * SEED / 4;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("account_id", DataType::Int64, false),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("amount", DataType::Int64, false),
    ]))
}

fn batch(start: usize, n: usize, time: i64) -> Batch {
    let values = (start..start + n).map(|i| i as i64);
    let record = RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from_iter_values(values.clone().map(|v| v % 4))),
            Arc::new(TimestampMicrosecondArray::from(vec![time; n])),
            Arc::new(Int64Array::from_iter_values(values)),
        ],
    )
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

struct Drain {
    rows: usize,
    chunk: usize,
    start: Instant,
    first: Duration,
    wait: Duration,
    slow: bool,
    held: [Option<Batch>; 2],
}

#[async_trait::async_trait]
impl StreamCollector for Drain {
    async fn emit(&mut self, port: &str, batch: Batch) -> calc_flow::Result<()> {
        if self.rows == 0 {
            self.first = self.start.elapsed();
        }
        assert_eq!(port, "output");
        assert_eq!(batch.metadata().sequence(), (self.rows / self.chunk) as u64);
        assert_eq!(batch.num_rows(), self.chunk);
        assert!(batch.estimated_bytes()? <= 48 * self.chunk);
        let table = batch.table_payload()?;
        assert_eq!(table.batches().len(), 1);
        let b = &table.batches()[0];
        let ints = |i| b.column(i).as_any().downcast_ref::<Int64Array>().unwrap();
        let ts = |i| {
            b.column(i)
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .unwrap()
        };
        assert_eq!(b.num_columns(), 6);
        assert!(b.columns().iter().all(|a| a.null_count() == 0));
        let (lk, lt, lv, rk, rt, rv) = (ints(0), ts(1), ints(2), ints(3), ts(4), ints(5));
        for i in 0..self.chunk {
            let row = self.rows + i;
            let right = (row / (SEED / 4)) as i64;
            let left = (row % (SEED / 4)) as i64 * 4 + right % 4;
            assert_eq!(lk.value(i), right % 4);
            assert_eq!(rk.value(i), right % 4);
            assert_eq!(lt.value(i), BASE_TS);
            assert_eq!(rt.value(i), BASE_TS + SECOND);
            assert_eq!(lv.value(i), left);
            assert_eq!(rv.value(i), right);
        }
        if self.slow {
            let wait = Instant::now();
            tokio::task::yield_now().await;
            self.wait += wait.elapsed();
            self.held[(self.rows / self.chunk) % 2] = Some(batch);
        }
        self.rows += self.chunk;
        Ok(())
    }
}

fn fanout(observe: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    let case = std::env::var("JOIN_CASE").unwrap();
    let chunk = if case == "tight" { 64 } else { 4096 };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let job = job();
    let ctx =
        plain_ctx(&job).with_benchmark_output_budget(EdgeBudget::new(chunk, chunk * 48).unwrap());
    let n = if case == "multi" { SEED / 2 } else { SEED };
    let seed = (0..SEED)
        .step_by(n)
        .map(|r| batch(r, n, BASE_TS))
        .collect::<Vec<_>>();
    let right = batch(0, SEED, BASE_TS + SECOND);
    for line in io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut first, mut total, mut wait) = (0, 0, 0);
        let (mut peak, mut allocated) = (0, 0);
        for _ in 0..calls.max(1) {
            let mut op = new_operator();
            let mut edges = EdgeCollector::new(op.output_ports().to_vec());
            for left in &seed {
                rt.block_on(feed(&mut op, &job, &mut edges, "left", left));
            }
            assert!(edges.drain("output").is_empty());
            let mut drain = Drain {
                rows: 0,
                chunk,
                start: Instant::now(),
                first: Duration::ZERO,
                wait: Duration::ZERO,
                slow: case == "slow",
                held: [None, None],
            };
            let mut push = || {
                rt.block_on(op.process_data("right", right.clone(), &ctx, &mut drain))
                    .unwrap()
            };
            if calls == 0 {
                (peak, allocated) = observe(&mut push);
            } else {
                push();
            }
            total += drain.start.elapsed().as_nanos();
            wait += drain.wait.as_nanos();
            first += drain.first.as_nanos();
            assert_eq!(drain.rows, PAIRS);
            let status = op.status();
            assert_eq!(status.emitted_match_rows, PAIRS as u64);
            assert_eq!(status.left.retained_rows, SEED as u64);
            assert_eq!(status.right.retained_rows, SEED as u64);
        }
        println!("{first} {total} {peak} {allocated} {wait}");
        io::stdout().flush().unwrap();
    }
}
