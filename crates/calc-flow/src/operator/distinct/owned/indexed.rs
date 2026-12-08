//! Low-cardinality Int64 history retains every input row as a dictionary ID.

use std::sync::Arc;

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{Int64Array, Int64Builder},
        datatypes::SchemaRef,
        record_batch::RecordBatch,
    },
    execution::memory_pool::{MemoryPool, MemoryReservation},
};
use hashbrown::HashTable;

use crate::{Batch, BatchMetadata, JsonMap, Result};

use super::{
    OwnedBatch, add, align, check_row, error, mul,
    packed::{PackedMetadata, PackedTail, materialization_bound},
    reserve, reserve_copy_metadata, validate_backing,
};

pub(in crate::operator::distinct) const INDEX_PROBE_ROWS: usize = 256;
const PROBE_KEYS: usize = INDEX_PROBE_ROWS / 3;
const MAX_KEYS: usize = 128;
const NULL_ID: u8 = u8::MAX;
// The fixed-capacity byte index, Int64 values and the owning descriptor.
const INDEX_BYTES: usize = 4096;

pub(in crate::operator::distinct) struct IndexedHistory {
    lookup: Lookup,
    rows: Vec<u8>,
    rows_lease: MemoryReservation,
    metadata: PackedMetadata,
    _index_lease: MemoryReservation,
}

struct Lookup {
    entries: HashTable<u8>,
    values: Vec<i64>,
    hash: RandomState,
    has_null: bool,
}

#[derive(Clone, Copy)]
struct LookupCut {
    keys: usize,
    has_null: bool,
}

#[derive(Clone, Copy)]
enum Materialize<'a> {
    History {
        suffix: &'a [Option<i64>],
        metadata: &'a BatchMetadata,
    },
    Final(&'a str),
}

struct Materialization {
    rows: usize,
    data_lease: MemoryReservation,
    metadata: BatchMetadata,
    metadata_lease: MemoryReservation,
}

impl IndexedHistory {
    pub(in crate::operator::distinct) fn admitted_shape(raw: &Batch, key: usize) -> Result<bool> {
        let [record] = raw.table_payload()?.batches() else {
            return Ok(false);
        };
        let mut prefix = [None; INDEX_PROBE_ROWS];
        let array = int64(record, key)?;
        if array.len() < prefix.len() {
            return Ok(false);
        }
        for (slot, value) in prefix.iter_mut().zip(array.iter()) {
            *slot = value;
        }
        prefix.sort_unstable();
        Ok(prefix.windows(2).filter(|pair| pair[0] != pair[1]).count() < PROBE_KEYS)
    }

    pub(in crate::operator::distinct) fn first(
        raw: &Batch,
        key: usize,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<Self>> {
        let index_lease = reserve(pool, INDEX_BYTES, "Int64 history dictionary")?;
        let mut lookup = Lookup::new()?;
        let metadata = PackedMetadata::capture(raw.metadata(), pool)?;
        let (mut rows, rows_lease) = replace_rows(&[], raw.num_rows(), pool)?;
        if !lookup.append(raw, key, &mut rows, check)? {
            return Ok(None);
        }
        Ok(Some(Self {
            lookup,
            rows,
            rows_lease,
            metadata,
            _index_lease: index_lease,
        }))
    }

    pub(in crate::operator::distinct) fn append(
        &mut self,
        raw: &Batch,
        key: usize,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<bool> {
        let metadata = self.metadata.replacement(raw.metadata(), pool)?;
        let old_len = self.rows.len();
        let required = add(old_len, raw.num_rows())?;
        let mut replacement = (required > self.rows.capacity())
            .then(|| replace_rows(&self.rows, required, pool))
            .transpose()?;
        let rows = replacement
            .as_mut()
            .map_or(&mut self.rows, |(rows, _)| rows);
        let cut = self.lookup.cut();
        let accepted = self.lookup.append(raw, key, rows, check);
        if !matches!(accepted, Ok(true)) {
            rows.truncate(old_len);
            self.lookup.rewind(cut);
            return accepted;
        }
        if let Some((rows, lease)) = replacement {
            self.rows = rows;
            self.rows_lease = lease;
        }
        self.metadata.install(metadata, raw.metadata());
        Ok(true)
    }

    pub(in crate::operator::distinct) fn history(
        &self,
        packed: Option<&PackedTail>,
        schema: &SchemaRef,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<OwnedBatch> {
        let (suffix, metadata) = packed.map_or(
            (&[][..], &self.metadata.envelope),
            PackedTail::history_parts,
        );
        self.materialize(
            Materialize::History { suffix, metadata },
            schema,
            pool,
            check,
        )
    }

    pub(in crate::operator::distinct) fn final_result(
        &self,
        name: &str,
        schema: &SchemaRef,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<OwnedBatch> {
        self.materialize(Materialize::Final(name), schema, pool, check)
    }

    fn materialize(
        &self,
        mode: Materialize<'_>,
        schema: &SchemaRef,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<OwnedBatch> {
        check()?;
        let plan = self.materialization_plan(mode, schema, pool)?;
        let array = self.materialize_values(mode, plan.rows, check)?;
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)])
            .map_err(error)
            .and_then(|record| Batch::table(vec![record], plan.metadata))?;
        validate_backing(&batch, plan.data_lease.size()).and_then(|()| check())?;
        Ok(OwnedBatch {
            batch,
            data_lease: plan.data_lease,
            metadata_lease: plan.metadata_lease,
        })
    }

    fn materialization_plan(
        &self,
        mode: Materialize<'_>,
        schema: &SchemaRef,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Materialization> {
        let (rows, has_null) = self.materialization_shape(mode)?;
        let data_lease = reserve(
            pool,
            materialization_bound(schema, rows, has_null)?,
            "normalization/schema",
        )?;
        let (metadata, metadata_lease) = Self::materialization_metadata(mode, pool)?;
        Ok(Materialization {
            rows,
            data_lease,
            metadata,
            metadata_lease,
        })
    }

    fn materialization_shape(&self, mode: Materialize<'_>) -> Result<(usize, bool)> {
        let has_null = self.lookup.has_null;
        match mode {
            Materialize::History { suffix, .. } => Ok((
                add(self.rows.len(), suffix.len())?,
                has_null || suffix.iter().any(Option::is_none),
            )),
            Materialize::Final(_) => {
                Ok((self.lookup.values.len() + usize::from(has_null), has_null))
            }
        }
    }

    fn materialization_metadata(
        mode: Materialize<'_>,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<(BatchMetadata, MemoryReservation)> {
        match mode {
            Materialize::History { metadata, .. } => {
                let lease = reserve_copy_metadata(metadata, pool)?;
                Ok((metadata.clone(), lease))
            }
            Materialize::Final(name) => {
                let lease = reserve(
                    pool,
                    add(4096, mul(name.len(), 12)?)?,
                    "normalization metadata",
                )?;
                Ok((BatchMetadata::new(name, 0, JsonMap::new())?, lease))
            }
        }
    }

    fn materialize_values(
        &self,
        mode: Materialize<'_>,
        count: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Int64Array> {
        let mut values = Int64Builder::with_capacity(count);
        match mode {
            Materialize::History { suffix, .. } => {
                let prefix = self
                    .rows
                    .iter()
                    .map(|&id| (id != NULL_ID).then(|| self.lookup.values[usize::from(id)]));
                for (row, value) in prefix.chain(suffix.iter().copied()).enumerate() {
                    check_row(row, check)?;
                    values.append_option(value);
                }
            }
            Materialize::Final(_) => {
                for &value in &self.lookup.values {
                    values.append_value(value);
                }
                if self.lookup.has_null {
                    values.append_null();
                }
            }
        }
        Ok(values.finish())
    }
}

impl Lookup {
    fn new() -> Result<Self> {
        let entries = HashTable::with_capacity(MAX_KEYS);
        let values = Vec::with_capacity(MAX_KEYS);
        let allocation_bytes = add(
            entries.allocation_size(),
            mul(values.capacity(), size_of::<i64>())?,
        )?;
        if add(allocation_bytes, size_of::<IndexedHistory>())? > INDEX_BYTES {
            return Err(error("Int64 history dictionary exceeded its prepaid bound"));
        }
        Ok(Self {
            entries,
            values,
            hash: RandomState::new(),
            has_null: false,
        })
    }

    fn cut(&self) -> LookupCut {
        LookupCut {
            keys: self.values.len(),
            has_null: self.has_null,
        }
    }

    fn rewind(&mut self, cut: LookupCut) {
        if self.values.len() > cut.keys {
            self.values.truncate(cut.keys);
            // Clearing preserves the prepaid capacity without accumulating tombstones.
            self.entries.clear();
            for (id, value) in self.values.iter().enumerate() {
                let id = u8::try_from(id).expect("bounded dictionary ID");
                self.entries
                    .insert_unique(self.hash.hash_one(value), id, |id| {
                        self.hash.hash_one(self.values[usize::from(*id)])
                    });
            }
        }
        self.has_null = cut.has_null;
    }

    fn append(
        &mut self,
        raw: &Batch,
        key: usize,
        rows: &mut Vec<u8>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<bool> {
        for record in raw.table_payload()?.batches() {
            for (row, value) in int64(record, key)?.iter().enumerate() {
                check_row(row, check)?;
                let Some(id) = self.encode(value) else {
                    return Ok(false);
                };
                rows.push(id);
            }
        }
        check()?;
        Ok(true)
    }

    fn encode(&mut self, value: Option<i64>) -> Option<u8> {
        let Some(value) = value else {
            self.has_null = true;
            return Some(NULL_ID);
        };
        let hash = self.hash.hash_one(value);
        if let Some(id) = self
            .entries
            .find(hash, |id| self.values[usize::from(*id)] == value)
        {
            return Some(*id);
        }
        if self.values.len() == MAX_KEYS {
            return None;
        }
        let id = u8::try_from(self.values.len()).expect("bounded dictionary ID");
        self.values.push(value);
        self.entries.insert_unique(hash, id, |id| {
            self.hash.hash_one(self.values[usize::from(*id)])
        });
        Some(id)
    }
}

fn int64(record: &RecordBatch, key: usize) -> Result<&Int64Array> {
    record
        .column(key)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| error("indexed history expected an Int64 key"))
}

fn replace_rows(
    prefix: &[u8],
    required: usize,
    pool: &Arc<dyn MemoryPool>,
) -> Result<(Vec<u8>, MemoryReservation)> {
    let capacity = required
        .checked_next_power_of_two()
        .ok_or_else(|| error("Int64 history capacity overflow"))?;
    let capacity = align(capacity)?;
    let lease = reserve(pool, capacity, "Int64 history rows")?;
    let mut rows = Vec::with_capacity(capacity);
    rows.extend_from_slice(prefix);
    Ok((rows, lease))
}
