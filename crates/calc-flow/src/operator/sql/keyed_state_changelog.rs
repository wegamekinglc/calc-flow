use super::{State, Transaction, UndoLog};
use crate::Result;
use crate::operator::keyed::{GroupId, MORSEL_ROWS};
use datafusion::arrow::{
    array::{ArrayRef, StringBuilder, new_empty_array},
    compute::concat_batches,
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use std::sync::{Arc, PoisonError};

use super::super::{RETRACT, UPSERT, changelog_operation_bytes, checked_bytes, df_error};

#[derive(Clone, Copy)]
struct Version {
    group: GroupId,
    undo_index: Option<usize>,
}

#[derive(Clone, Copy, Default)]
struct ChangeSize {
    bytes: usize,
    upserts: usize,
    retracts: usize,
}

impl Transaction {
    pub(in crate::operator::sql::incremental) fn change_record(
        &mut self,
        schema: &SchemaRef,
        slots: &[usize],
        mut check: impl FnMut() -> Result<()>,
        charge: impl Fn(usize, usize, usize) -> Result<usize>,
        reserve: impl FnOnce(usize) -> Result<()>,
    ) -> Result<(RecordBatch, ArrayRef)> {
        check()?;
        let mut undo_order: Vec<usize> = (0..self.undo.len()).collect();
        undo_order.sort_unstable_by_key(|&idx| self.undo.groups[idx]);
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let size = self.measure_changes(&state, &undo_order, slots, &mut check, charge)?;
        check()?;
        if size.upserts == 0 {
            return Ok((
                RecordBatch::new_empty(schema.clone()),
                new_empty_array(&DataType::Utf8),
            ));
        }
        reserve(size.bytes)?;
        self.collect_change_records(&state, &undo_order, slots, schema, size, &mut check)
    }

    fn measure_changes(
        &self,
        state: &State,
        undo_order: &[usize],
        slots: &[usize],
        check: &mut dyn FnMut() -> Result<()>,
        charge: impl Fn(usize, usize, usize) -> Result<usize>,
    ) -> Result<ChangeSize> {
        let keys = state.keys.as_ref().expect("grouped changelog keys");
        let mut size = ChangeSize::default();
        self.visit_changes(state, undo_order, slots, check, |change| {
            let retract = usize::from(change.undo_index.is_some());
            let key_bytes = keys.output_charge(&[change.group])?;
            size.bytes = charge(size.bytes, key_bytes, 1 + retract)?;
            size.upserts += 1;
            size.retracts += retract;
            Ok(())
        })?;
        Ok(size)
    }

    fn append_change(
        &self,
        state: &State,
        schema: &SchemaRef,
        change: Version,
        versions: &mut Vec<Version>,
        records: &mut Vec<RecordBatch>,
        operations: &mut StringBuilder,
    ) -> Result<()> {
        flush_if_full(state, &self.undo, schema, change, versions, records)?;
        push_change_version(change, versions, operations);
        Ok(())
    }

    fn collect_change_records(
        &self,
        state: &State,
        undo_order: &[usize],
        slots: &[usize],
        schema: &SchemaRef,
        size: ChangeSize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(RecordBatch, ArrayRef)> {
        let rows = checked_bytes(size.upserts, [(1, size.retracts)], "keyed aggregate")?;
        let tag_bytes = changelog_operation_bytes(size.upserts, size.retracts, "keyed aggregate")?;
        let mut operations = StringBuilder::with_capacity(rows, tag_bytes);
        let mut versions = Vec::with_capacity(rows.min(MORSEL_ROWS));
        let mut records = Vec::new();
        self.visit_changes(state, undo_order, slots, check, |change| {
            self.append_change(
                state,
                schema,
                change,
                &mut versions,
                &mut records,
                &mut operations,
            )
        })?;
        check()?;
        flush_versions(state, &self.undo, schema, &mut versions, &mut records)?;
        let record = concat_change_records(schema, &records)?;
        check()?;
        Ok((record, Arc::new(operations.finish())))
    }

    fn visit_changes(
        &self,
        state: &State,
        undo_order: &[usize],
        slots: &[usize],
        check: &mut dyn FnMut() -> Result<()>,
        mut visit: impl FnMut(Version) -> Result<()>,
    ) -> Result<()> {
        let existing = undo_order.iter().map(|&idx| {
            Result::Ok(Version {
                group: self.undo.groups[idx],
                undo_index: Some(idx),
            })
        });
        // Newly allocated group IDs follow all existing IDs.
        let new = (self.old_groups..state.groups).map(|slot| {
            Ok(Version {
                group: GroupId::new(slot)?,
                undo_index: None,
            })
        });
        for (index, change) in existing.chain(new).enumerate() {
            if index % 128 == 0 {
                check()?;
            }
            let change = change?;
            if change.undo_index.is_none_or(|undo_idx| {
                slots.iter().any(|&slot| {
                    !state.aggregates[slot].result.visible_eq_slot(
                        change.group.index(),
                        &self.undo.results[slot],
                        undo_idx,
                    )
                })
            }) {
                visit(change)?;
            }
        }
        Ok(())
    }
}

fn flush_if_full(
    state: &State,
    undo: &UndoLog,
    schema: &SchemaRef,
    change: Version,
    versions: &mut Vec<Version>,
    records: &mut Vec<RecordBatch>,
) -> Result<()> {
    if versions.len() + 1 + usize::from(change.undo_index.is_some()) > MORSEL_ROWS {
        flush_versions(state, undo, schema, versions, records)?;
    }
    Ok(())
}

fn push_change_version(
    change: Version,
    versions: &mut Vec<Version>,
    operations: &mut StringBuilder,
) {
    if change.undo_index.is_some() {
        versions.push(change);
        operations.append_value(RETRACT);
    }
    versions.push(Version {
        group: change.group,
        undo_index: None,
    });
    operations.append_value(UPSERT);
}

fn concat_change_records(schema: &SchemaRef, records: &[RecordBatch]) -> Result<RecordBatch> {
    match records {
        [only] => Ok(only.clone()),
        _ => concat_batches(schema, records).map_err(|error| df_error("keyed aggregate", error)),
    }
}

fn flush_versions(
    state: &State,
    undo: &UndoLog,
    schema: &SchemaRef,
    versions: &mut Vec<Version>,
    records: &mut Vec<RecordBatch>,
) -> Result<()> {
    if versions.is_empty() {
        return Ok(());
    }
    let keys = state.keys.as_ref().expect("grouped changelog keys");
    let groups = versions
        .iter()
        .map(|version| version.group)
        .collect::<Vec<_>>();
    let pairs: Vec<(GroupId, Option<usize>)> =
        versions.iter().map(|v| (v.group, v.undo_index)).collect();
    let mut columns = keys.columns(&groups)?;
    for (slot, aggregate) in state.aggregates.iter().enumerate() {
        let undo_col = undo.results.get(slot);
        columns.push(aggregate.result.version_array(undo_col, &pairs)?);
    }
    let record = RecordBatch::try_new(schema.clone(), columns)
        .map_err(|error| df_error("keyed aggregate", error))?;
    records.push(record);
    versions.clear();
    Ok(())
}
