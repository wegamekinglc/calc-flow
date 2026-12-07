use super::{State, Transaction};
use crate::Result;
use crate::operator::keyed::{GroupId, MORSEL_ROWS};
use datafusion::{
    arrow::{
        array::{ArrayRef, StringBuilder, new_empty_array},
        compute::concat_batches,
        datatypes::{DataType, SchemaRef},
        record_batch::RecordBatch,
    },
    common::ScalarValue,
};
use std::sync::{Arc, PoisonError};

use super::super::{
    RETRACT, UPSERT, changelog_operation_bytes, checked_bytes, df_error, visible_scalar_eq,
};

#[derive(Clone, Copy)]
struct Version<'a> {
    group: GroupId,
    previous: Option<&'a [ScalarValue]>,
}

#[derive(Default)]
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
        self.undo.sort_unstable_by_key(|previous| previous.group);
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let keys = state.keys.as_ref().expect("grouped changelog keys");
        let mut size = ChangeSize::default();
        self.visit_changes(&state, slots, &mut check, |change| {
            let retract = usize::from(change.previous.is_some());
            let key_bytes = keys.output_charge(&[change.group])?;
            size.bytes = charge(size.bytes, key_bytes, 1 + retract)?;
            size.upserts += 1;
            size.retracts += retract;
            Ok(())
        })?;
        check()?;
        if size.upserts == 0 {
            return Ok((
                RecordBatch::new_empty(schema.clone()),
                new_empty_array(&DataType::Utf8),
            ));
        }
        let rows = checked_bytes(size.upserts, [(1, size.retracts)], "keyed aggregate")?;
        let tag_bytes = changelog_operation_bytes(size.upserts, size.retracts, "keyed aggregate")?;
        reserve(size.bytes)?;
        let mut operations = StringBuilder::with_capacity(rows, tag_bytes);
        let mut versions = Vec::with_capacity(rows.min(MORSEL_ROWS));
        let mut records = Vec::new();
        self.visit_changes(&state, slots, &mut check, |change| {
            if versions.len() + 1 + usize::from(change.previous.is_some()) > MORSEL_ROWS {
                flush_versions(&state, schema, &mut versions, &mut records)?;
            }
            if change.previous.is_some() {
                versions.push(change);
                operations.append_value(RETRACT);
            }
            versions.push(Version {
                group: change.group,
                previous: None,
            });
            operations.append_value(UPSERT);
            Ok(())
        })?;
        check()?;
        flush_versions(&state, schema, &mut versions, &mut records)?;
        let record = match records.as_slice() {
            [only] => only.clone(),
            _ => concat_batches(schema, &records)
                .map_err(|error| df_error("keyed aggregate", error))?,
        };
        check()?;
        Ok((record, Arc::new(operations.finish())))
    }

    fn visit_changes<'a>(
        &'a self,
        state: &State,
        slots: &[usize],
        check: &mut dyn FnMut() -> Result<()>,
        mut visit: impl FnMut(Version<'a>) -> Result<()>,
    ) -> Result<()> {
        let existing = self.undo.iter().map(|previous| {
            Result::Ok(Version {
                group: previous.group,
                previous: Some(previous.results.as_slice()),
            })
        });
        // Newly allocated group IDs follow all existing IDs.
        let new = (self.old_groups..state.groups).map(|slot| {
            Ok(Version {
                group: GroupId::new(slot)?,
                previous: None,
            })
        });
        for (index, change) in existing.chain(new).enumerate() {
            if index % 128 == 0 {
                check()?;
            }
            let change = change?;
            if change.previous.is_none_or(|previous| {
                slots.iter().any(|&slot| {
                    let current = &state.aggregates[slot].result.values[change.group.index()];
                    !visible_scalar_eq(&previous[slot], current)
                })
            }) {
                visit(change)?;
            }
        }
        Ok(())
    }
}

fn flush_versions(
    state: &State,
    schema: &SchemaRef,
    versions: &mut Vec<Version<'_>>,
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
    let mut columns = keys.columns(&groups)?;
    for (slot, aggregate) in state.aggregates.iter().enumerate() {
        let values = versions.iter().map(|version| {
            version.previous.map_or_else(
                || aggregate.result.values[version.group.index()].clone(),
                |values| values[slot].clone(),
            )
        });
        columns.push(
            ScalarValue::iter_to_array(values)
                .map_err(|error| df_error("keyed aggregate", error))?,
        );
    }
    let record = RecordBatch::try_new(schema.clone(), columns)
        .map_err(|error| df_error("keyed aggregate", error))?;
    records.push(record);
    versions.clear();
    Ok(())
}
