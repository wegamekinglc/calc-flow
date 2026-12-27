//! Rolling's owned state-table seam.
//!
//! Kernel-facing rows and rings are backed by copy-on-write pages in prepared
//! key-group partitions. The legacy Arrow snapshot remains available for P2;
//! frozen dirty lineages provide the P3 capture boundary without encoding.

mod core;
mod layout7;
mod layout7_history;
mod layout7_keyed;
mod pages;
pub(in crate::state) mod v4;

pub(crate) use layout7::{decode_layout7, encode_layout7};
#[cfg(test)]
pub(crate) use v4::rolling::load_rolling_pages;
pub(crate) use v4::rolling::{
    PublishedRollingPages, ROLLING_PARTITION_SEGMENT, RollingPageHandles, RollingPageSettlement,
    RollingPagesCapture, load_rolling_pages_parallel, restore_rolling_pages,
};

#[cfg(test)]
pub(crate) use self::core::KeyGroupId;
pub(crate) use self::core::{
    DualMeanSpec, EntityId, EntityKey, NumericLane, RingKind, StateTable, TableFreeze, ValueKind,
};

use self::core::{KeyedValue, RingValue};
use std::sync::Arc;

use datafusion::arrow::{
    array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StructArray, UInt64Array},
    datatypes::{DataType, Field},
};

use crate::CalcFlowError;

pub(in crate::state::table) fn keyed_array(kind: ValueKind, values: &[KeyedValue]) -> ArrayRef {
    match kind {
        ValueKind::UInt64 => Arc::new(
            values
                .iter()
                .map(|value| match value {
                    KeyedValue::UInt64(value) => *value,
                    _ => unreachable!(),
                })
                .collect::<UInt64Array>(),
        ),
        ValueKind::Int64 => Arc::new(
            values
                .iter()
                .map(|value| match value {
                    KeyedValue::Int64(value) => *value,
                    _ => unreachable!(),
                })
                .collect::<Int64Array>(),
        ),
        ValueKind::Float64 => Arc::new(
            values
                .iter()
                .map(|value| match value {
                    KeyedValue::Float64(value) => *value,
                    _ => unreachable!(),
                })
                .collect::<Float64Array>(),
        ),
        ValueKind::Boolean => Arc::new(
            values
                .iter()
                .map(|value| match value {
                    KeyedValue::Boolean(value) => *value,
                    _ => unreachable!(),
                })
                .collect::<BooleanArray>(),
        ),
    }
}

pub(in crate::state::table) fn ring_array(kind: RingKind, values: &[RingValue]) -> ArrayRef {
    match kind {
        RingKind::Float64 => Arc::new(
            values
                .iter()
                .map(|value| match value {
                    RingValue::Float64(value) => *value,
                    _ => unreachable!(),
                })
                .collect::<Float64Array>(),
        ),
        RingKind::Int64 => Arc::new(
            values
                .iter()
                .map(|value| match value {
                    RingValue::Int64(value) => *value,
                    _ => unreachable!(),
                })
                .collect::<Int64Array>(),
        ),
        RingKind::UInt64 => Arc::new(
            values
                .iter()
                .map(|value| match value {
                    RingValue::UInt64(value) => *value,
                    _ => unreachable!(),
                })
                .collect::<UInt64Array>(),
        ),
        RingKind::PairFloat64 => pair_ring_array(values),
    }
}

fn pair_ring_array(values: &[RingValue]) -> ArrayRef {
    let left = values
        .iter()
        .map(|value| match value {
            RingValue::PairFloat64(value) => value.map(|pair| pair.0),
            _ => unreachable!(),
        })
        .collect::<Float64Array>();
    let right = values
        .iter()
        .map(|value| match value {
            RingValue::PairFloat64(value) => value.map(|pair| pair.1),
            _ => unreachable!(),
        })
        .collect::<Float64Array>();
    Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("left", DataType::Float64, true)),
            Arc::new(left) as ArrayRef,
        ),
        (
            Arc::new(Field::new("right", DataType::Float64, true)),
            Arc::new(right) as ArrayRef,
        ),
    ]))
}

fn internal(message: &str) -> CalcFlowError {
    CalcFlowError::Internal {
        message: message.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EntityKey, RingKind, StateTable, ValueKind,
        core::{KeyGroupId, Retention},
        decode_layout7, encode_layout7,
    };
    use datafusion::arrow::array::{Array, Float64Array, StringArray};
    use std::sync::Arc;

    #[test]
    fn rollback_restores_dictionary_keyed_rows_and_overwritten_ring_slots() {
        let mut table = StateTable::new();
        let counter = table.add_keyed_column("counter", ValueKind::UInt64);
        let history = table.add_ring_column("history", RingKind::Float64, Retention::Rows(2));
        table.begin().unwrap();
        let entity = table
            .resolve_or_append(EntityKey::new(b"a".to_vec()))
            .unwrap();
        table.set_u64(counter, entity, 1).unwrap();
        table.push_f64(history, entity, Some(1.0)).unwrap();
        table.push_f64(history, entity, Some(2.0)).unwrap();
        table.commit().unwrap();

        let before = table.snapshot();
        table.begin().unwrap();
        table.set_u64(counter, entity, 9).unwrap();
        table.push_f64(history, entity, Some(3.0)).unwrap();
        table.push_f64(history, entity, Some(4.0)).unwrap();
        let other = table
            .resolve_or_append(EntityKey::new(b"b".to_vec()))
            .unwrap();
        table.set_u64(counter, other, 5).unwrap();
        table.rollback().unwrap();

        assert_eq!(table.entity_count(), 1);
        assert_eq!(table.u64(counter, entity).unwrap(), 1);
        assert_eq!(
            table.f64_history(history, entity).unwrap(),
            vec![Some(1.0), Some(2.0)]
        );
        assert_eq!(table.logical_bytes(), before.logical_bytes());
        table.restore(before).unwrap();
        assert_eq!(table.entity_count(), 1);
    }

    #[test]
    fn rows_float64_history_is_charged_as_values_and_validity_bits() {
        let mut table = StateTable::new();
        let history = table.add_ring_column("history", RingKind::Float64, Retention::Rows(20));
        table.begin().unwrap();
        let entity = table.resolve_or_append(EntityKey::new(Vec::new())).unwrap();
        table.push_f64(history, entity, Some(1.0)).unwrap();
        table.commit().unwrap();

        assert_eq!(
            table.ring_logical_bytes(history),
            20 * 8 + 20_usize.div_ceil(8)
        );
        assert!(table.logical_bytes() <= 20 * 8 + 20_usize.div_ceil(8) + 128);
    }

    #[test]
    fn numeric_rows_dispersion_is_selected_per_window() {
        let mut table = StateTable::new();
        let numeric = table.add_numeric_rows_column("numeric", 2);
        table.set_numeric_dispersion(numeric, 0, false);
        table.add_numeric_window(numeric, 4);
        table.set_numeric_dispersion(numeric, 1, true);
        table.begin().unwrap();
        let entity = table
            .resolve_or_append(EntityKey::new(b"a".to_vec()))
            .unwrap();
        let accumulators = table.numeric_accumulators(numeric, entity).unwrap();
        assert!(!accumulators[0].layout7().dispersion_enabled);
        assert!(accumulators[1].layout7().dispersion_enabled);
    }

    #[test]
    fn recurrent_numeric_updates_preserve_batch_rollback() {
        let mut table = StateTable::new();
        let numeric = table.add_numeric_rows_column("numeric", 3);
        table.begin().unwrap();
        let entity = table
            .resolve_or_append(EntityKey::new(b"a".to_vec()))
            .unwrap();
        table.push_numeric_rows(numeric, entity, Some(1.0)).unwrap();
        table.commit().unwrap();

        table.begin().unwrap();
        table.push_numeric_rows(numeric, entity, Some(3.0)).unwrap();
        table
            .push_numeric_rows_recurrent(numeric, entity, Some(5.0))
            .unwrap();
        table
            .push_numeric_rows_recurrent(numeric, entity, Some(7.0))
            .unwrap();
        table.rollback().unwrap();

        assert_eq!(table.f64_history(numeric, entity).unwrap(), vec![Some(1.0)]);
        assert_eq!(table.numeric_mean(numeric, entity).unwrap(), Some(1.0));
    }

    #[test]
    fn rollback_restores_numeric_page_after_freeze() {
        let mut table = StateTable::with_checkpointing(true);
        let numeric = table.add_numeric_rows_column("numeric", 3);
        table.begin().unwrap();
        let entity = table
            .resolve_or_append(EntityKey::new(b"a".to_vec()))
            .unwrap();
        table.push_numeric_rows(numeric, entity, Some(1.0)).unwrap();
        table.commit().unwrap();
        let freeze = table.freeze(1).unwrap();

        table.begin().unwrap();
        table.push_numeric_rows(numeric, entity, Some(3.0)).unwrap();
        table.rollback().unwrap();

        assert_eq!(table.f64_history(numeric, entity).unwrap(), vec![Some(1.0)]);
        assert_eq!(table.numeric_mean(numeric, entity).unwrap(), Some(1.0));
        drop(freeze);
        table.abort_freeze(1).unwrap();
    }

    #[test]
    fn mean_only_layout7_restore_survives_periodic_rebuild() {
        let mut table = StateTable::new();
        table.add_keyed_column("counter", ValueKind::UInt64);
        let numeric = table.add_numeric_rows_column("numeric", 2);
        table.set_numeric_dispersion(numeric, 0, false);
        table.begin().unwrap();
        let entity = table
            .resolve_or_append(EntityKey::new(b"a".to_vec()))
            .unwrap();
        for value in 1..=64 {
            table
                .push_numeric_rows(numeric, entity, Some(f64::from(value)))
                .unwrap();
        }
        table.commit().unwrap();
        let encoded = encode_layout7(&table).unwrap();

        let mut restored = StateTable::new();
        restored.add_keyed_column("counter", ValueKind::UInt64);
        let restored_numeric = restored.add_numeric_rows_column("numeric", 2);
        restored.set_numeric_dispersion(restored_numeric, 0, false);
        let snapshot = decode_layout7(&restored, &encoded).unwrap();
        restored.restore(snapshot).unwrap();
        restored.begin().unwrap();
        let entity = restored
            .resolve_or_append(EntityKey::new(b"a".to_vec()))
            .unwrap();
        restored.commit().unwrap();
        assert_eq!(
            restored.numeric_mean(restored_numeric, entity).unwrap(),
            Some(63.5)
        );
    }

    #[test]
    fn abort_freeze_restores_dirty_pages_for_retry() {
        let mut table = StateTable::with_checkpointing(true);
        let counter = table.add_keyed_column("counter", ValueKind::UInt64);
        table.begin().unwrap();
        let entity = table
            .resolve_or_append(EntityKey::new(b"a".to_vec()))
            .unwrap();
        table.set_u64(counter, entity, 1).unwrap();
        table.commit().unwrap();
        let freeze = table.freeze(1).unwrap();
        table.settle_freeze(1, freeze.complete()).unwrap();

        table.begin().unwrap();
        table.set_u64(counter, entity, 2).unwrap();
        table.commit().unwrap();
        assert!(!table.first_dirty_slots(KeyGroupId(0)).is_empty());
        let freeze = table.freeze(2).unwrap();
        table.abort_freeze(2).unwrap();
        drop(freeze);
        assert!(!table.first_dirty_slots(KeyGroupId(0)).is_empty());

        let retry = table.freeze(2).unwrap();
        assert!(retry.captured_pages() > 0);
        table.abort_freeze(2).unwrap();
    }

    #[test]
    fn snapshot_restore_preserves_float_bits_and_ring_order() {
        let mut table = StateTable::new();
        let history = table.add_ring_column("history", RingKind::Float64, Retention::Rows(3));
        table.begin().unwrap();
        let entity = table
            .resolve_or_append(EntityKey::new(b"entity".to_vec()))
            .unwrap();
        for value in [
            Some(-0.0),
            None,
            Some(f64::from_bits(0x7ff8_0000_0000_0042)),
        ] {
            table.push_f64(history, entity, value).unwrap();
        }
        table.push_f64(history, entity, Some(4.0)).unwrap();
        table.commit().unwrap();
        let snapshot = table.snapshot();

        table.begin().unwrap();
        table.push_f64(history, entity, Some(99.0)).unwrap();
        table.commit().unwrap();
        table.restore(snapshot).unwrap();

        let restored = table.f64_history(history, entity).unwrap();
        assert_eq!(restored.len(), 3);
        assert!(restored[0].is_none());
        assert_eq!(
            restored[1].unwrap().to_bits(),
            f64::from_bits(0x7ff8_0000_0000_0042).to_bits()
        );
        assert_eq!(restored[2].unwrap().to_bits(), 4.0_f64.to_bits());
    }

    #[test]
    fn cold_restore_accepts_a_nonempty_snapshot() {
        let mut source = StateTable::new();
        let counter = source.add_keyed_column("counter", ValueKind::UInt64);
        let history = source.add_ring_column("history", RingKind::Float64, Retention::Rows(2));
        source.begin().unwrap();
        let entity = source
            .resolve_or_append(EntityKey::new(b"entity".to_vec()))
            .unwrap();
        source.set_u64(counter, entity, 7).unwrap();
        source.push_f64(history, entity, Some(3.0)).unwrap();
        source.commit().unwrap();
        let snapshot = source.snapshot();

        let mut cold = StateTable::new();
        let cold_counter = cold.add_keyed_column("counter", ValueKind::UInt64);
        let cold_history = cold.add_ring_column("history", RingKind::Float64, Retention::Rows(2));
        cold.restore(snapshot).unwrap();

        assert_eq!(cold.entity_count(), 1);
        cold.begin().unwrap();
        let restored = cold
            .resolve_or_append(EntityKey::new(b"entity".to_vec()))
            .unwrap();
        cold.commit().unwrap();
        assert_eq!(cold.u64(cold_counter, restored).unwrap(), 7);
        assert_eq!(
            cold.f64_history(cold_history, restored).unwrap(),
            vec![Some(3.0)]
        );
    }

    #[test]
    fn restore_rejects_ring_entity_count_mismatch() {
        let mut source = StateTable::new();
        let history = source.add_ring_column("history", RingKind::Float64, Retention::Rows(2));
        source.begin().unwrap();
        let entity = source
            .resolve_or_append(EntityKey::new(b"entity".to_vec()))
            .unwrap();
        source.push_f64(history, entity, Some(3.0)).unwrap();
        source.commit().unwrap();
        let mut snapshot = source.snapshot();
        snapshot.rings[0].capacities.clear();
        snapshot.rings[0].offsets = vec![0];
        snapshot.rings[0].values = Arc::new(Float64Array::from(Vec::<Option<f64>>::new()));

        let mut cold = StateTable::new();
        cold.add_ring_column("history", RingKind::Float64, Retention::Rows(2));
        assert!(cold.restore(snapshot).is_err());
        assert_eq!(cold.entity_count(), 0);
    }

    #[test]
    fn value_log_appends_are_interleaved_and_rolled_back() {
        let mut table = StateTable::new();
        let log = table.add_value_log("values");
        table.begin().unwrap();
        let first = table
            .append_strings(log, StringArray::from(vec![Some("a"), None]))
            .unwrap();
        table.commit().unwrap();
        table.begin().unwrap();
        let second = table
            .append_strings(log, StringArray::from(vec![Some("b")]))
            .unwrap();
        table.rollback().unwrap();

        assert_eq!(first, 0..2);
        assert_eq!(second, 2..3);
        assert_eq!(table.value_log_len(log), 2);
        let values = table.strings(log).unwrap();
        assert_eq!(values.len(), 2);
        assert_eq!(values.value(0), "a");
        assert!(values.is_null(1));
    }

    #[test]
    fn restore_rejects_column_inventory_mismatch_before_mutating_state() {
        let mut table = StateTable::new();
        table.add_keyed_column("counter", ValueKind::UInt64);
        let snapshot = table.snapshot();
        let mut other = StateTable::new();
        other.add_keyed_column("different", ValueKind::UInt64);
        assert!(other.restore(snapshot).is_err());
        assert_eq!(other.entity_count(), 0);
    }

    #[test]
    fn float64_rows_group_preserves_mean_bits_across_rollback_and_restore() {
        let mut table = StateTable::new();
        let group = table.add_numeric_rows_column("mean", 2);
        table.begin().unwrap();
        let entity = table
            .resolve_or_append(EntityKey::new(b"entity".to_vec()))
            .unwrap();
        table.push_numeric_rows(group, entity, Some(1.0)).unwrap();
        table.push_numeric_rows(group, entity, Some(3.0)).unwrap();
        table.commit().unwrap();
        assert_eq!(
            table
                .numeric_mean(group, entity)
                .unwrap()
                .unwrap()
                .to_bits(),
            2.0_f64.to_bits()
        );
        let snapshot = table.snapshot();

        table.begin().unwrap();
        table.push_numeric_rows(group, entity, Some(5.0)).unwrap();
        assert_eq!(
            table
                .numeric_mean(group, entity)
                .unwrap()
                .unwrap()
                .to_bits(),
            4.0_f64.to_bits()
        );
        table.rollback().unwrap();
        assert_eq!(
            table
                .numeric_mean(group, entity)
                .unwrap()
                .unwrap()
                .to_bits(),
            2.0_f64.to_bits()
        );
        assert_eq!(
            table.f64_history(group, entity).unwrap(),
            vec![Some(1.0), Some(3.0)]
        );

        table.restore(snapshot).unwrap();
        assert_eq!(
            table
                .numeric_mean(group, entity)
                .unwrap()
                .unwrap()
                .to_bits(),
            2.0_f64.to_bits()
        );
    }
}

#[cfg(test)]
mod page_tests;
