use std::time::Duration;

use datafusion::arrow::array::{
    Array, TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray,
};

use crate::{Batch, CalcFlowError, EventTime, Result};

use super::{
    prepare::{ArrowTimestampUnit, ResolvedEventTimeColumn},
    types::LogicalInstant,
};

#[cfg(test)]
thread_local! {
    static REDUCED_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct GeneratedWatermarkState {
    event_time: ResolvedEventTimeColumn,
    max_out_of_orderness: Duration,
    max_observed_nanos: Option<i128>,
    last_emitted: Option<EventTime>,
}

impl GeneratedWatermarkState {
    pub(crate) fn new(event_time: ResolvedEventTimeColumn, max_out_of_orderness: Duration) -> Self {
        Self {
            event_time,
            max_out_of_orderness,
            max_observed_nanos: None,
            last_emitted: None,
        }
    }

    pub(crate) fn restore(
        event_time: ResolvedEventTimeColumn,
        max_out_of_orderness: Duration,
        max_observed: Option<EventTime>,
        last_emitted: Option<EventTime>,
    ) -> Self {
        Self {
            event_time,
            max_out_of_orderness,
            max_observed_nanos: max_observed
                .map(|observed| i128::from(observed.as_micros()) * 1_000),
            last_emitted,
        }
    }

    #[cfg(test)]
    pub(crate) fn take_reduced_rows_for_test() -> usize {
        REDUCED_ROWS.replace(0)
    }

    pub(crate) fn observe_batch(&mut self, batch: &Batch, binding: &str) -> Result<()> {
        let table = batch
            .table_payload()
            .map_err(|_| CalcFlowError::InvalidArgument {
                field: event_time_column_path(binding),
                message: "generated watermarks require table batches".into(),
            })?;
        for record in table.batches() {
            let column = record.column(self.event_time.index);
            #[cfg(test)]
            REDUCED_ROWS.set(REDUCED_ROWS.get() + column.len());
            if let Some(maximum) =
                maximum_timestamp(column.as_ref(), self.event_time.unit, binding)?
            {
                self.observe_maximum(maximum);
            }
        }
        Ok(())
    }

    /// Records a validated maximum expressed in this column's physical Arrow unit.
    pub(crate) fn observe_maximum(&mut self, value: i64) {
        // Positive unit scales preserve order and even i64 seconds fit in i128 nanos.
        let scale = match self.event_time.unit {
            ArrowTimestampUnit::Second => 1_000_000_000,
            ArrowTimestampUnit::Millisecond => 1_000_000,
            ArrowTimestampUnit::Microsecond => 1_000,
            ArrowTimestampUnit::Nanosecond => 1,
        };
        let nanos = i128::from(value) * scale;
        self.max_observed_nanos = Some(self.max_observed_nanos.map_or(nanos, |old| old.max(nanos)));
    }

    pub(crate) fn on_timer(&mut self, binding: &str) -> Result<Option<EventTime>> {
        let Some(maximum) = self.max_observed_nanos else {
            return Ok(None);
        };
        let delay = i128::try_from(self.max_out_of_orderness.as_nanos()).map_err(|_| {
            CalcFlowError::InvalidArgument {
                field: format!("sources.{binding}.watermark_policy.max_out_of_orderness"),
                message: "duration exceeds event-time arithmetic range".into(),
            }
        })?;
        let candidate_nanos =
            maximum
                .checked_sub(delay)
                .ok_or_else(|| CalcFlowError::InvalidArgument {
                    field: format!("sources.{binding}.watermark_policy.max_out_of_orderness"),
                    message: "generated watermark arithmetic underflowed".into(),
                })?;
        let candidate_micros = i64::try_from(candidate_nanos.div_euclid(1_000)).map_err(|_| {
            CalcFlowError::InvalidArgument {
                field: event_time_column_path(binding),
                message: "generated watermark exceeds the EventTime range".into(),
            }
        })?;
        let candidate = EventTime::from_micros(candidate_micros);
        if self
            .last_emitted
            .is_some_and(|previous| candidate <= previous)
        {
            return Ok(None);
        }
        self.last_emitted = Some(candidate);
        Ok(Some(candidate))
    }

    pub(crate) const fn max_out_of_orderness(&self) -> Duration {
        self.max_out_of_orderness
    }

    pub(crate) const fn max_observed_nanos(&self) -> Option<i128> {
        self.max_observed_nanos
    }

    pub(crate) fn max_observed_micros(&self) -> Result<Option<EventTime>> {
        self.max_observed_nanos
            .map(|observed| {
                i64::try_from(observed.div_euclid(1_000))
                    .map(EventTime::from_micros)
                    .map_err(|_| CalcFlowError::CheckpointMismatch {
                        message: "generated watermark observed maximum exceeds the durable range"
                            .into(),
                    })
            })
            .transpose()
    }

    pub(crate) const fn last_emitted(&self) -> Option<EventTime> {
        self.last_emitted
    }

    pub(super) const fn snapshot_progress(&self) -> (Option<i128>, Option<EventTime>) {
        (self.max_observed_nanos, self.last_emitted)
    }

    pub(super) fn restore_progress(
        &mut self,
        max_observed_nanos: Option<i128>,
        last_emitted: Option<EventTime>,
    ) {
        self.max_observed_nanos = max_observed_nanos;
        self.last_emitted = last_emitted;
    }
}

fn event_time_column_path(binding: &str) -> String {
    format!("sources.{binding}.watermark_policy.event_time_column")
}

fn maximum_timestamp(
    column: &dyn Array,
    unit: ArrowTimestampUnit,
    binding: &str,
) -> Result<Option<i64>> {
    macro_rules! maximum {
        ($array:ty) => {{
            let array = column.as_any().downcast_ref::<$array>().ok_or_else(|| {
                CalcFlowError::InvalidArgument {
                    field: event_time_column_path(binding),
                    message: "record batch column type differs from the prepared schema".into(),
                }
            })?;
            Ok(datafusion::arrow::compute::max(array))
        }};
    }
    match unit {
        ArrowTimestampUnit::Second => maximum!(TimestampSecondArray),
        ArrowTimestampUnit::Millisecond => maximum!(TimestampMillisecondArray),
        ArrowTimestampUnit::Microsecond => maximum!(TimestampMicrosecondArray),
        ArrowTimestampUnit::Nanosecond => maximum!(TimestampNanosecondArray),
    }
}

pub(crate) fn next_phase_deadline(
    expired_deadline: LogicalInstant,
    current_instant: LogicalInstant,
    emit_interval: Duration,
) -> Result<LogicalInstant> {
    let interval = emit_interval.as_nanos();
    if interval == 0 {
        return Err(CalcFlowError::InvalidArgument {
            field: "runtime.progress.timers.watermark.emit_interval".into(),
            message: "must be positive".into(),
        });
    }
    let elapsed = current_instant.0.saturating_sub(expired_deadline.0);
    let phases = elapsed
        .checked_div(interval)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: "runtime.progress.timers.deadline".into(),
            message: "phase calculation overflowed".into(),
        })?;
    expired_deadline
        .0
        .checked_add(phases.checked_mul(interval).ok_or_else(|| {
            CalcFlowError::InvalidArgument {
                field: "runtime.progress.timers.deadline".into(),
                message: "phase multiplication overflowed".into(),
            }
        })?)
        .map(LogicalInstant)
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: "runtime.progress.timers.deadline".into(),
            message: "phase deadline overflowed".into(),
        })
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use datafusion::arrow::{
        array::{
            ArrayRef, TimestampMicrosecondArray, TimestampMillisecondArray,
            TimestampNanosecondArray, TimestampSecondArray,
        },
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use super::{GeneratedWatermarkState, LogicalInstant, next_phase_deadline};
    use crate::runtime::streaming::progress::prepare::{
        ArrowTimestampUnit, ResolvedEventTimeColumn,
    };
    use crate::{Batch, BatchMetadata, CalcFlowError, EventTime};

    fn state(unit: ArrowTimestampUnit, delay: Duration) -> GeneratedWatermarkState {
        GeneratedWatermarkState::new(
            ResolvedEventTimeColumn {
                name: Arc::from("at"),
                index: 0,
                unit,
            },
            delay,
        )
    }

    fn batch(array: ArrayRef, unit: TimeUnit) -> Batch {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "at",
            DataType::Timestamp(unit, None),
            true,
        )]));
        Batch::table(
            vec![RecordBatch::try_new(schema, vec![array]).unwrap()],
            BatchMetadata::default(),
        )
        .unwrap()
    }

    #[test]
    fn test_observing_one_timestamp_avoids_temporary_allocations() {
        let mut generated = state(ArrowTimestampUnit::Microsecond, Duration::from_micros(1));
        let input = batch(
            Arc::new(TimestampMicrosecondArray::from(vec![Some(-7)])),
            TimeUnit::Microsecond,
        );
        let cost = allocation_counter::measure(|| generated.observe_batch(&input, "left").unwrap());
        assert_eq!(
            generated.on_timer("left").unwrap(),
            Some(EventTime::from_micros(-8))
        );
        eprintln!("one-row watermark observation allocations: {cost:?}");
        assert_eq!(cost.count_total, 0);
    }

    #[test]
    fn test_maximum_uses_only_valid_physical_values_inside_the_timestamp_slice() {
        let times = TimestampSecondArray::from(vec![
            Some(i64::MAX),
            None,
            Some(i64::MIN),
            Some(-2),
            Some(-9),
            None,
            Some(6),
        ]);
        let values = times.slice(1, 5);
        let mut generated = state(ArrowTimestampUnit::Second, Duration::ZERO);
        generated
            .observe_batch(&batch(Arc::new(values), TimeUnit::Second), "left")
            .unwrap();
        assert_eq!(generated.max_observed_nanos(), Some(-2_000_000_000));
        assert_eq!(
            generated.on_timer("left").unwrap(),
            Some(EventTime::from_micros(-2_000_000))
        );
        generated
            .observe_batch(&batch(Arc::new(times), TimeUnit::Second), "left")
            .unwrap();
        assert_eq!(
            generated.max_observed_nanos(),
            Some(i128::from(i64::MAX) * 1_000_000_000)
        );
        assert!(generated.on_timer("left").is_err());
    }

    #[test]
    fn generated_watermark_supports_all_timestamp_units() {
        let cases = [
            (
                ArrowTimestampUnit::Second,
                TimeUnit::Second,
                Arc::new(TimestampSecondArray::from(vec![Some(2)])) as ArrayRef,
            ),
            (
                ArrowTimestampUnit::Millisecond,
                TimeUnit::Millisecond,
                Arc::new(TimestampMillisecondArray::from(vec![Some(2_000)])) as ArrayRef,
            ),
            (
                ArrowTimestampUnit::Microsecond,
                TimeUnit::Microsecond,
                Arc::new(TimestampMicrosecondArray::from(vec![Some(2_000_000)])) as ArrayRef,
            ),
            (
                ArrowTimestampUnit::Nanosecond,
                TimeUnit::Nanosecond,
                Arc::new(TimestampNanosecondArray::from(vec![Some(2_000_000_999)])) as ArrayRef,
            ),
        ];
        for (prepared_unit, arrow_unit, array) in cases {
            let mut generated = state(prepared_unit, Duration::from_secs(1));
            generated
                .observe_batch(&batch(array, arrow_unit), "left")
                .unwrap();
            assert_eq!(
                generated.on_timer("left").unwrap(),
                Some(EventTime::from_micros(1_000_000))
            );
        }
    }

    #[test]
    fn generated_watermark_uses_non_null_max() {
        let mut generated = state(ArrowTimestampUnit::Microsecond, Duration::from_micros(2));
        generated
            .observe_batch(
                &batch(
                    Arc::new(TimestampMicrosecondArray::from(vec![
                        None,
                        Some(7),
                        Some(4),
                    ])),
                    TimeUnit::Microsecond,
                ),
                "left",
            )
            .unwrap();
        assert_eq!(
            generated.on_timer("left").unwrap(),
            Some(EventTime::from_micros(5))
        );
    }

    #[test]
    fn empty_or_null_batch_does_not_advance_watermark() {
        let mut generated = state(ArrowTimestampUnit::Microsecond, Duration::from_micros(1));
        generated
            .observe_batch(
                &batch(
                    Arc::new(TimestampMicrosecondArray::from(vec![None, None])),
                    TimeUnit::Microsecond,
                ),
                "left",
            )
            .unwrap();
        assert_eq!(generated.on_timer("left").unwrap(), None);
    }

    #[test]
    fn generated_watermark_checks_event_time_arithmetic() {
        let mut generated = state(ArrowTimestampUnit::Nanosecond, Duration::MAX);
        generated
            .observe_batch(
                &batch(
                    Arc::new(TimestampNanosecondArray::from(vec![Some(i64::MIN)])),
                    TimeUnit::Nanosecond,
                ),
                "left",
            )
            .unwrap();
        assert!(generated.on_timer("left").is_err());
    }

    #[test]
    fn generated_watermark_conversion_error_names_the_binding_policy_path() {
        let mut generated = state(ArrowTimestampUnit::Second, Duration::from_secs(1));
        let error = generated
            .observe_batch(
                &batch(
                    Arc::new(TimestampMillisecondArray::from(vec![Some(1)])),
                    TimeUnit::Millisecond,
                ),
                "left",
            )
            .unwrap_err();
        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, .. }
                if field == "sources.left.watermark_policy.event_time_column"
        ));
    }

    #[test]
    fn generated_watermark_never_regresses_or_duplicates() {
        let mut generated = state(ArrowTimestampUnit::Microsecond, Duration::from_micros(1));
        for values in [vec![Some(5)], vec![Some(5)], vec![Some(4)]] {
            generated
                .observe_batch(
                    &batch(
                        Arc::new(TimestampMicrosecondArray::from(values)),
                        TimeUnit::Microsecond,
                    ),
                    "left",
                )
                .unwrap();
            let emitted = generated.on_timer("left").unwrap();
            if generated.last_emitted() == Some(EventTime::from_micros(4)) {
                assert!(emitted.is_none() || emitted == Some(EventTime::from_micros(4)));
            }
        }
        assert_eq!(generated.last_emitted(), Some(EventTime::from_micros(4)));
    }

    #[test]
    fn first_watermark_deadline_is_running_instant_plus_interval() {
        assert_eq!(
            LogicalInstant(7)
                .checked_add(Duration::from_nanos(5))
                .unwrap(),
            LogicalInstant(12)
        );
    }

    #[test]
    fn watermark_cadence_is_phase_anchored() {
        assert_eq!(
            next_phase_deadline(
                LogicalInstant(10),
                LogicalInstant(13),
                Duration::from_nanos(10),
            )
            .unwrap(),
            LogicalInstant(20)
        );
    }

    #[test]
    fn missed_watermark_ticks_coalesce_deterministically() {
        assert_eq!(
            next_phase_deadline(
                LogicalInstant(10),
                LogicalInstant(42),
                Duration::from_nanos(10),
            )
            .unwrap(),
            LogicalInstant(50)
        );
    }
}
