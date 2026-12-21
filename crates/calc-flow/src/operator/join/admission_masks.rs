#[cfg(test)]
use super::note_join_work;
use super::{
    BatchEventTimes, DropKind, IngressProgress, JoinTimeBounds, RowAdmission, SidePlan,
    columnar_quantum, counter_overflow, operator_reason,
};
use crate::{Batch, EventTime, Port, Result, StreamJoinOperator, StreamOperatorContext};
use datafusion::arrow::{
    array::Array, datatypes::TimeUnit, record_batch::RecordBatch,
    util::bit_chunk_iterator::BitChunks,
};

pub(super) struct AdmissionMaskContext<'a> {
    pub(super) record: &'a RecordBatch,
    pub(super) plan: &'a SidePlan,
    pub(super) side_progress: Option<IngressProgress>,
    pub(super) opposite: Option<IngressProgress>,
    pub(super) bounds: JoinTimeBounds,
}

pub(super) struct AdmissionMasks {
    times: [i64; 64],
    null_time: u64,
    conversion_error: u64,
    null_key: u64,
    late: u64,
    retain: u64,
    watermark: i128,
}

/// Time conversion failures remain row bits until the owner reaches that row.
pub(crate) struct PureMasks {
    times: [i64; 64],
    null_time: u64,
    conversion_error: u64,
    null_key: u64,
}

impl PureMasks {
    fn new(
        record: &RecordBatch,
        keys: &[usize],
        times: &BatchEventTimes<'_>,
        start: usize,
        length: usize,
    ) -> Self {
        let present = low_bits(length);
        let valid_time = valid_bits(times.array, start, length);
        let valid_key = keys.iter().fold(present, |bits, &column| {
            bits & valid_bits(record.column(column).as_ref(), start, length)
        });
        let (times, conversion_error) =
            normalize_times(&times.values[start..start + length], times.unit, valid_time);
        Self {
            times,
            null_time: present & !valid_time,
            conversion_error,
            null_key: present & !valid_key,
        }
    }
}

const MASKS_PER_CHUNK: usize = 16;

pub(crate) struct PureMasksChunk(Vec<PureMasks>);

/// Whole-record summary for non-null microsecond records without per-64-row copies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CleanRecordFacts {
    pub(crate) rows: usize,
    pub(crate) min_time: i64,
    pub(crate) max_time: i64,
}

/// One ingress admission item streamed from a Join prepare task.
pub(crate) enum JoinIngressItem {
    CleanMicros(CleanRecordFacts),
    Masks(PureMasksChunk),
}

pub(super) fn clean_record_facts(
    record: &RecordBatch,
    key_indices: &[usize],
    times: &BatchEventTimes<'_>,
) -> Option<CleanRecordFacts> {
    if times.unit != TimeUnit::Microsecond || times.array.null_count() != 0 {
        return None;
    }
    if key_indices
        .iter()
        .any(|&col| record.column(col).null_count() != 0)
    {
        return None;
    }
    let (min_time, max_time) = times
        .values
        .iter()
        .copied()
        .fold((i64::MAX, i64::MIN), |(lo, hi), value| {
            (lo.min(value), hi.max(value))
        });
    Some(CleanRecordFacts {
        rows: record.num_rows(),
        min_time,
        max_time,
    })
}

#[derive(Default)]
pub(super) struct PreparedMasks {
    current: std::vec::IntoIter<PureMasks>,
}

impl PreparedMasks {
    pub(super) fn from_chunk(chunk: PureMasksChunk) -> Self {
        Self {
            current: chunk.0.into_iter(),
        }
    }

    async fn next(
        &mut self,
        preparation: &crate::operator::ingress::Preparation,
    ) -> Result<PureMasks> {
        if let Some(mask) = self.current.next() {
            return Ok(mask);
        }
        self.current = Vec::new().into_iter();
        self.current = preparation.join_mask_chunk().await?.0.into_iter();
        self.current
            .next()
            .ok_or_else(|| crate::CalcFlowError::Internal {
                message: "ingress admission producer returned an empty mask chunk".into(),
            })
    }
}

pub(crate) struct IngressPlan {
    name: String,
    ingress: String,
    port: Port,
    plan: SidePlan,
}

impl StreamJoinOperator {
    pub(crate) fn ingress_plan(&self, ingress: &str) -> Result<IngressPlan> {
        let plan = self.side_plan(ingress)?;
        Ok(IngressPlan {
            name: self.name.clone(),
            ingress: ingress.into(),
            port: self.input_ports[plan.port_index].clone(),
            plan,
        })
    }
}

impl IngressPlan {
    #[cfg(test)]
    pub(crate) async fn prepare(
        &self,
        batch: &Batch,
        output: &tokio::sync::mpsc::Sender<Result<PureMasksChunk>>,
    ) -> Result<()> {
        self.port.validate(batch, &self.ingress)?;
        let mut blocks = 0;
        for record in batch.table_payload()?.batches() {
            let times = BatchEventTimes::new(
                record.column(self.plan.event_time_index).as_ref(),
                &self.name,
                &self.ingress,
            )?;
            let mut masks = Vec::with_capacity(MASKS_PER_CHUNK);
            for start in (0..record.num_rows()).step_by(64) {
                masks.push(PureMasks::new(
                    record,
                    &self.plan.key_indices,
                    &times,
                    start,
                    (record.num_rows() - start).min(64),
                ));
                if masks.len() == MASKS_PER_CHUNK {
                    if !send_masks(output, masks, &mut blocks).await {
                        return Ok(());
                    }
                    masks = Vec::with_capacity(MASKS_PER_CHUNK);
                }
            }
            if !masks.is_empty() && !send_masks(output, masks, &mut blocks).await {
                return Ok(());
            }
        }
        Ok(())
    }

    pub(crate) async fn prepare_stream(
        &self,
        batch: &Batch,
        output: &tokio::sync::mpsc::Sender<Result<JoinIngressItem>>,
    ) -> Result<()> {
        self.port.validate(batch, &self.ingress)?;
        let mut blocks = 0;
        for record in batch.table_payload()?.batches() {
            if !self
                .prepare_stream_record(record, output, &mut blocks)
                .await?
            {
                return Ok(());
            }
        }
        Ok(())
    }

    async fn prepare_stream_record(
        &self,
        record: &RecordBatch,
        output: &tokio::sync::mpsc::Sender<Result<JoinIngressItem>>,
        blocks: &mut usize,
    ) -> Result<bool> {
        let times = BatchEventTimes::new(
            record.column(self.plan.event_time_index).as_ref(),
            &self.name,
            &self.ingress,
        )?;
        if let Some(clean) = clean_record_facts(record, &self.plan.key_indices, &times) {
            return Ok(output
                .send(Ok(JoinIngressItem::CleanMicros(clean)))
                .await
                .is_ok());
        }
        Ok(self
            .send_record_mask_items(record, &times, output, blocks)
            .await)
    }

    async fn send_record_mask_items(
        &self,
        record: &RecordBatch,
        times: &BatchEventTimes<'_>,
        output: &tokio::sync::mpsc::Sender<Result<JoinIngressItem>>,
        blocks: &mut usize,
    ) -> bool {
        let mut masks = Vec::with_capacity(MASKS_PER_CHUNK);
        for start in (0..record.num_rows()).step_by(64) {
            masks.push(PureMasks::new(
                record,
                &self.plan.key_indices,
                times,
                start,
                (record.num_rows() - start).min(64),
            ));
            if masks.len() == MASKS_PER_CHUNK {
                if !send_stream_masks(output, masks, blocks).await {
                    return false;
                }
                masks = Vec::with_capacity(MASKS_PER_CHUNK);
            }
        }
        masks.is_empty() || send_stream_masks(output, masks, blocks).await
    }
}

async fn send_stream_masks(
    output: &tokio::sync::mpsc::Sender<Result<JoinIngressItem>>,
    masks: Vec<PureMasks>,
    blocks: &mut usize,
) -> bool {
    *blocks += masks.len();
    if output
        .send(Ok(JoinIngressItem::Masks(PureMasksChunk(masks))))
        .await
        .is_err()
    {
        return false;
    }
    if *blocks >= 64 {
        *blocks %= 64;
        tokio::task::yield_now().await;
    }
    true
}

#[cfg(test)]
async fn send_masks(
    output: &tokio::sync::mpsc::Sender<Result<PureMasksChunk>>,
    masks: Vec<PureMasks>,
    blocks: &mut usize,
) -> bool {
    *blocks += masks.len();
    if output.send(Ok(PureMasksChunk(masks))).await.is_err() {
        return false;
    }
    if *blocks >= 64 {
        *blocks %= 64;
        tokio::task::yield_now().await;
    }
    true
}

pub(super) fn watermark_for(config: &AdmissionMaskContext<'_>) -> i128 {
    config
        .side_progress
        .and_then(IngressProgress::watermark)
        .map_or(i128::MIN, |time| i128::from(time.as_micros()))
}

pub(super) fn retain_threshold_for(config: &AdmissionMaskContext<'_>) -> i128 {
    retain_threshold(config)
}

async fn read_pure_masks(
    config: &AdmissionMaskContext<'_>,
    times: &BatchEventTimes<'_>,
    slice: (usize, usize),
    context: &StreamOperatorContext<'_>,
    source: Option<(&crate::operator::ingress::Preparation, &mut PreparedMasks)>,
) -> Result<PureMasks> {
    let (start, length) = slice;
    match source {
        Some((preparation, prepared)) => {
            let facts = prepared.next(preparation).await;
            context.check_cancelled()?;
            facts
        }
        None => Ok(PureMasks::new(
            config.record,
            &config.plan.key_indices,
            times,
            start,
            length,
        )),
    }
}

impl AdmissionMasks {
    pub(super) async fn new(
        config: &AdmissionMaskContext<'_>,
        times: &BatchEventTimes<'_>,
        start: usize,
        length: usize,
        context: &StreamOperatorContext<'_>,
        quantum: &mut columnar_quantum::Quantum,
        prepared: &mut PreparedMasks,
    ) -> Result<Self> {
        Self::new_with_source(
            config,
            times,
            (start, length),
            context,
            quantum,
            context.ingress_preparation().map(|prep| (prep, prepared)),
        )
        .await
    }

    pub(super) async fn new_inline(
        config: &AdmissionMaskContext<'_>,
        times: &BatchEventTimes<'_>,
        start: usize,
        length: usize,
        context: &StreamOperatorContext<'_>,
        quantum: &mut columnar_quantum::Quantum,
    ) -> Result<Self> {
        Self::new_with_source(config, times, (start, length), context, quantum, None).await
    }

    async fn new_with_source(
        config: &AdmissionMaskContext<'_>,
        times: &BatchEventTimes<'_>,
        slice: (usize, usize),
        context: &StreamOperatorContext<'_>,
        quantum: &mut columnar_quantum::Quantum,
        source: Option<(&crate::operator::ingress::Preparation, &mut PreparedMasks)>,
    ) -> Result<Self> {
        let (_, length) = slice;
        debug_assert!(length <= 64);
        let watermark = watermark_for(config);
        let threshold = retain_threshold(config);
        quantum
            .step(context, mask_visits(times.unit, watermark, threshold), 512)
            .await?;
        // Account the same logical work on the owner, regardless of where the
        // pure facts were computed. Temporal decisions use current state only.
        for _ in &config.plan.key_indices {
            quantum.step(context, 1, 0).await?;
        }
        let pure = read_pure_masks(config, times, slice, context, source).await?;
        let (late, retain) = temporal_masks(
            &pure.times,
            low_bits(length) & !pure.null_time & !pure.conversion_error,
            watermark,
            threshold,
        );
        #[cfg(test)]
        note_join_work(|work| work.admission_mask_blocks += 1);
        Ok(Self {
            times: pure.times,
            null_time: pure.null_time,
            conversion_error: pure.conversion_error,
            null_key: pure.null_key,
            late,
            retain,
            watermark,
        })
    }

    pub(super) fn all_admitted(&self, length: usize) -> bool {
        (self.null_time | self.conversion_error | self.null_key | self.late) & low_bits(length) == 0
    }

    pub(super) fn admitted_time(&self, offset: usize) -> EventTime {
        EventTime::from_micros(self.times[offset])
    }

    pub(super) fn at(
        &self,
        offset: usize,
        name: &str,
        ingress: &str,
        anti_left: bool,
    ) -> Result<RowAdmission> {
        let bit = 1_u64 << offset;
        if self.null_time & bit != 0 {
            return Ok(null_admission(anti_left, DropKind::NullEventTime));
        }
        if self.conversion_error & bit != 0 {
            return Err(operator_reason(
                name,
                crate::StreamingFailureReason::JoinTimeConversionFailed,
                &format!("{ingress} event time cannot be represented"),
            ));
        }
        if self.null_key & bit != 0 && (!anti_left || self.late & bit == 0) {
            return Ok(null_admission(anti_left, DropKind::NullKey));
        }
        if self.late & bit != 0 {
            let lateness = u64::try_from(self.watermark - i128::from(self.times[offset]))
                .map_err(|_| counter_overflow(name, "lateness"))?;
            return Ok(RowAdmission::Dropped(DropKind::Late(lateness)));
        }
        Ok(RowAdmission::Admitted(EventTime::from_micros(
            self.times[offset],
        )))
    }

    pub(super) fn retained_bits(&self, offsets: std::ops::Range<usize>) -> u64 {
        (self.retain >> offsets.start) & low_bits(offsets.len())
    }
    pub(super) fn retain(&self, offset: usize) -> bool {
        self.retain & (1_u64 << offset) != 0
    }
}

fn null_admission(anti_left: bool, kind: DropKind) -> RowAdmission {
    if anti_left {
        RowAdmission::Unmatchable
    } else {
        RowAdmission::Dropped(kind)
    }
}

fn low_bits(length: usize) -> u64 {
    if length == 64 {
        u64::MAX
    } else {
        (1_u64 << length) - 1
    }
}

fn valid_bits(array: &dyn Array, start: usize, length: usize) -> u64 {
    array.nulls().map_or_else(
        || low_bits(length),
        |nulls| {
            let bits = nulls.inner();
            BitChunks::new(bits.values(), bits.offset() + start, length)
                .iter_padded()
                .next()
                .unwrap_or(0)
        },
    )
}

fn normalize_times(values: &[i64], unit: TimeUnit, mut valid: u64) -> ([i64; 64], u64) {
    let mut times = [0; 64];
    if unit == TimeUnit::Microsecond {
        times[..values.len()].copy_from_slice(values);
        return (times, 0);
    }
    let mut errors = 0;
    while valid != 0 {
        #[cfg(test)]
        note_join_work(|work| work.normalized_time_visits += 1);
        let offset = valid.trailing_zeros() as usize;
        match normalize_time(values[offset], unit) {
            Some(time) => times[offset] = time,
            None => errors |= 1_u64 << offset,
        }
        valid &= valid - 1;
    }
    (times, errors)
}

fn normalize_time(value: i64, unit: TimeUnit) -> Option<i64> {
    match unit {
        TimeUnit::Second => value.checked_mul(1_000_000),
        TimeUnit::Millisecond => value.checked_mul(1_000),
        TimeUnit::Microsecond => Some(value),
        TimeUnit::Nanosecond => Some(value.div_euclid(1_000)),
    }
}

fn retain_threshold(config: &AdmissionMaskContext<'_>) -> i128 {
    let Some(opposite) = config.opposite else {
        return i128::MIN;
    };
    if opposite.state() == crate::IngressState::Ended {
        return i128::MAX;
    }
    let extension = if config.plan.incoming_is_left {
        config.bounds.after_micros
    } else {
        config.bounds.before_micros
    };
    opposite.watermark().map_or(i128::MIN, |time| {
        i128::from(time.as_micros()) - i128::from(extension)
    })
}

fn temporal_masks(
    times: &[i64; 64],
    mut valid: u64,
    watermark: i128,
    threshold: i128,
) -> (u64, u64) {
    if let Some(retain) = constant_retention(watermark, threshold) {
        return (0, if retain { valid } else { 0 });
    }
    let mut late = 0;
    let mut retain = 0;
    while valid != 0 {
        #[cfg(test)]
        note_join_work(|work| work.temporal_mask_visits += 1);
        let offset = valid.trailing_zeros() as usize;
        let time = i128::from(times[offset]);
        late |= u64::from(time < watermark) << offset;
        retain |= u64::from(time >= threshold) << offset;
        valid &= valid - 1;
    }
    (late, retain)
}

fn constant_retention(watermark: i128, threshold: i128) -> Option<bool> {
    if watermark != i128::MIN {
        return None;
    }
    match threshold {
        i128::MIN => Some(true),
        i128::MAX => Some(false),
        _ => None,
    }
}

fn mask_visits(unit: TimeUnit, watermark: i128, threshold: i128) -> usize {
    if unit == TimeUnit::Microsecond && constant_retention(watermark, threshold).is_some() {
        1
    } else {
        64
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::{join_work, reset_join_work};
    use super::*;

    pub(in crate::operator::join) fn assert_microsecond_copy_skips_scalar_normalization() {
        for length in [0, 1, 63, 64] {
            let values = (0..length)
                .map(|row| match row % 3 {
                    0 => i64::MIN,
                    1 => i64::MAX,
                    _ => -1,
                })
                .collect::<Vec<_>>();
            let valid = low_bits(length) & 0xaaaa_aaaa_aaaa_aaaa;
            reset_join_work();
            let (times, errors) = normalize_times(&values, TimeUnit::Microsecond, valid);
            assert_eq!(errors, 0);
            for row in 0..length {
                if valid & (1_u64 << row) != 0 {
                    assert_eq!(times[row], values[row]);
                }
            }
            assert!(times[length..].iter().all(|&value| value == 0));
            assert_eq!(join_work().normalized_time_visits, 0);
        }
    }

    pub(in crate::operator::join) fn assert_constant_temporal_masks_skip_scalar_rows() {
        let mut times = [0; 64];
        times[0] = i64::MIN;
        times[63] = i64::MAX;
        for valid in [0, 1, 0xaaaa_aaaa_aaaa_aaaa, u64::MAX] {
            for (threshold, retained) in [(i128::MIN, valid), (i128::MAX, 0)] {
                reset_join_work();
                assert_eq!(
                    temporal_masks(&times, valid, i128::MIN, threshold),
                    (0, retained)
                );
                assert_eq!(join_work().temporal_mask_visits, 0);
            }
        }
    }

    pub(in crate::operator::join) fn assert_vectorized_masks_equal_scalar_units_and_finite_boundaries()
     {
        let values = [i64::MIN, -1_001, -1, 0, 1, 1_001, i64::MAX];
        for unit in [
            TimeUnit::Second,
            TimeUnit::Millisecond,
            TimeUnit::Microsecond,
            TimeUnit::Nanosecond,
        ] {
            for valid in [0, 0x55, 0x7f] {
                let (times, errors) = normalize_times(&values, unit, valid);
                for (row, &value) in values.iter().enumerate() {
                    if valid & (1 << row) != 0 {
                        assert_eq!(
                            errors & (1 << row) != 0,
                            normalize_time(value, unit).is_none()
                        );
                    }
                }
                for watermark in [i128::MIN, i128::from(i64::MIN), 0, i128::from(i64::MAX)] {
                    for threshold in [
                        i128::MIN,
                        i128::from(i64::MIN),
                        0,
                        i128::from(i64::MAX),
                        i128::MAX,
                    ] {
                        let present = valid & !errors;
                        let expected = (0..values.len())
                            .filter(|&row| present & (1 << row) != 0)
                            .fold((0, 0), |(late, retain), row| {
                                let time = i128::from(normalize_time(values[row], unit).unwrap());
                                (
                                    late | (u64::from(time < watermark) << row),
                                    retain | (u64::from(time >= threshold) << row),
                                )
                            });
                        assert_eq!(
                            temporal_masks(&times, present, watermark, threshold),
                            expected
                        );
                    }
                }
            }
        }
    }
}
