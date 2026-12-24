//! One complete history per invocation; compiled operators retain no candidates.
use super::{
    StreamAsofJoinOperator,
    kernel::{FiniteContext, KernelContext},
};
use crate::{
    Batch, BatchMetadata, BatchOperator, BatchOperatorContext, CalcFlowError, Result,
    StreamCollector,
};
use async_trait::async_trait;
use datafusion::arrow::record_batch::RecordBatch;
use std::collections::BTreeMap;

#[derive(Default)]
struct Output(Vec<RecordBatch>);
#[async_trait]
impl StreamCollector for Output {
    async fn emit(&mut self, _port: &str, batch: Batch) -> Result<()> {
        self.0.extend_from_slice(batch.table_payload()?.batches());
        Ok(())
    }
}

#[async_trait]
impl BatchOperator for StreamAsofJoinOperator {
    async fn process(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        context: &BatchOperatorContext<'_>,
    ) -> Result<BTreeMap<String, Batch>> {
        context.run.check_cancelled()?;
        let mut scratch = Self::new(
            &self.name,
            self.schemas[0].clone(),
            self.schemas[1].clone(),
            self.spec.clone(),
        )?;
        scratch.finite_run(inputs, context.run).await
    }
}
impl StreamAsofJoinOperator {
    async fn finite_run(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        run: &crate::RunContext,
    ) -> Result<BTreeMap<String, Batch>> {
        let workers = tokio::runtime::Handle::try_current()
            .map_or(1, |handle| handle.metrics().num_workers());
        self.state.set_finite_parallel_workers(workers);
        let left_rows = inputs.get("left").map_or(0, Batch::num_rows);
        let context = FiniteContext::new(run, self.spec.limits().max_state_bytes(), left_rows);
        let result = self.finite_execute(inputs, run, &context).await;
        context.close().await;
        result
    }
    async fn finite_execute(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        run: &crate::RunContext,
        context: &dyn KernelContext,
    ) -> Result<BTreeMap<String, Batch>> {
        self.finite_admission(inputs, context).await?;
        // Both complete histories are admitted before any prefix can be finalized.
        self.status.left.ended = true;
        self.status.right.ended = true;
        let mut output = Output::default();
        self.finalize(None, true, context, &mut output).await?;
        run.check_cancelled()?;
        self.finite_batch(output)
    }
    async fn finite_admission(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        context: &dyn KernelContext,
    ) -> Result<()> {
        let left = required(inputs, "left")?;
        let right = required(inputs, "right")?;
        self.inputs[0].validate(left, "left")?;
        self.inputs[1].validate(right, "right")?;
        self.admit_batch("left", left, context).await?;
        self.admit_batch("right", right, context).await
    }
    fn finite_batch(&self, mut output: Output) -> Result<BTreeMap<String, Batch>> {
        if output.0.is_empty() {
            output
                .0
                .push(RecordBatch::new_empty(self.schemas[2].clone()));
        }
        let metadata = BatchMetadata::new(&self.name, 0, BTreeMap::new())?;
        Ok(BTreeMap::from([(
            "output".into(),
            Batch::table(output.0, metadata)?,
        )]))
    }
}

fn required<'a>(inputs: &'a BTreeMap<String, Batch>, side: &str) -> Result<&'a Batch> {
    inputs
        .get(side)
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: format!("inputs.{side}"),
            message: "required ASOF input is missing".into(),
        })
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc, time::Duration};

    use datafusion::arrow::{
        array::{Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use crate::{
        AsofJoinSide, AsofStateLimits, Batch, BatchMetadata, BatchOperator, BatchOperatorContext,
        CalcFlowError, CancellationToken, RunContext, StreamAsofJoinOperator, StreamAsofJoinSpec,
    };

    fn asof_inputs(rows: usize, aligned: bool) -> (Arc<Schema>, Batch, Arc<Schema>, Batch) {
        let ts = |n: &str| {
            Field::new(
                n,
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            )
        };
        let ls = Arc::new(Schema::new(vec![
            ts("trade_time"),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let rs = Arc::new(Schema::new(vec![
            ts("quote_time"),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("bid", DataType::Float64, false),
        ]));
        let syms = 64;
        let base = 1_700_000_000_000_000_i64;
        let rt: Vec<i64> = (0..rows)
            .map(|r| base + i64::try_from(r / syms).unwrap() * 1_000_000)
            .collect();
        let lt: Vec<i64> = (0..rows)
            .map(|r| {
                let b = base + i64::try_from(r / syms).unwrap() * 1_000_000;
                if aligned {
                    b
                } else {
                    b + 100_000 + i64::try_from(r % 7).unwrap() * 20_000
                }
            })
            .collect();
        let s: Vec<String> = (0..rows).map(|r| format!("S{:03}", r % syms)).collect();
        let seqs: Vec<u64> = (0..rows).map(|r| u64::try_from(r).unwrap()).collect();
        let lp: Vec<f64> = (0..rows)
            .map(|r| 100.0 + f64::from(u32::try_from(r % 97).unwrap()))
            .collect();
        let rb: Vec<f64> = (0..rows)
            .map(|r| 99.5 + f64::from(u32::try_from(r % 89).unwrap()))
            .collect();
        let lrec = RecordBatch::try_new(
            Arc::clone(&ls),
            vec![
                Arc::new(TimestampMicrosecondArray::from(lt).with_timezone("UTC")),
                Arc::new(StringArray::from(s.clone())),
                Arc::new(UInt64Array::from(seqs.clone())),
                Arc::new(Float64Array::from(lp)),
            ],
        )
        .unwrap();
        let rrec = RecordBatch::try_new(
            Arc::clone(&rs),
            vec![
                Arc::new(TimestampMicrosecondArray::from(rt).with_timezone("UTC")),
                Arc::new(StringArray::from(s)),
                Arc::new(UInt64Array::from(seqs)),
                Arc::new(Float64Array::from(rb)),
            ],
        )
        .unwrap();
        (
            ls,
            Batch::table(vec![lrec], BatchMetadata::default()).unwrap(),
            rs,
            Batch::table(vec![rrec], BatchMetadata::default()).unwrap(),
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_finite_asof_nonaligned_and_aligned_match_serial() {
        for aligned in [false, true] {
            let (ls, lb, rs, rb) = asof_inputs(40_000, aligned);
            let spec = StreamAsofJoinSpec::new(
                AsofJoinSide::new(
                    vec!["symbol".into()],
                    "trade_time".into(),
                    vec!["seq".into()],
                    "left".into(),
                )
                .unwrap(),
                AsofJoinSide::new(
                    vec!["symbol".into()],
                    "quote_time".into(),
                    vec!["seq".into()],
                    "right".into(),
                )
                .unwrap(),
                Duration::from_secs(10),
                AsofStateLimits::new(200_000, 128 * 1024 * 1024).unwrap(),
            )
            .unwrap();
            let mut par_op =
                StreamAsofJoinOperator::new("asof", Arc::clone(&ls), Arc::clone(&rs), spec.clone())
                    .unwrap();
            let mut ser_op = StreamAsofJoinOperator::new("asof", ls, rs, spec).unwrap();
            let inputs = BTreeMap::from([("left".into(), lb), ("right".into(), rb)]);
            let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
            let par = par_op
                .process(&inputs, &BatchOperatorContext { run: &run })
                .await
                .unwrap();
            let ser_rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let ser = tokio::task::spawn_blocking(move || {
                let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
                ser_rt.block_on(ser_op.process(&inputs, &BatchOperatorContext { run: &run }))
            })
            .await
            .unwrap()
            .unwrap();
            let pt = par["output"].table_payload().unwrap();
            let st = ser["output"].table_payload().unwrap();
            assert_eq!(
                concat_batches(pt.schema(), pt.batches()).unwrap(),
                concat_batches(st.schema(), st.batches()).unwrap()
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn parallel_finite_asof_cancellation_drains_cleanly() {
        let (ls, lb, rs, rb) = asof_inputs(40_000, false);
        let spec = StreamAsofJoinSpec::new(
            AsofJoinSide::new(
                vec!["symbol".into()],
                "trade_time".into(),
                vec!["seq".into()],
                "left".into(),
            )
            .unwrap(),
            AsofJoinSide::new(
                vec!["symbol".into()],
                "quote_time".into(),
                vec!["seq".into()],
                "right".into(),
            )
            .unwrap(),
            Duration::from_secs(10),
            AsofStateLimits::new(200_000, 128 * 1024 * 1024).unwrap(),
        )
        .unwrap();
        let mut op = StreamAsofJoinOperator::new("asof", ls, rs, spec).unwrap();
        let token = CancellationToken::new();
        token.cancel();
        let run = RunContext::new(BTreeMap::new(), None, token).unwrap();
        let inputs = BTreeMap::from([("left".into(), lb), ("right".into(), rb)]);
        let err = op
            .process(&inputs, &BatchOperatorContext { run: &run })
            .await
            .unwrap_err();
        assert!(matches!(err, CalcFlowError::Cancelled { .. }));
    }
}
