use super::{StreamJoinOperator, production};
use crate::{
    Batch, BatchMetadata, BatchOperator, BatchOperatorContext, EdgeCollector, OperatorMetadata,
    Result, RunContext, StreamJobContext, StreamOperator, StreamOperatorContext,
};
use async_trait::async_trait;
use datafusion::arrow::record_batch::RecordBatch;
use std::collections::BTreeMap;

const FINITE_MAX_LANES: usize = 8;

#[async_trait]
impl BatchOperator for StreamJoinOperator {
    async fn process(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        context: &BatchOperatorContext<'_>,
    ) -> Result<BTreeMap<String, Batch>> {
        self.process_finite(inputs, context.run).await
    }
}

fn finite_workers() -> usize {
    tokio::runtime::Handle::try_current()
        .map_or(1, |handle| handle.metrics().num_workers())
        .clamp(1, FINITE_MAX_LANES)
}

impl StreamJoinOperator {
    pub(crate) async fn process_finite(
        &self,
        inputs: &BTreeMap<String, Batch>,
        run: &RunContext,
    ) -> Result<BTreeMap<String, Batch>> {
        run.check_cancelled()?;
        let mut scratch = Self::new(
            &self.name,
            self.input_schema(0).clone(),
            self.input_schema(1).clone(),
            self.spec.clone(),
        )?;
        let workers = finite_workers();
        let mut run_core = production::RunCore::new(&mut scratch)?;
        run_core.set_finite_parallel_workers(workers);
        scratch.run_core = Some(Box::new(run_core));
        let job = StreamJobContext::new(
            1,
            run.run_id(),
            run.settings().clone(),
            run.deadline().copied(),
            run.cancellation().clone(),
        )
        .with_checkpointing(false);
        self.run_finite_job(&mut scratch, inputs, run, &job).await
    }

    async fn run_finite_job(
        &self,
        scratch: &mut Self,
        inputs: &BTreeMap<String, Batch>,
        run: &RunContext,
        job: &StreamJobContext,
    ) -> Result<BTreeMap<String, Batch>> {
        let name = scratch.name.clone();
        let context = StreamOperatorContext::new(job, &name, None);
        let mut output = EdgeCollector::new(scratch.output_ports().to_vec());
        for side in ["left", "right"] {
            let input = required(inputs, side, &scratch.name)?;
            scratch
                .process_data(side, input.clone(), &context, &mut output)
                .await?;
        }
        if self.spec.join_type == super::StreamJoinType::LeftAnti {
            scratch.on_end(&context, &mut output).await?;
        }
        run.check_cancelled()?;
        collect_finite_output(scratch, &mut output)
    }
}

fn collect_finite_output(
    scratch: &StreamJoinOperator,
    output: &mut EdgeCollector,
) -> Result<BTreeMap<String, Batch>> {
    let schema = scratch.output_ports[0]
        .schema()
        .expect("compiled Join output schema");
    let mut records = Vec::new();
    for message in output.drain("output") {
        let batch = message.as_data().expect("finite Join emits data only");
        records.extend(batch.table_payload()?.batches().iter().cloned());
    }
    if records.is_empty() {
        records.push(RecordBatch::new_empty(schema.clone()));
    }
    let metadata = BatchMetadata::new(&scratch.name, 0, BTreeMap::new())?;
    Ok(BTreeMap::from([(
        "output".into(),
        Batch::table(records, metadata)?,
    )]))
}

fn required<'a>(inputs: &'a BTreeMap<String, Batch>, side: &str, name: &str) -> Result<&'a Batch> {
    inputs
        .get(side)
        .ok_or_else(|| super::operator_error(name, &format!("missing required {side} input")))
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc, time::Duration};

    use datafusion::arrow::{
        array::{Float64Array, StringArray, TimestampMicrosecondArray},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use crate::{
        Batch, BatchMetadata, BatchOperator, BatchOperatorContext, CancellationToken,
        JoinStateLimits, JoinTimeBounds, RunContext, StreamJoinOperator, StreamJoinSpec,
    };

    fn join_dim_inputs(left_rows: usize, syms: usize) -> (Arc<Schema>, Batch, Arc<Schema>, Batch) {
        let ts = |n: &str| {
            Field::new(
                n,
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            )
        };
        let ls = Arc::new(Schema::new(vec![
            ts("t_l"),
            Field::new("sym", DataType::Utf8, false),
            Field::new("v", DataType::Float64, false),
        ]));
        let rs = Arc::new(Schema::new(vec![
            ts("t_r"),
            Field::new("sym", DataType::Utf8, false),
            Field::new("f", DataType::Float64, false),
        ]));
        let base = 1_700_000_000_000_000_i64;
        let lt: Vec<i64> = (0..left_rows)
            .map(|r| base + i64::try_from(r / syms).unwrap() * 1_000_000)
            .collect();
        let lsym: Vec<String> = (0..left_rows)
            .map(|r| format!("S{:03}", r % syms))
            .collect();
        let lv: Vec<f64> = (0..left_rows)
            .map(|r| f64::from(u32::try_from(r).unwrap()) * 0.5)
            .collect();
        let rt = vec![base; syms];
        let rsym: Vec<String> = (0..syms).map(|i| format!("S{i:03}")).collect();
        let rf: Vec<f64> = (0..syms)
            .map(|i| 1.0 + f64::from(u32::try_from(i).unwrap()) * 0.01)
            .collect();
        let lrec = RecordBatch::try_new(
            Arc::clone(&ls),
            vec![
                Arc::new(TimestampMicrosecondArray::from(lt).with_timezone("UTC")),
                Arc::new(StringArray::from(lsym)),
                Arc::new(Float64Array::from(lv)),
            ],
        )
        .unwrap();
        let rrec = RecordBatch::try_new(
            Arc::clone(&rs),
            vec![
                Arc::new(TimestampMicrosecondArray::from(rt).with_timezone("UTC")),
                Arc::new(StringArray::from(rsym)),
                Arc::new(Float64Array::from(rf)),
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
    async fn parallel_finite_join_dim_and_windowed_match_serial() {
        let (ls, lb, rs, rb) = join_dim_inputs(40_000, 64);
        let spec_dim = StreamJoinSpec::inner(
            ["sym"],
            ["sym"],
            "t_l",
            "t_r",
            JoinTimeBounds::new(Duration::from_hours(24), Duration::from_hours(24)).unwrap(),
            JoinStateLimits::new(200_000, 128 * 1024 * 1024, 200_000).unwrap(),
        )
        .unwrap();
        let mut par_op =
            StreamJoinOperator::new("j", Arc::clone(&ls), Arc::clone(&rs), spec_dim.clone())
                .unwrap();
        let mut ser_op =
            StreamJoinOperator::new("j", Arc::clone(&ls), Arc::clone(&rs), spec_dim).unwrap();
        let inputs = BTreeMap::from([("left".into(), lb.clone()), ("right".into(), rb)]);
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

        let spec_win = StreamJoinSpec::inner(
            ["sym"],
            ["sym"],
            "t_l",
            "t_l",
            JoinTimeBounds::new(Duration::from_secs(1), Duration::from_secs(1)).unwrap(),
            JoinStateLimits::new(200_000, 128 * 1024 * 1024, 500_000).unwrap(),
        )
        .unwrap();
        let mut par_w =
            StreamJoinOperator::new("jw", Arc::clone(&ls), Arc::clone(&ls), spec_win.clone())
                .unwrap();
        let mut ser_w = StreamJoinOperator::new("jw", Arc::clone(&ls), ls, spec_win).unwrap();
        let w_inputs = BTreeMap::from([("left".into(), lb.clone()), ("right".into(), lb)]);
        let par_res = par_w
            .process(&w_inputs, &BatchOperatorContext { run: &run })
            .await
            .unwrap();
        let ser_rt2 = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ser_res = tokio::task::spawn_blocking(move || {
            let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
            ser_rt2.block_on(ser_w.process(&w_inputs, &BatchOperatorContext { run: &run }))
        })
        .await
        .unwrap()
        .unwrap();
        let pwt = par_res["output"].table_payload().unwrap();
        let swt = ser_res["output"].table_payload().unwrap();
        assert_eq!(
            concat_batches(pwt.schema(), pwt.batches()).unwrap(),
            concat_batches(swt.schema(), swt.batches()).unwrap()
        );
    }
}
