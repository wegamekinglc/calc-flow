//! Shared Rust fixtures and assertions for the batch and streaming examples.

#[path = "mod.rs"]
mod support;

use calc_flow::arrow::{
    array::{Array, Float64Array, Int8Array, StringArray, TimestampMicrosecondArray, UInt64Array},
    datatypes::{DataType, Field, Schema, TimeUnit},
    record_batch::RecordBatch,
};
use calc_flow::{
    AggregateFunction, AsofJoinSide, AsofStateLimits, Batch, BatchMetadata, CompileMode,
    CompileOptions, DataFusionConfig, ExecutionOptions, InputOptions, Program, Result, SinkBinding,
    SourceBinding, StreamAsofJoinSpec, StreamExecutionPlan, StreamRequirements, StreamingRunner,
    StreamingRunnerOptions, TableExpr, UdfRegistry, WindowSpec, table_input,
};
use std::{collections::BTreeMap, sync::Arc, time::Duration};
pub use support::ExampleResult;
use support::{
    CollectSink, Collected, ReplaySource, completed, i64_values, ints, schema, strings, table,
    times, uints,
};

pub struct Case {
    program: Program,
    inputs: BTreeMap<String, Vec<Batch>>,
    watermark: Option<i64>,
    check: fn(&[Batch], CompileMode),
}

fn records(batches: &[Batch]) -> impl Iterator<Item = &RecordBatch> {
    batches
        .iter()
        .flat_map(|batch| batch.table_payload().unwrap().batches())
}

fn fixture(
    name: &str,
    output: TableExpr,
    inputs: BTreeMap<String, Vec<Batch>>,
    check: fn(&[Batch], CompileMode),
) -> Result<Case> {
    Ok(Case {
        program: Program::new(
            name,
            CompileMode::Batch,
            BTreeMap::from([("result".into(), output)]),
        )?,
        inputs,
        watermark: None,
        check,
    })
}

pub async fn batch(case: Case) -> ExampleResult {
    let plan = case
        .program
        .with_datafusion_config(DataFusionConfig::default())
        .compile_batch(&UdfRegistry::new().snapshot(), &CompileOptions::default())
        .await?;
    let inputs = case
        .inputs
        .into_iter()
        .map(|(name, batches)| {
            Ok((
                name,
                Batch::table(
                    records(&batches).cloned().collect(),
                    BatchMetadata::default(),
                )?,
            ))
        })
        .collect::<Result<_>>()?;
    let result = plan.execute(inputs, ExecutionOptions::default()).await?;
    (case.check)(
        std::slice::from_ref(&result.outputs["result"]),
        CompileMode::Batch,
    );
    println!("{}: batch result verified", case.program.name());
    Ok(())
}

pub async fn stream(case: Case) -> ExampleResult {
    let output: Collected = Arc::default();
    run_stream(&case.program, case.inputs, case.watermark, &output).await?;
    (case.check)(&output.lock().await, CompileMode::Stream);
    println!("{}: stream result verified at EOF", case.program.name());
    Ok(())
}

async fn run_stream(
    program: &Program,
    inputs: BTreeMap<String, Vec<Batch>>,
    watermark: Option<i64>,
    output: &Collected,
) -> ExampleResult {
    let plan = program
        .for_mode(CompileMode::Stream)?
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
            &CompileOptions::default(),
        )
        .await?;
    let job = stream_runner(plan, inputs, watermark, output)?
        .start()
        .await?;
    completed(&job).await?;
    Ok(())
}

fn stream_runner(
    plan: StreamExecutionPlan,
    inputs: BTreeMap<String, Vec<Batch>>,
    watermark: Option<i64>,
    output: &Collected,
) -> Result<StreamingRunner> {
    let sources = inputs
        .into_iter()
        .map(|(name, batches)| replay_binding(batches, watermark).map(|binding| (name, binding)))
        .collect::<Result<_>>()?;
    let sink = SinkBinding::ordinary("example", CollectSink(Arc::clone(output)))?;
    let sinks = BTreeMap::from([("result".into(), vec![sink])]);
    StreamingRunner::with_options(plan, sources, sinks, StreamingRunnerOptions::default())
}

fn replay_binding(batches: Vec<Batch>, watermark: Option<i64>) -> Result<SourceBinding> {
    let input_schema = schema(&batches[0]);
    let mut events = batches
        .into_iter()
        .enumerate()
        .map(|(index, batch)| support::data(batch, index + 1))
        .collect::<Result<Vec<_>>>()?;
    events.extend(watermark.map(support::watermark));
    Ok(ReplaySource::new(events)
        .with_exact_schema(input_schema)
        .binding())
}

pub fn order_totals() -> Result<Case> {
    let order_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int64, false),
        Field::new("quantity", DataType::Int64, false),
        Field::new("price", DataType::Float64, true),
    ]));
    let orders = |ids: &[i64], quantity: &[i64], price: Vec<Option<f64>>| {
        let record = RecordBatch::try_new(
            order_schema.clone(),
            vec![
                ints(ids),
                ints(quantity),
                Arc::new(Float64Array::from(price)),
            ],
        )
        .unwrap();
        Batch::table(vec![record], BatchMetadata::default())
    };
    let batches = vec![
        orders(&[1, 2], &[2, 1], vec![Some(10.0), Some(5.0)])?,
        orders(&[3, 4], &[3, 4], vec![Some(10.0), None])?,
    ];
    let input = table_input("orders", order_schema, InputOptions::default())?;
    let result = calc_flow::sql::sql(
        "SELECT order_id, CAST(quantity AS DOUBLE) * price * 0.9 AS net FROM orders WHERE CAST(quantity AS DOUBLE) * price >= 20",
        BTreeMap::from([("orders".into(), input)]),
    )?;
    fixture(
        "order_totals",
        result,
        BTreeMap::from([("orders".into(), batches)]),
        |output, _| {
            let ids = i64_values(output, "order_id");
            let net = support::f64_values(output, "net");
            let mut actual: Vec<_> = ids.into_iter().zip(net).collect();
            actual.sort_by_key(|row| row.0);
            assert_eq!(actual, [(Some(1), Some(18.0)), (Some(3), Some(27.0))]);
        },
    )
}

pub fn grouped_totals() -> Result<Case> {
    let batches = vec![
        table(vec![
            ("account", strings(&["b", "a"])),
            ("quantity", ints(&[2, 1])),
        ]),
        table(vec![
            ("account", strings(&["a", "b", "a"])),
            ("quantity", ints(&[4, -1, 3])),
        ]),
    ];
    let input = table_input("trades", schema(&batches[0]), InputOptions::default())?;
    let result = calc_flow::sql::sql(
        "SELECT account, SUM(quantity) AS total FROM trades GROUP BY account",
        BTreeMap::from([("trades".into(), input)]),
    )?;
    fixture(
        "grouped_totals",
        result,
        BTreeMap::from([("trades".into(), batches)]),
        |output, mode| {
            let snapshots = output
                .iter()
                .map(|batch| {
                    let names = records(std::slice::from_ref(batch))
                        .flat_map(|record| {
                            record
                                .column_by_name("account")
                                .unwrap()
                                .as_any()
                                .downcast_ref::<StringArray>()
                                .unwrap()
                                .iter()
                        })
                        .collect::<Vec<_>>();
                    let values = i64_values(std::slice::from_ref(batch), "total");
                    assert_eq!(names.len(), values.len());
                    let mut groups: Vec<_> = names.into_iter().zip(values).collect();
                    groups.sort_unstable();
                    groups
                })
                .collect::<Vec<_>>();
            let first = vec![(Some("a"), Some(1)), (Some("b"), Some(2))];
            let last = vec![(Some("a"), Some(8)), (Some("b"), Some(1))];
            match mode {
                CompileMode::Batch => assert_eq!(snapshots, [last]),
                CompileMode::Stream => assert_eq!(snapshots, [first, last]),
            }
        },
    )
}

pub fn tumbling_window() -> Result<Case> {
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("q", DataType::Int8, true),
    ]));
    let trades = |ts: &[i64], q: Vec<Option<i8>>| {
        let record = RecordBatch::try_new(
            schema.clone(),
            vec![times(ts), Arc::new(Int8Array::from(q))],
        )
        .unwrap();
        Batch::table(vec![record], BatchMetadata::default())
    };
    let input = table_input("trades", schema.clone(), InputOptions::default())?;
    let result = input.window(
        WindowSpec::tumbling("ts", Duration::from_micros(10))?
            .aggregate(AggregateFunction::Count, "q", "n")?
            .aggregate(AggregateFunction::Sum, "q", "volume")?,
    )?;
    let batches = vec![
        trades(&[-1, 0], vec![Some(2), Some(3)])?,
        trades(&[9, 10], vec![None, Some(5)])?,
    ];
    fixture(
        "tumbling_window",
        result,
        BTreeMap::from([("trades".into(), batches)]),
        |output, _| {
            let mut actual = records(output)
                .flat_map(|record| {
                    let starts = record
                        .column(0)
                        .as_any()
                        .downcast_ref::<TimestampMicrosecondArray>()
                        .unwrap();
                    let ends = record
                        .column(1)
                        .as_any()
                        .downcast_ref::<TimestampMicrosecondArray>()
                        .unwrap();
                    let counts = record
                        .column(2)
                        .as_any()
                        .downcast_ref::<UInt64Array>()
                        .unwrap();
                    let volumes = record
                        .column(3)
                        .as_any()
                        .downcast_ref::<calc_flow::arrow::array::Int64Array>()
                        .unwrap();
                    starts
                        .iter()
                        .zip(ends.iter())
                        .zip(counts.iter().zip(volumes.iter()))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(
                actual,
                [
                    ((Some(-10), Some(0)), (Some(1), Some(2))),
                    ((Some(0), Some(10)), (Some(1), Some(3))),
                    ((Some(10), Some(20)), (Some(1), Some(5))),
                ]
            );
        },
    )
}

pub fn union_all() -> Result<Case> {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)]));
    let values = |values: Vec<Option<i64>>| {
        let data = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(calc_flow::arrow::array::Int64Array::from(values))],
        )
        .unwrap();
        Batch::table(vec![data], BatchMetadata::default())
    };
    let a = table_input("a", schema.clone(), InputOptions::default())?;
    let b = table_input("b", schema.clone(), InputOptions::default())?;
    fixture(
        "union_all",
        a.union_all(&b)?,
        BTreeMap::from([
            ("a".into(), vec![values(vec![Some(1), None, Some(1)])?]),
            ("b".into(), vec![values(vec![Some(1), Some(2)])?]),
        ]),
        |output, _| {
            let mut rows = i64_values(output, "x");
            rows.sort_unstable();
            assert_eq!(rows, [None, Some(1), Some(1), Some(1), Some(2)]);
        },
    )
}

pub fn asof_join() -> Result<Case> {
    let ticks = |ts: &[i64], seq: &[u64]| {
        table(vec![
            ("k", ints(&vec![1; ts.len()])),
            ("ts", times(ts)),
            ("seq", uints(seq)),
        ])
    };
    let left = ticks(&[10, 20], &[1, 2]);
    let right = ticks(&[8, 9, 9], &[1, 2, 10]);
    let joined = asof_output(&left, &right)?;
    let mut case = fixture(
        "asof_join",
        joined,
        BTreeMap::from([("a".into(), vec![left]), ("b".into(), vec![right])]),
        check_asof,
    )?;
    // Supply progress on both inputs, then let EOF finalize all observations.
    case.watermark = Some(0);
    Ok(case)
}

fn asof_output(left: &Batch, right: &Batch) -> Result<TableExpr> {
    let options = InputOptions {
        entity_by: vec!["k".into()],
        event_time: Some("ts".into()),
        sequence_by: vec!["seq".into()],
    };
    let a = table_input("a", schema(left), options.clone())?;
    let b = table_input("b", schema(right), options)?;
    a.asof_join(&b, asof_spec()?)
}

fn check_asof(output: &[Batch], _: CompileMode) {
    let mut rows = records(output)
        .flat_map(|record| {
            let left = record
                .column_by_name("left__seq")
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let right = record
                .column_by_name("right__seq")
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let times = record
                .column_by_name("right__ts")
                .unwrap()
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .unwrap();
            left.iter()
                .zip(right.iter().zip(times.iter()))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(
        rows,
        [(Some(1), (Some(10), Some(9))), (Some(2), (None, None))]
    );
}

fn asof_spec() -> Result<StreamAsofJoinSpec> {
    let side = |prefix: &str| {
        AsofJoinSide::new(
            vec!["k".into()],
            "ts".into(),
            vec!["seq".into()],
            prefix.into(),
        )
    };
    StreamAsofJoinSpec::new(
        side("left")?,
        side("right")?,
        Duration::from_micros(2),
        AsofStateLimits::new(100, 1_048_576)?,
    )
}
