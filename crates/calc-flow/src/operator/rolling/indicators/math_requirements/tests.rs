use std::sync::Arc;

use datafusion::arrow::datatypes::{Field, Schema, TimeUnit};
use serde_json::json;

use super::*;
use crate::operator::rolling::{BufferedRow, RollingHistories, RollingOperator, RollingSpec};

fn operator() -> RollingOperator {
    let schema = Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("entity", DataType::Utf8, false),
        Field::new("seq", DataType::UInt64, false),
        Field::new("price", DataType::Float64, true),
        Field::new("label", DataType::Utf8, false),
    ]);
    let spec: RollingSpec = serde_json::from_value(json!({
        "configuration_version":1,"state_layout_version":5,
        "partition_by":["entity"],"event_time":"ts","sequence_by":["seq"],
        "outputs":[
            {"kind":"rsi","primitive_version":1,"input":"price","output":"rsi","period":2},
            {"kind":"lag","primitive_version":1,"input":"label","output":"lag","periods":1},
            {"kind":"min","primitive_version":1,"input":"label","output":"minimum","frame":{"kind":"rows","size":128},"min_periods":1},
            {"kind":"argmax","primitive_version":1,"input":"price","output":"argmax","frame":{"kind":"rows","size":257},"min_periods":1},
            {"kind":"unique_count","primitive_version":1,"input":"price","output":"unique_price","frame":{"kind":"rows","size":128},"min_periods":1},
            {"kind":"unique_count","primitive_version":1,"input":"label","output":"unique_label","frame":{"kind":"duration","micros":128},"min_periods":1}
        ],
        "allowed_lateness_micros":0,"late_policy":{"kind":"error","scope":"envelope"},
        "value_policy":"stateful_numeric_v1"
    })).unwrap();
    RollingOperator::new("features", Arc::new(schema), spec).unwrap()
}
fn rows(start: u32, count: u32, entities: u32) -> Vec<BufferedRow> {
    (start..start + count)
        .map(|index| {
            let entity = format!("entity-{}", index % entities);
            BufferedRow::new(
                vec![Some(KeyValue::String(entity.clone()))],
                vec![KeyValue::Unsigned(u64::from(index))],
                i64::from(index),
                vec![
                    ScalarValue::TimestampMicrosecond(
                        Some(i64::from(index)),
                        Some(Arc::from("UTC")),
                    ),
                    ScalarValue::Utf8(Some(entity)),
                    ScalarValue::UInt64(Some(u64::from(index))),
                    ScalarValue::Float64(Some(f64::from(index % 17))),
                    ScalarValue::Utf8(Some(format!("{:05}{}", index, "x".repeat(4097)))),
                ],
            )
        })
        .collect()
}
fn state(
    operator: &RollingOperator,
    closing: &[BufferedRow],
    prior: &[BufferedRow],
) -> RollingStreamState {
    let computed = super::super::compute_cells(
        prior,
        &RollingHistories::default(),
        &operator.compiled,
        "features",
        None,
        None,
        &mut || Ok(()),
    )
    .unwrap();
    let mut histories = RollingHistories::default();
    histories.apply(computed.touched);
    RollingStreamState {
        buffer: closing
            .iter()
            .map(|row| (row.identity.clone(), row.clone()))
            .collect(),
        histories,
        ..RollingStreamState::default()
    }
}

#[test]
fn math_quote_covers_real_cells_with_scans_strings_and_old_histories() {
    let operator = operator();
    for (entities, prior_count, count) in [(1, 0, 129), (1, 17, 65), (17, 17, 129), (1, 0, 514)] {
        let mut closing = rows(prior_count, count, entities);
        if count == 514 {
            check_argmax_scan_quote(&operator.compiled, &mut closing);
        }
        let prior = rows(0, prior_count, entities);
        let source = state(&operator, &closing, &prior);
        let mut quote = 0;
        let planning = allocation_counter::measure(|| {
            quote = plan(&source, &operator.compiled, closing.len(), &mut || Ok(())).unwrap();
        });
        if prior_count == 0 {
            assert_eq!(
                quote,
                plan_finite(&closing, &operator.compiled, &mut || Ok(())).unwrap()
            );
        }
        assert_eq!(
            planning.bytes_max, 0,
            "planning must precede allocation admission"
        );
        let mut cells = None;
        let observed = allocation_counter::measure(|| {
            cells = Some(
                super::super::compute_cells(
                    &closing,
                    &source.histories,
                    &operator.compiled,
                    "features",
                    None,
                    None,
                    &mut || Ok(()),
                )
                .unwrap(),
            );
        });
        assert!(
            observed.bytes_max <= quote,
            "entities={entities}, old={prior_count}, rows={count}, {observed:?}, quote={quote}"
        );
        assert_eq!(
            cells.unwrap().columns.len(),
            operator.compiled.outputs.len()
        );
        assert_eq!(source.buffer.len(), closing.len());
    }
}

fn check_argmax_scan_quote(compiled: &CompiledRollingSpec, closing: &mut [BufferedRow]) {
    const WINDOW: usize = 257;
    let output = compiled
        .outputs
        .iter()
        .find(|output| {
            matches!(output.evaluation, CompiledEvaluation::Scan(scan) if scan.kind == ScanKind::Argmax)
        })
        .unwrap();
    for (index, row) in closing.iter_mut().enumerate() {
        row.values[output.input_index] = ScalarValue::Float64((index >= WINDOW).then_some(1.0));
    }
    let (quote, _) = scan_cost(output, closing.len()).unwrap();
    let observed = allocation_counter::measure(|| {
        let mut scan = IncrementalScanState::new(ScanKind::Argmax, WINDOW, 1).unwrap();
        for (index, row) in closing.iter().enumerate() {
            let result = scan.advance(index, &row.values[output.input_index]);
            let expected = index
                .checked_sub(WINDOW)
                .map(|age| u64::try_from(age).unwrap());
            assert_eq!(result, ScalarValue::UInt64(expected));
        }
    });
    assert!(
        observed.bytes_max <= quote,
        "argmax queue peak={}, quote={quote}",
        observed.bytes_max
    );
}

#[test]
fn math_planning_preserves_cancellation_identity() {
    let operator = operator();
    let closing = rows(0, 1, 1);
    let source = state(&operator, &closing, &[]);
    let result = plan(&source, &operator.compiled, 1, &mut || {
        Err(crate::CalcFlowError::Cancelled {
            run_id: "math-planning".into(),
        })
    });
    assert!(
        matches!(result, Err(crate::CalcFlowError::Cancelled { run_id }) if run_id == "math-planning")
    );
}

#[test]
fn empty_cells_quote_still_charges_derived_container() {
    let operator = operator();
    let source = RollingStreamState::default();
    let quote = plan(&source, &operator.compiled, 0, &mut || Ok(())).unwrap();
    assert_eq!(
        quote,
        plan_finite(&[], &operator.compiled, &mut || Ok(())).unwrap()
    );
    let mut cells = None;
    let observed = allocation_counter::measure(|| {
        cells = Some(
            super::super::compute_cells(
                &[],
                &source.histories,
                &operator.compiled,
                "features",
                None,
                None,
                &mut || Ok(()),
            )
            .unwrap(),
        );
    });
    assert_eq!(observed.bytes_max, quote);
    assert_eq!(
        cells.unwrap().columns.len(),
        operator.compiled.outputs.len()
    );
}
