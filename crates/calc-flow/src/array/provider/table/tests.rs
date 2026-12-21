use super::super::ir::DType;
use super::{NativeTableArrayFactory, pack};
use crate::{
    Batch, BatchKind, BatchMetadata, BatchOperatorFactory, CalcFlowError, ExternalOperatorSpec,
    PipelineBuilder, Port, StreamOperator, StreamOperatorFactory, StreamRequirements,
    UdfRegistrySnapshot, array::ArrayExecutionOptions,
};
use datafusion::arrow::{
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use serde_json::json;
use std::sync::Arc;

#[test]
fn test_stream_fingerprint_changes_only_for_revised_numeric_operations() {
    let factory = NativeTableArrayFactory::default();
    let base = json!({"id":"x","op":"input","name":"table"});
    let condition = json!({"id":"predicate","op":"literal","dtype":"bool","value":false});
    let cases = [
        (
            vec![json!({"id":"y","op":"unary","function":"neg","input":"x"})],
            DataType::Float32,
            false,
        ),
        (
            vec![
                condition,
                json!({"id":"y","op":"where","condition":"predicate","if_true":"x","if_false":"x"}),
            ],
            DataType::Float32,
            true,
        ),
        (
            vec![json!({"id":"y","op":"binary","function":"equal","left":"x","right":"x"})],
            DataType::Boolean,
            true,
        ),
        (
            vec![json!({"id":"y","op":"reduce","function":"min","input":"x","axis":1})],
            DataType::Float32,
            true,
        ),
        (
            vec![json!({"id":"y","op":"unary","function":"sqrt","input":"x"})],
            DataType::Float64,
            true,
        ),
    ];
    for (nodes, dtype, changed) in cases {
        let mut source_nodes = vec![base.clone()];
        source_nodes.extend(nodes);
        let options = json!({
            "ir_version":2,
            "inputs":[{"name":"table","kind":"table","columns":["x"]}],
            "nodes":source_nodes,
            "outputs":[{"name":"out","kind":"table","node":"y","attach_to":"table","names":["y"]}],
        });
        let spec = ExternalOperatorSpec::new(
            "native",
            "table_array",
            "1",
            serde_json::from_value(options).unwrap(),
        )
        .unwrap();
        let source = Field::new("x", DataType::Float32, true);
        let inputs =
            vec![Port::new("table", BatchKind::Table, true, Some(vec![source.clone()])).unwrap()];
        let outputs = vec![
            Port::new(
                "out",
                BatchKind::Table,
                true,
                Some(vec![source, Field::new("y", dtype, true)]),
            )
            .unwrap(),
        ];
        let legacy: Box<dyn StreamOperator> = Box::new(
            factory
                .operator(&spec, inputs.clone(), outputs.clone())
                .unwrap(),
        );
        let batch =
            BatchOperatorFactory::create(&factory, &spec, inputs.clone(), outputs.clone()).unwrap();
        let stream = StreamOperatorFactory::create(&factory, &spec, inputs, outputs).unwrap();
        let mut configuration = stream.configuration();
        let revision = configuration.remove("numeric_semantics");
        assert_eq!(configuration, legacy.configuration());
        assert_eq!(batch.configuration(), legacy.configuration());
        assert_eq!(revision, changed.then(|| json!(1)));
        let fingerprint = |operator| {
            PipelineBuilder::new("array-bridge")
                .unwrap()
                .add_node("bridge", operator)
                .unwrap()
                .compile_stream(
                    &UdfRegistrySnapshot::default(),
                    &StreamRequirements::default(),
                )
                .unwrap()
                .fingerprint()
                .to_owned()
        };
        assert_eq!(fingerprint(stream) != fingerprint(legacy), changed);
    }
}

#[test]
fn test_table_nullability_scan_observes_cancellation_across_empty_chunks() {
    let record = RecordBatch::new_empty(Arc::new(Schema::new(vec![Field::new(
        "x",
        DataType::Float64,
        true,
    )])));
    let input = Batch::table(vec![record; 4097], BatchMetadata::default()).unwrap();
    let mut checks = 0;
    let mut check = || {
        checks += 1;
        if checks == 2 {
            Err(CalcFlowError::Cancelled {
                run_id: "scan".into(),
            })
        } else {
            Ok(())
        }
    };
    let result = pack::prepare(
        &input,
        &[0],
        DType::Float64,
        &ArrayExecutionOptions::default(),
        &mut check,
    );
    assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
    assert_eq!(checks, 2);
}

#[test]
fn test_table_packing_observes_cancellation_across_empty_chunks() {
    let record = RecordBatch::new_empty(Arc::new(Schema::new(vec![Field::new(
        "x",
        DataType::Float64,
        true,
    )])));
    let input = Batch::table(vec![record; 8193], BatchMetadata::default()).unwrap();
    let prepared = pack::prepare(
        &input,
        &[0],
        DType::Float64,
        &ArrayExecutionOptions::default(),
        &mut || Ok(()),
    )
    .unwrap();
    let mut checks = 0;
    let mut check = || {
        checks += 1;
        if checks == 4 {
            Err(CalcFlowError::Cancelled {
                run_id: "copy".into(),
            })
        } else {
            Ok(())
        }
    };
    let result = pack::pack(&input, &[0], prepared, &mut check);
    assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
    assert_eq!(checks, 4);
}

#[test]
fn test_fused_table_matmul_skips_packed_intermediate_and_matches_exact_order() {
    use crate::array::NativeArray;
    use datafusion::arrow::array::Float64Array;
    use std::collections::BTreeMap;

    let delta = 2.0_f64.powi(-27);
    let schema = Arc::new(Schema::new(vec![
        Field::new("f0", DataType::Float64, false),
        Field::new("f1", DataType::Float64, false),
        Field::new("f2", DataType::Float64, false),
    ]));
    let batch1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(vec![1e16, 1.0, 2.0])),
            Arc::new(Float64Array::from(vec![1.0, 1.0 + delta, 3.0])),
            Arc::new(Float64Array::from(vec![-1e16, 0.0, 4.0])),
        ],
    )
    .unwrap();
    let batch2 = batch1.slice(1, 2);
    let table_batch = Batch::table(vec![batch1, batch2], BatchMetadata::default()).unwrap();
    let weights = NativeArray::from_f64(
        vec![1.0, -1.0, 1.0, 1.0 - delta, 1.0, 0.5],
        vec![3, 2],
        None,
    )
    .unwrap();
    let weights_batch = Batch::external(Arc::new(weights), BatchMetadata::default()).unwrap();
    let options: crate::JsonMap = serde_json::from_value(json!({
        "ir_version": 2,
        "inputs": [
            {"name": "features", "kind": "table", "columns": ["f0", "f1", "f2"]},
            {"name": "weights", "kind": "array", "binding": "static", "dtype": "float64", "shape": [3, 2]}
        ],
        "nodes": [
            {"id": "x", "op": "input", "name": "features"},
            {"id": "w", "op": "input", "name": "weights"},
            {"id": "y", "op": "matmul", "left": "x", "right": "w"}
        ],
        "outputs": [
            {"name": "out", "kind": "table", "node": "y", "attach_to": "features", "names": ["p0", "p1"]}
        ]
    }))
    .unwrap();
    let mut out_fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
    out_fields.push(Field::new("p0", DataType::Float64, true));
    out_fields.push(Field::new("p1", DataType::Float64, true));
    let plan = super::plan::build(
        &options,
        &[
            Port::new(
                "features",
                BatchKind::Table,
                true,
                Some(schema.fields().iter().map(|f| f.as_ref().clone()).collect()),
            )
            .unwrap(),
            Port::new("weights", BatchKind::Array, true, None).unwrap(),
        ],
        &[Port::new("out", BatchKind::Table, true, Some(out_fields)).unwrap()],
    )
    .unwrap();
    let before = super::run::FUSED_MATMUL_HITS.load(std::sync::atomic::Ordering::SeqCst);
    let result = super::run::execute(
        &plan,
        &BTreeMap::from([
            ("features".into(), table_batch),
            ("weights".into(), weights_batch),
        ]),
        0,
        &mut || Ok(()),
    )
    .unwrap();
    let after = super::run::FUSED_MATMUL_HITS.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        after > before,
        "expected fused columnar matmul path to execute (before={before}, after={after})"
    );
    let out_table = result["out"].table_payload().unwrap();
    assert_eq!(out_table.batches().len(), 2);
    let p0_b0 = out_table.batches()[0]
        .column(3)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let p1_b0 = out_table.batches()[0]
        .column(4)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(p0_b0.value(0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(p1_b0.value(1).to_bits(), 0.0_f64.to_bits());
}
