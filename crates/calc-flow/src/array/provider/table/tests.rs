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
