use std::sync::Arc;

use datafusion::{
    arrow::{
        datatypes::{Field, FieldRef, Schema, SchemaRef},
        record_batch::RecordBatch,
    },
    common::ScalarValue,
    execution::memory_pool::MemoryReservation,
};
use serde_json::{Value, json};

use super::super::{
    SqlOperator, encode_sql_state, incremental,
    incremental::compact_state::{
        NativeAggregateInput, NativeStateDescriptor, OrderedLastDescriptor,
    },
    incremental::native_expression::UnaryKind,
    ipc, retention, sql_state_error,
};
use super::control::CompactIdentity;
use crate::{Batch, BatchMetadata, DataFusionRuntime, Result};

pub(super) struct PaidIdentity {
    pub value: CompactIdentity,
    pub _reservation: MemoryReservation,
}

pub(super) fn build(
    operator: &SqlOperator,
    logical: &SchemaRef,
    physical: &SchemaRef,
    ordinals: Vec<usize>,
    descriptor: &NativeStateDescriptor,
) -> Result<PaidIdentity> {
    let runtime = operator.retention_runtime()?;
    validate_ports(operator, logical, descriptor)?;
    let reservation = reserve(runtime, logical, physical, descriptor, &operator.name)?;
    let value = identity_value(operator, runtime, logical, physical, ordinals, descriptor)?;
    Ok(PaidIdentity {
        value,
        _reservation: reservation,
    })
}

fn validate_ports(
    operator: &SqlOperator,
    logical: &SchemaRef,
    descriptor: &NativeStateDescriptor,
) -> Result<()> {
    if operator.input_ports[0]
        .schema()
        .is_some_and(|schema| schema != logical)
        || operator.output_ports[0]
            .schema()
            .is_some_and(|schema| schema != &descriptor.output_schema)
    {
        return Err(sql_state_error(
            "SQL compact identity differs from declared ports",
        ));
    }
    Ok(())
}

fn identity_value(
    operator: &SqlOperator,
    runtime: &DataFusionRuntime,
    logical: &SchemaRef,
    physical: &SchemaRef,
    ordinals: Vec<usize>,
    descriptor: &NativeStateDescriptor,
) -> Result<CompactIdentity> {
    let logical_schema_sha256 = retention::schema_digest(logical)?;
    let physical_schema_sha256 = retention::schema_digest(physical)?;
    let state_schema_sha256 = retention::schema_digest(&descriptor.wire_schema)?;
    let output_schema_sha256 = retention::schema_digest(&descriptor.output_schema)?;
    let native_descriptor = native_json(descriptor, &state_schema_sha256, &output_schema_sha256)?;
    Ok(CompactIdentity {
        query_sha256: operator.query_digest(),
        aggregate_output: operator.aggregate_output,
        input_alias: operator.aliases[0].clone(),
        runtime_config: runtime.compact_runtime_config(),
        logical_schema_sha256,
        physical_schema_sha256,
        retained_ordinals: ordinals,
        state_schema_sha256,
        output_schema_sha256,
        native_descriptor,
    })
}

fn reserve(
    runtime: &DataFusionRuntime,
    logical: &SchemaRef,
    physical: &SchemaRef,
    descriptor: &NativeStateDescriptor,
    name: &str,
) -> Result<MemoryReservation> {
    let bound = [
        logical,
        physical,
        &descriptor.wire_schema,
        &descriptor.output_schema,
    ]
    .into_iter()
    .try_fold(131_072, |bytes, schema| {
        incremental::checked_bytes(bytes, [(ipc::schema_bytes(schema)?, 64)], name)
    })?;
    let bound =
        incremental::checked_bytes(bound, [(descriptor.expression_identity_bytes, 1)], name)?;
    let reservation = runtime.incremental_reservation(name);
    incremental::ensure_reservation(&reservation, bound, name)?;
    Ok(reservation)
}

fn fields_json(fields: &[FieldRef]) -> Result<Value> {
    fields
        .iter()
        .map(|field| {
            Ok(
                json!({"name":field.name(), "schema_sha256":retention::schema_digest(
            &Arc::new(Schema::new(vec![field.clone()]))
        )?}),
            )
        })
        .collect::<Result<Vec<_>>>()
        .map(Value::Array)
}

fn input_json(input: &NativeAggregateInput) -> Result<Value> {
    match input {
        NativeAggregateInput::Column { index, field } => Ok(json!({
            "kind":"column", "index":index, "field":fields_json(std::slice::from_ref(field))?
        })),
        NativeAggregateInput::Literal(value) => literal_json(value),
        NativeAggregateInput::Cast { input, field, safe } => cast_json(input, field, *safe),
        NativeAggregateInput::TryCast { input, dtype } => try_cast_json(input, dtype),
        NativeAggregateInput::Binary {
            left,
            op,
            right,
            fail_on_overflow,
        } => binary_json(left, *op, right, *fail_on_overflow),
        NativeAggregateInput::Unary { input, op } => unary_json(input, *op),
        NativeAggregateInput::Case {
            operand,
            branches,
            fallback,
        } => case_json(operand.as_deref(), branches, fallback.as_deref()),
    }
}

fn cast_json(input: &NativeAggregateInput, field: &Arc<Field>, safe: bool) -> Result<Value> {
    Ok(json!({
        "kind":"cast", "input":input_json(input)?,
        "field":fields_json(std::slice::from_ref(field))?, "safe":safe,
        "format_policy":"datafusion_default"
    }))
}

fn try_cast_json(
    input: &NativeAggregateInput,
    dtype: &datafusion::arrow::datatypes::DataType,
) -> Result<Value> {
    Ok(json!({
        "kind":"try_cast", "input":input_json(input)?,
        "field":fields_json(&[Arc::new(Field::new("try_cast", dtype.clone(), true))])?,
        "format_policy":"datafusion_default"
    }))
}

fn unary_json(input: &NativeAggregateInput, op: UnaryKind) -> Result<Value> {
    Ok(json!({"kind":"unary", "input":input_json(input)?, "operator":op}))
}

fn literal_json(value: &ScalarValue) -> Result<Value> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "literal",
        value.data_type(),
        value.is_null(),
    )]));
    let array = value
        .to_array()
        .map_err(|error| sql_state_error(&error.to_string()))?;
    let record = RecordBatch::try_new(schema.clone(), vec![array])
        .map_err(|error| sql_state_error(&error.to_string()))?;
    let batch = Batch::table(vec![record], BatchMetadata::default())?;
    let segment = super::super::StateSegment::new(encode_sql_state(&batch)?);
    Ok(
        json!({"kind":"literal", "schema_sha256":retention::schema_digest(&schema)?,
        "ipc_sha256":segment.sha256()}),
    )
}

fn binary_json(
    left: &NativeAggregateInput,
    op: datafusion::logical_expr::Operator,
    right: &NativeAggregateInput,
    fail_on_overflow: bool,
) -> Result<Value> {
    Ok(
        json!({"kind":"binary", "left":input_json(left)?, "operator":op.to_string(),
        "right":input_json(right)?, "fail_on_overflow":fail_on_overflow}),
    )
}

fn case_json(
    operand: Option<&NativeAggregateInput>,
    branches: &[(NativeAggregateInput, NativeAggregateInput)],
    fallback: Option<&NativeAggregateInput>,
) -> Result<Value> {
    let branches = branches
        .iter()
        .map(|(when, then)| Ok(json!({"when":input_json(when)?,"then":input_json(then)?})))
        .collect::<Result<Vec<_>>>()?;
    Ok(
        json!({"kind":"case","operand":operand.map(input_json).transpose()?,
        "branches":branches,"fallback":fallback.map(input_json).transpose()?}),
    )
}

fn input_array(inputs: &[NativeAggregateInput]) -> Result<Value> {
    inputs
        .iter()
        .map(input_json)
        .collect::<Result<Vec<_>>>()
        .map(Value::Array)
}

fn aggregate_json(
    descriptor: &NativeStateDescriptor,
    slot: usize,
    function: &str,
) -> Result<Value> {
    let mut value = json!({"function":function});
    value["inputs"] = input_array(&descriptor.aggregate_inputs[slot])?;
    value["filter"] = descriptor.aggregate_filters[slot]
        .as_ref()
        .map(input_json)
        .transpose()?
        .unwrap_or_default();
    value["all_rows"] = Value::Bool(descriptor.count_all_rows[slot]);
    value["state_fields"] = fields_json(&descriptor.state_fields[slot])?;
    value["result_field"] = fields_json(std::slice::from_ref(&descriptor.result_fields[slot]))?;
    Ok(value)
}

fn native_json(
    descriptor: &NativeStateDescriptor,
    wire_digest: &str,
    output_digest: &str,
) -> Result<Value> {
    let aggregates = descriptor
        .aggregate_names
        .iter()
        .enumerate()
        .map(|(slot, function)| aggregate_json(descriptor, slot, function))
        .collect::<Result<Vec<_>>>()?;
    // Preserve checkpoint key order and move the assembled subtrees directly into place.
    let mut value = json!({"policy":descriptor.policy});
    value["keys"] = fields_json(&descriptor.key_fields)?;
    value["key_inputs"] = input_array(&descriptor.key_inputs)?;
    value["input_checks"] = input_array(&descriptor.input_checks)?;
    value["aggregates"] = Value::Array(aggregates);
    append_output(&mut value, descriptor, wire_digest, output_digest)?;
    Ok(value)
}

fn append_output(
    value: &mut Value,
    descriptor: &NativeStateDescriptor,
    wire_digest: &str,
    output_digest: &str,
) -> Result<()> {
    value["projection"] = input_array(&descriptor.projection)?;
    value["post_filter"] = descriptor
        .post_filter
        .as_ref()
        .map(input_json)
        .transpose()?
        .unwrap_or_default();
    value["post_order"] = descriptor
        .post_order
        .as_ref()
        .map(|order| order_json(&order.keys, order.skip, order.fetch))
        .transpose()?
        .unwrap_or_default();
    value["wire_schema_sha256"] = Value::from(wire_digest);
    value["output_schema_sha256"] = Value::from(output_digest);
    if let Some(key_layout) = &descriptor.key_layout {
        value["key_layout"] = json!(key_layout);
    }
    if let Some(ordered) = &descriptor.ordered_last {
        value["ordered_last"] = ordered_last_json(ordered)?;
    }
    Ok(())
}

fn ordered_last_json(ordered: &OrderedLastDescriptor) -> Result<Value> {
    Ok(json!({
        "version":1, "model":"df56_single_fifo_groups_v1",
        "datafusion":datafusion::DATAFUSION_VERSION, "arrow_ordering":datafusion::arrow::ARROW_VERSION,
        "tie":"first_maximal_tuple", "group_slots":"first_seen",
        "ignore_nulls":ordered.ignore_nulls,
        "order":order_json(&ordered.keys, 0, None)?,
    }))
}

fn order_json(
    keys: &[(NativeAggregateInput, bool, bool)],
    skip: usize,
    fetch: Option<usize>,
) -> Result<Value> {
    let keys = keys.iter().map(|(input, descending, nulls_first)| {
        Ok(json!({"input":input_json(input)?,"descending":descending,"nulls_first":nulls_first}))
    }).collect::<Result<Vec<_>>>()?;
    Ok(json!({"keys":keys,"skip":skip,"fetch":fetch}))
}
