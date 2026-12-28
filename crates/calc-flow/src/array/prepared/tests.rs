use super::PreparedPlan;
use crate::array::{ArrayExecutionOptions, NativeArray, ta::Bop};
use serde_json::json;

fn prepared(cap: usize, keep_intermediate: bool) -> PreparedPlan {
    let value = |node| json!({"node": node, "port": 0});
    let mut outputs = vec![value(6)];
    if keep_intermediate {
        outputs.push(value(4));
    }
    let inputs: Vec<_> = ["open", "high", "low", "close"]
        .map(|name| json!({"name": name, "dtype": "float64", "shape": [null]}))
        .into();
    let doc = json!({
        "inputs": inputs,
        "nodes": [
            {"op": "bop", "inputs": [value(0), value(1), value(2), value(3)]},
            {"op": "add", "inputs": [value(4), value(3)]},
            {"op": "subtract", "inputs": [value(5), value(0)]},
        ],
        "outputs": outputs,
    });
    PreparedPlan::from_json(
        &doc.to_string(),
        ArrayExecutionOptions::default().with_max_allocation_bytes(cap),
    )
    .unwrap()
}

#[test]
fn last_use_bounds_a_float_chain_and_pins_a_fanout() {
    let inputs = [10.0, 14.0, 8.0, 12.0]
        .map(|value| NativeArray::from_f64(vec![value; 256], vec![256], None).unwrap());
    let bound = inputs.each_ref();
    let limits = ArrayExecutionOptions::default();
    let bop = Bop::new(limits)
        .run(bound[0], bound[1], bound[2], bound[3])
        .unwrap();
    let intermediate = crate::array::add(bop.view(), bound[3].view(), &limits).unwrap();
    let expected = crate::array::subtract(intermediate.view(), bound[0].view(), &limits).unwrap();
    let vector = 256 * size_of::<f64>() + size_of::<usize>();
    let peak = vector;
    assert!(prepared(peak - 1, false).run(&bound).is_err());
    let output = prepared(peak, false).run(&bound).unwrap();
    assert_eq!(output[0].as_arrow().as_ref(), expected.as_arrow().as_ref());
    assert!(prepared(peak, true).run(&bound).is_err());
    let output = prepared(2 * vector, true).run(&bound).unwrap();
    assert_eq!(output[0].as_arrow().as_ref(), expected.as_arrow().as_ref());
    assert_eq!(output[1].as_arrow().as_ref(), bop.as_arrow().as_ref());
}

#[test]
fn measures_allocation_reuse_against_early_drop_eager() {
    let len = 262_144;
    let inputs = [10.0, 14.0, 8.0, 12.0]
        .map(|value| NativeArray::from_f64(vec![value; len], vec![len], None).unwrap());
    let refs = inputs.each_ref();
    let execution = ArrayExecutionOptions::default();
    let bop = Bop::new(execution);
    let graph = prepared(execution.max_allocation_bytes(), false);
    let eager = allocation_counter::measure(|| {
        let balance = bop.run(refs[0], refs[1], refs[2], refs[3]).unwrap();
        let level = crate::array::add(balance.view(), refs[3].view(), &execution).unwrap();
        drop(balance);
        let signal = crate::array::subtract(level.view(), refs[0].view(), &execution).unwrap();
        drop(level);
        std::hint::black_box(signal);
    });
    let graph = allocation_counter::measure(|| {
        std::hint::black_box(graph.run(&refs).unwrap());
    });
    eprintln!(
        "rows={len} eager_count={} graph_count={} eager_heap_bytes={} graph_heap_bytes={} eager_peak_bytes={} graph_peak_bytes={}",
        eager.count_total,
        graph.count_total,
        eager.bytes_total,
        graph.bytes_total,
        eager.bytes_max,
        graph.bytes_max
    );
    assert!(graph.bytes_max + len as u64 * 4 < eager.bytes_max);
    assert!(graph.bytes_total + len as u64 * 8 < eager.bytes_total);
}

#[test]
fn mixed_ports_remain_typed_and_share_their_validity_buffer() {
    let input = NativeArray::from_f64(vec![1., 2., 3., 4., 5., 6.], vec![6], None).unwrap();
    let limits = ArrayExecutionOptions::default();
    let plan = PreparedPlan::from_json(
        r#"{
          "inputs": [{"name":"price","dtype":"float64","shape":[null]}],
          "nodes": [
            {"op":"minmaxindex","inputs":[{"node":0,"port":0}],"time_period":2},
            {"op":"greater","inputs":[{"node":1,"port":1},{"node":1,"port":0}]},
            {"op":"bbands","inputs":[{"node":0,"port":0}],"time_period":2,"nb_dev_up":2.0,"nb_dev_dn":2.0},
            {"op":"subtract","inputs":[{"node":3,"port":0},{"node":3,"port":2}]}
          ],
          "outputs":[{"node":1,"port":0},{"node":1,"port":1},{"node":2,"port":0},{"node":4,"port":0},{"node":0,"port":0}]
        }"#,
        limits,
    )
    .unwrap();
    let arrays = plan.run(&[&input]).unwrap();
    let minmax = crate::array::ta::MinMaxIndex::new(2, limits)
        .unwrap()
        .run(&input)
        .unwrap();
    assert_eq!(
        arrays[0].as_arrow().as_ref(),
        minmax.min_idx.as_arrow().as_ref()
    );
    assert_eq!(
        arrays[1].as_arrow().as_ref(),
        minmax.max_idx.as_arrow().as_ref()
    );
    assert_eq!(arrays[2].dtype(), crate::array::ArrayDType::Boolean);
    assert_eq!(arrays[3].dtype(), crate::array::ArrayDType::Float64);
    assert!(
        arrays[0]
            .as_arrow()
            .nulls()
            .unwrap()
            .inner()
            .inner()
            .ptr_eq(arrays[1].as_arrow().nulls().unwrap().inner().inner())
    );
    assert!(std::sync::Arc::ptr_eq(
        arrays[4].as_arrow(),
        input.as_arrow()
    ));
    assert_eq!(plan.input_names().collect::<Vec<_>>(), ["price"]);
    assert_eq!(plan.output_count(), 5);
}

#[test]
fn reused_values_preserve_nullable_and_ieee_results() {
    use datafusion::arrow::{
        array::{Array, Float64Array},
        buffer::NullBuffer,
    };
    let left = NativeArray::from_f64(
        vec![1.0, -0.0, 8.0, 16.0, 0.0, f64::INFINITY],
        vec![6],
        Some(NullBuffer::from(vec![true, true, false, true, true, true])),
    )
    .unwrap();
    let right = NativeArray::from_f64(
        vec![1.0, -2.0, -4.0, 0.0, 0.0, 1.0],
        vec![6],
        Some(NullBuffer::from(vec![true, true, true, false, true, true])),
    )
    .unwrap();
    let limits = ArrayExecutionOptions::default();
    let plan = PreparedPlan::from_json(
        r#"{
          "inputs":[
            {"name":"lhs","dtype":"float64","shape":[6]},
            {"name":"rhs","dtype":"float64","shape":[6]}
          ],
          "nodes":[
            {"op":"neg","inputs":[{"node":0,"port":0}]},
            {"op":"divide","inputs":[{"node":2,"port":0},{"node":1,"port":0}]}
          ],
          "outputs":[{"node":3,"port":0},{"node":3,"port":0}]
        }"#,
        limits,
    )
    .unwrap();
    let result = plan.run(&[&left, &right]).unwrap();
    let intermediate = crate::array::neg(left.view(), &limits).unwrap();
    let expected = crate::array::divide(intermediate.view(), right.view(), &limits).unwrap();
    let actual = result[0]
        .as_arrow()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let expected = expected
        .as_arrow()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(actual.nulls(), expected.nulls());
    for (actual, expected) in actual.values().iter().zip(expected.values()) {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
    assert!(std::sync::Arc::ptr_eq(
        result[0].as_arrow(),
        result[1].as_arrow()
    ));
}

#[test]
fn validates_shapes_ports_and_runtime_arity() {
    let limits = ArrayExecutionOptions::default();
    let doc = |nodes, outputs| {
        json!({
            "inputs": [{"name":"price","dtype":"float64","shape":[3]}],
            "nodes": nodes,
            "outputs": outputs,
        })
    };
    let input = json!({"node":0,"port":0});
    let output = json!({"node":1,"port":0});
    let good = json!({"op":"sma","inputs":[input],"time_period":2});
    let compile =
        |nodes, outputs| PreparedPlan::from_json(&doc(nodes, outputs).to_string(), limits);
    let plan = compile(json!([good]), json!([output])).unwrap();
    assert!(plan.run(&[]).is_err());
    let shape = NativeArray::from_f64(vec![2.; 4], vec![4], None).unwrap();
    assert!(
        plan.run(&[&shape])
            .unwrap_err()
            .to_string()
            .contains("inputs.price.shape")
    );
    let dtype = NativeArray::from_i32(vec![2; 3], vec![3], None).unwrap();
    assert!(
        plan.run(&[&dtype])
            .unwrap_err()
            .to_string()
            .contains("inputs.price.dtype")
    );
    let shape = NativeArray::from_f64(vec![2.; 3], vec![3], None).unwrap();
    assert!(plan.run(&[&shape]).is_ok());
    for invalid in [
        json!({"op":"sma","inputs":[{"node":1,"port":0}],"time_period":2}),
        json!({"op":"sma","inputs":[{"node":0,"port":0}],"time_period":0}),
        json!({"op":"sma","inputs":[{"node":0,"port":0}],"time_period":2,"typo":true}),
        json!({"op":"add","inputs":[{"node":0,"port":0}]}),
    ] {
        assert!(compile(json!([invalid]), json!([output])).is_err());
    }
    assert!(compile(json!([good]), json!([input])).is_err());
    assert!(compile(json!([good]), json!([{"node":1,"port":3}])).is_err());
}

#[test]
fn where_broadcasts_nullable_predicates_without_allocating_output_validity() {
    use datafusion::arrow::{
        array::Float64Array,
        buffer::{BooleanBuffer, NullBuffer},
    };
    let input = NativeArray::from_boolean(
        BooleanBuffer::from(vec![true, true, false]),
        vec![3],
        Some(NullBuffer::from(vec![true, false, true])),
    )
    .unwrap();
    let vector = NativeArray::from_f64(vec![1.0, 2.0, 3.0], vec![3], None).unwrap();
    let matrix = NativeArray::from_f64(vec![9.0; 6], vec![2, 3], None).unwrap();
    let bytes = 6 * size_of::<f64>() + 2 * size_of::<usize>();
    let execution = ArrayExecutionOptions::default().with_max_allocation_bytes(bytes);
    let plan = PreparedPlan::from_json(
        r#"{
          "inputs":[
            {"name":"select","dtype":"bool","shape":[3]},
            {"name":"price","dtype":"float64","shape":[3]},
            {"name":"base","dtype":"float64","shape":[2,3]}
          ],
          "nodes":[{"op":"where","inputs":[{"node":0,"port":0},{"node":1,"port":0},{"node":2,"port":0}]}],
          "outputs":[{"node":3,"port":0}]
        }"#,
        execution,
    ).unwrap();
    let expected = Float64Array::from(vec![1.0, 9.0, 9.0, 1.0, 9.0, 9.0]);
    let result = plan.run(&[&input, &vector, &matrix]).unwrap();
    assert_eq!(result[0].shape(), [2, 3]);
    assert_eq!(result[0].as_arrow().as_ref(), &expected);
    assert_eq!(result[0].retained_buffer_bytes(), bytes);
}

#[test]
fn promotes_f32_transcendental_outputs_to_f64_within_the_output_budget() {
    use datafusion::arrow::{array::Float64Array, buffer::NullBuffer};
    let input = NativeArray::from_f32(
        vec![2.0, 0.0, 90.0],
        vec![3],
        Some(NullBuffer::from(vec![true, false, true])),
    )
    .unwrap();
    let bytes = 3 * size_of::<f64>() + size_of::<usize>() + 1;
    let plan = PreparedPlan::from_json(
        r#"{
          "inputs":[{"name":"x","dtype":"float32","shape":[3]}],
          "nodes":[
            {"op":"sqrt","inputs":[{"node":0,"port":0}]},
            {"op":"log","inputs":[{"node":0,"port":0}]},
            {"op":"exp","inputs":[{"node":0,"port":0}]}
          ],
          "outputs":[{"node":1,"port":0},{"node":2,"port":0},{"node":3,"port":0}]
        }"#,
        ArrayExecutionOptions::default().with_max_allocation_bytes(3 * bytes),
    )
    .unwrap();
    let outputs = plan.run(&[&input]).unwrap();
    let operations: [fn(f64) -> f64; 3] = [f64::sqrt, f64::ln, f64::exp];
    for (output, operation) in outputs.iter().zip(operations) {
        let expected = Float64Array::from(vec![Some(operation(2.0)), None, Some(operation(90.0))]);
        assert_eq!(output.as_arrow().as_ref(), &expected);
        assert_eq!(output.retained_buffer_bytes(), bytes);
    }
}

#[test]
fn compiles_each_ta_kernel_and_matches_eager_port_order() {
    use crate::array::ta::{Bbands, CdlEngulfing, Mavp, Sma, StochRsi, Supertrend};
    let len = 48;
    let columns = [10.0, 14.0, 8.0, 12.0].map(|base| {
        let values = (0..len)
            .map(|row| base + f64::from(row % 7) * 0.25)
            .collect();
        NativeArray::from_f64(values, vec![usize::try_from(len).unwrap()], None).unwrap()
    });
    let periods = NativeArray::from_f64(vec![3.0; 48], vec![48], None).unwrap();
    let [open, high, low, close] = columns.each_ref();
    let inputs = [open, high, low, close, &periods];
    let plan = PreparedPlan::from_json(
        r#"{
          "inputs":[
            {"name":"open","dtype":"float64","shape":[null]},
            {"name":"high","dtype":"float64","shape":[null]},
            {"name":"low","dtype":"float64","shape":[null]},
            {"name":"close","dtype":"float64","shape":[null]},
            {"name":"periods","dtype":"float64","shape":[null]}
          ],
          "nodes":[
            {"op":"sma","inputs":[{"node":3,"port":0}],"time_period":3},
            {"op":"mavp","inputs":[{"node":3,"port":0},{"node":4,"port":0}],"min_period":2,"max_period":4},
            {"op":"stochrsi","inputs":[{"node":3,"port":0}],"time_period":4,"fast_k_period":3,"fast_d_period":2},
            {"op":"cdlengulfing","inputs":[{"node":0,"port":0},{"node":1,"port":0},{"node":2,"port":0},{"node":3,"port":0}]},
            {"op":"supertrend","inputs":[{"node":1,"port":0},{"node":2,"port":0},{"node":3,"port":0}],"time_period":4,"multiplier":2.0},
            {"op":"bbands","inputs":[{"node":3,"port":0}],"time_period":3,"nb_dev_up":2.0,"nb_dev_dn":2.0}
          ],
          "outputs":[{"node":5,"port":0},{"node":6,"port":0},{"node":7,"port":0},{"node":7,"port":1},{"node":8,"port":0},{"node":9,"port":0},{"node":9,"port":1},{"node":10,"port":1}]
        }"#,
        ArrayExecutionOptions::default(),
    ).unwrap();
    let execution = ArrayExecutionOptions::default();
    let stochastic = StochRsi::new(4, 3, 2, execution)
        .unwrap()
        .run(close)
        .unwrap();
    let trend = Supertrend::new(4, 2.0, execution)
        .unwrap()
        .run(high, low, close)
        .unwrap();
    let expected = [
        Sma::new(3, execution).unwrap().run(close).unwrap(),
        Mavp::new(2, 4, execution)
            .unwrap()
            .run(close, &periods)
            .unwrap(),
        stochastic.fast_k,
        stochastic.fast_d,
        CdlEngulfing::new(execution)
            .unwrap()
            .run(open, high, low, close)
            .unwrap(),
        trend.supertrend,
        trend.trend,
        Bbands::new(3, 2.0, 2.0, execution)
            .unwrap()
            .run(close)
            .unwrap()
            .real_middle_band,
    ];
    for (actual, expected) in plan.run(&inputs).unwrap().iter().zip(&expected) {
        assert_eq!(actual.dtype(), expected.dtype());
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.as_arrow().as_ref(), expected.as_arrow().as_ref());
    }
}

fn assert_pointwise_results(
    inputs: &[(&str, &NativeArray)],
    cases: &[(&str, usize, NativeArray)],
    execution: ArrayExecutionOptions,
) {
    let reference = |node| json!({"node": node, "port": 0});
    let bindings: Vec<_> = inputs.iter().map(|&(_, array)| array).collect();
    let declarations: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(index, (dtype, array))| {
            json!({"name": format!("input{index}"), "dtype": dtype, "shape": array.shape()})
        })
        .collect();
    let nodes: Vec<_> = cases
        .iter()
        .map(|(op, arity, _)| {
            json!({"op": op, "inputs": (0..*arity).map(reference).collect::<Vec<_>>()})
        })
        .collect();
    let outputs: Vec<_> = (inputs.len()..inputs.len() + cases.len())
        .map(reference)
        .collect();
    let doc = json!({"inputs": declarations, "nodes": nodes, "outputs": outputs});
    let plan = PreparedPlan::from_json(&doc.to_string(), execution).unwrap();
    let actual = plan.run(&bindings).unwrap();
    assert_eq!(actual.len(), cases.len());
    for (actual, (op, _, expected)) in actual.iter().zip(cases) {
        assert_eq!(actual.dtype(), expected.dtype(), "{op}");
        assert_eq!(actual.shape(), expected.shape(), "{op}");
        assert_eq!(
            actual.as_arrow().as_ref(),
            expected.as_arrow().as_ref(),
            "{op}"
        );
    }
}

#[test]
fn pointwise_dispatch_matches_eager_kernels_and_dtypes() {
    use crate::array::{self, ArrayView};
    use datafusion::arrow::buffer::BooleanBuffer;

    type Unary = fn(ArrayView<'_>, &ArrayExecutionOptions) -> crate::Result<NativeArray>;
    type Binary =
        fn(ArrayView<'_>, ArrayView<'_>, &ArrayExecutionOptions) -> crate::Result<NativeArray>;

    let execution = ArrayExecutionOptions::default();
    let values = NativeArray::from_f32(vec![0.25, 2.0, 4.0], vec![3], None).unwrap();
    let scalar = NativeArray::from_f64(vec![2.0], vec![], None).unwrap();
    let unary: [(&str, Unary); 5] = [
        ("neg", array::neg),
        ("abs", array::abs),
        ("sqrt", array::sqrt),
        ("log", array::log),
        ("exp", array::exp),
    ];
    let binary: [(&str, Binary); 11] = [
        ("add", array::add),
        ("subtract", array::subtract),
        ("multiply", array::multiply),
        ("divide", array::divide),
        ("pow", array::pow),
        ("equal", array::equal),
        ("not_equal", array::not_equal),
        ("less", array::less),
        ("less_equal", array::less_equal),
        ("greater", array::greater),
        ("greater_equal", array::greater_equal),
    ];
    let numeric_cases: Vec<_> = unary
        .into_iter()
        .map(|(op, eval)| (op, 1, eval(values.view(), &execution).unwrap()))
        .chain(binary.into_iter().map(|(op, eval)| {
            (
                op,
                2,
                eval(values.view(), scalar.view(), &execution).unwrap(),
            )
        }))
        .collect();
    assert_pointwise_results(
        &[("float32", &values), ("float64", &scalar)],
        &numeric_cases,
        execution,
    );

    let left = NativeArray::from_boolean(
        BooleanBuffer::from(vec![false, true, false, true]),
        vec![4],
        None,
    )
    .unwrap();
    let right = NativeArray::from_boolean(
        BooleanBuffer::from(vec![true, false, false, true]),
        vec![4],
        None,
    )
    .unwrap();
    let boolean: [(&str, Binary); 5] = [
        ("logical_and", array::logical_and),
        ("logical_or", array::logical_or),
        ("logical_xor", array::logical_xor),
        ("equal", array::equal),
        ("not_equal", array::not_equal),
    ];
    let mut boolean_cases = vec![(
        "logical_not",
        1,
        array::logical_not(left.view(), &execution).unwrap(),
    )];
    boolean_cases.extend(
        boolean
            .into_iter()
            .map(|(op, eval)| (op, 2, eval(left.view(), right.view(), &execution).unwrap())),
    );
    assert_pointwise_results(
        &[("bool", &left), ("bool", &right)],
        &boolean_cases,
        execution,
    );
}

#[test]
fn fanout_keeps_a_shared_operand_until_its_second_branch() {
    let inputs = [10.0, 14.0, 8.0, 12.0]
        .map(|value| NativeArray::from_f64(vec![value; 32], vec![32], None).unwrap());
    let refs = inputs.each_ref();
    let limit = 2 * (32 * size_of::<f64>() + size_of::<usize>());
    let graph = PreparedPlan::from_json(
        r#"{
          "inputs":[
            {"name":"open","dtype":"float64","shape":[null]},
            {"name":"high","dtype":"float64","shape":[null]},
            {"name":"low","dtype":"float64","shape":[null]},
            {"name":"close","dtype":"float64","shape":[null]}
          ],
          "nodes":[
            {"op":"bop","inputs":[{"node":0,"port":0},{"node":1,"port":0},{"node":2,"port":0},{"node":3,"port":0}]},
            {"op":"add","inputs":[{"node":4,"port":0},{"node":3,"port":0}]},
            {"op":"subtract","inputs":[{"node":4,"port":0},{"node":0,"port":0}]},
            {"op":"subtract","inputs":[{"node":5,"port":0},{"node":6,"port":0}]}
          ],
          "outputs":[{"node":7,"port":0}]
        }"#,
        ArrayExecutionOptions::default().with_max_allocation_bytes(limit),
    ).unwrap();
    let execution = ArrayExecutionOptions::default();
    let balance = Bop::new(execution)
        .run(refs[0], refs[1], refs[2], refs[3])
        .unwrap();
    let first = crate::array::add(balance.view(), refs[3].view(), &execution).unwrap();
    let second = crate::array::subtract(balance.view(), refs[0].view(), &execution).unwrap();
    let expected = crate::array::subtract(first.view(), second.view(), &execution).unwrap();
    assert_eq!(
        graph.run(&refs).unwrap()[0].as_arrow().as_ref(),
        expected.as_arrow().as_ref()
    );
}

#[test]
fn unary_float64_reuses_last_use_buffer_in_place() {
    let len = 256;
    let input = NativeArray::from_f64(
        (0..len)
            .map(|i| f64::from(u32::try_from(i).unwrap()) * 0.25 + 1.0)
            .collect(),
        vec![len],
        None,
    )
    .unwrap();
    let vector_bytes = len * size_of::<f64>() + size_of::<usize>();
    // One vector buffer + one 8-byte Float64 literal (scalar shape is 0 bytes):
    // multiply(x, x) allocates 1 vector, add(tmp, 1.0) reuses it in-place,
    // and sqrt(tmp) reuses it in-place.
    let limit = vector_bytes + size_of::<f64>();
    let mut plan = PreparedPlan::from_json(
        r#"{
          "inputs": [{"name":"x","dtype":"float64","shape":[null]}],
          "nodes": [
            {"op":"literal","inputs":[],"dtype":"float64","value":1.0},
            {"op":"multiply","inputs":[{"node":0,"port":0},{"node":0,"port":0}]},
            {"op":"add","inputs":[{"node":2,"port":0},{"node":1,"port":0}]},
            {"op":"sqrt","inputs":[{"node":3,"port":0}]}
          ],
          "outputs": [{"node":4,"port":0}]
        }"#,
        ArrayExecutionOptions::default().with_max_allocation_bytes(limit),
    )
    .unwrap();
    // This test targets the step executor's in-place reuse. A fused graph
    // instead holds intermediate tiles, tested separately below.
    plan.fused = None;
    let limits = ArrayExecutionOptions::default();
    let one = NativeArray::from_f64(vec![1.0], vec![], None).unwrap();
    let sq = crate::array::multiply(input.view(), input.view(), &limits).unwrap();
    let shifted = crate::array::add(sq.view(), one.view(), &limits).unwrap();
    let expected = crate::array::sqrt(shifted.view(), &limits).unwrap();
    let actual = plan.run(&[&input]).unwrap();
    assert_eq!(actual[0].as_arrow().as_ref(), expected.as_arrow().as_ref());
}

#[test]
fn fused_float64_graph_matches_stepwise_and_obeys_allocation_limits() {
    let values = [
        -3.5,
        -0.0,
        0.0,
        1.25,
        4.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let len = 512;
    let x_vec: Vec<f64> = values.iter().copied().cycle().take(len).collect();
    let y_vec: Vec<f64> = values.iter().copied().cycle().skip(2).take(len).collect();
    let x = NativeArray::from_f64(x_vec, vec![len], None).unwrap();
    let y = NativeArray::from_f64(y_vec, vec![len], None).unwrap();
    let doc = r#"{
      "inputs": [
        {"name":"x","dtype":"float64","shape":[null]},
        {"name":"y","dtype":"float64","shape":[null]}
      ],
      "nodes": [
        {"op":"literal","inputs":[],"dtype":"float64","value":1.0},
        {"op":"literal","inputs":[],"dtype":"float64","value":2.0},
        {"op":"multiply","inputs":[{"node":0,"port":0},{"node":0,"port":0}]},
        {"op":"add","inputs":[{"node":4,"port":0},{"node":2,"port":0}]},
        {"op":"pow","inputs":[{"node":5,"port":0},{"node":3,"port":0}]},
        {"op":"abs","inputs":[{"node":1,"port":0}]},
        {"op":"add","inputs":[{"node":7,"port":0},{"node":2,"port":0}]},
        {"op":"divide","inputs":[{"node":6,"port":0},{"node":8,"port":0}]}
      ],
      "outputs": [{"node":9,"port":0}]
    }"#;
    let vector_bytes = len * size_of::<f64>() + size_of::<usize>();
    // Five intermediate Float64 tiles are simultaneously live on this lane.
    let peak_bytes = vector_bytes + 5 * 256 * size_of::<f64>();
    let too_tight = PreparedPlan::from_json(
        doc,
        ArrayExecutionOptions::default().with_max_allocation_bytes(peak_bytes - 1),
    )
    .unwrap();
    assert!(too_tight.run(&[&x, &y]).is_err());

    let exact_fit = PreparedPlan::from_json(
        doc,
        ArrayExecutionOptions::default().with_max_allocation_bytes(peak_bytes),
    )
    .unwrap();
    assert!(exact_fit.fused.is_some());
    let actual = exact_fit.run(&[&x, &y]).unwrap();

    let limits = ArrayExecutionOptions::default();
    let one = NativeArray::from_f64(vec![1.0], vec![], None).unwrap();
    let two = NativeArray::from_f64(vec![2.0], vec![], None).unwrap();
    let t1 = crate::array::multiply(x.view(), x.view(), &limits).unwrap();
    let t2 = crate::array::add(t1.view(), one.view(), &limits).unwrap();
    let t3 = crate::array::pow(t2.view(), two.view(), &limits).unwrap();
    let t4 = crate::array::abs(y.view(), &limits).unwrap();
    let t5 = crate::array::add(t4.view(), one.view(), &limits).unwrap();
    let expected = crate::array::divide(t3.view(), t5.view(), &limits).unwrap();
    assert_eq!(actual[0].as_arrow().as_ref(), expected.as_arrow().as_ref());
}
