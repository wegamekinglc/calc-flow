use std::collections::BTreeMap;

use datafusion::arrow::buffer::{BooleanBuffer, Buffer};
use serde::de::DeserializeOwned;
use serde_json::Value;
use smallvec::{SmallVec, smallvec};

use crate::{
    Result,
    array::{
        self, ArrayDType, ArrayExecutionOptions, ArrayView, NativeArray, elementwise, invalid, ta,
    },
};

use super::{
    Descriptor,
    document::{self, Kind, decode},
};
use crate::array::provider::shape::Shape;

type Unary = fn(ArrayView<'_>, &ArrayExecutionOptions) -> Result<NativeArray>;
pub(super) type OwnedUnary =
    fn(elementwise::OwnedF64, &ArrayExecutionOptions) -> Result<NativeArray>;
type Binary = fn(ArrayView<'_>, ArrayView<'_>, &ArrayExecutionOptions) -> Result<NativeArray>;
pub(super) type OwnedBinary =
    fn(elementwise::OwnedF64, ArrayView<'_>, &ArrayExecutionOptions) -> Result<NativeArray>;
pub(super) type Descriptors = SmallVec<[Descriptor; 3]>;
pub(super) type Results = SmallVec<[NativeArray; 3]>;

pub(super) enum Operation {
    Literal(Scalar),
    Unary {
        normal: Unary,
        owned: Option<OwnedUnary>,
    },
    Binary {
        normal: Binary,
        owned: Option<OwnedBinary>,
    },
    Where,
    Bop,
    Sma(ta::Sma),
    Bbands(ta::Bbands),
    Mavp(ta::Mavp),
    Stochrsi(ta::StochRsi),
    Minmaxindex(ta::MinMaxIndex),
    Cdlengulfing(ta::CdlEngulfing),
    Supertrend(ta::Supertrend),
}

impl Operation {
    pub(super) fn compile(
        kind: Kind,
        parameters: BTreeMap<String, Value>,
        execution: ArrayExecutionOptions,
    ) -> Result<Self> {
        let operation = match kind {
            Kind::Literal => return Scalar::new(decode(parameters)?).map(Self::Literal),
            Kind::Bop => Self::Bop,
            Kind::Cdlengulfing => Self::Cdlengulfing(ta::CdlEngulfing::new(execution)?),
            _ => match Self::pointwise(kind) {
                Some(operation) => operation,
                None => return Self::compile_configured_indicator(kind, parameters, execution),
            },
        };
        let _: document::NoParameters = decode(parameters)?;
        Ok(operation)
    }

    fn compile_configured_indicator(
        kind: Kind,
        parameters: BTreeMap<String, Value>,
        execution: ArrayExecutionOptions,
    ) -> Result<Self> {
        match kind {
            Kind::Sma => compile_indicator(
                parameters,
                |options: document::Period| ta::Sma::new(options.time_period, execution),
                Self::Sma,
            ),
            Kind::Bbands => compile_indicator(
                parameters,
                |options: document::Bands| {
                    ta::Bbands::new(
                        options.time_period,
                        options.nb_dev_up,
                        options.nb_dev_dn,
                        execution,
                    )
                },
                Self::Bbands,
            ),
            Kind::Mavp => compile_indicator(
                parameters,
                |options: document::Adaptive| {
                    ta::Mavp::new(options.min_period, options.max_period, execution)
                },
                Self::Mavp,
            ),
            Kind::Stochrsi => compile_indicator(
                parameters,
                |options: document::Stochastic| {
                    ta::StochRsi::new(options.time, options.fast_k, options.fast_d, execution)
                },
                Self::Stochrsi,
            ),
            Kind::Minmaxindex => compile_indicator(
                parameters,
                |options: document::Period| ta::MinMaxIndex::new(options.time_period, execution),
                Self::Minmaxindex,
            ),
            Kind::Supertrend => compile_indicator(
                parameters,
                |options: document::Trend| {
                    ta::Supertrend::new(options.time_period, options.multiplier, execution)
                },
                Self::Supertrend,
            ),
            _ => unreachable!("configured indicator kind"),
        }
    }

    fn pointwise(kind: Kind) -> Option<Self> {
        const UNARY: [(Kind, Unary, Option<OwnedUnary>); 6] = [
            (Kind::Neg, array::neg, Some(elementwise::neg_owned)),
            (Kind::Abs, array::abs, Some(elementwise::abs_owned)),
            (Kind::Sqrt, array::sqrt, Some(elementwise::sqrt_owned)),
            (Kind::Log, array::log, Some(elementwise::log_owned)),
            (Kind::Exp, array::exp, Some(elementwise::exp_owned)),
            (Kind::LogicalNot, array::logical_not, None),
        ];
        const BINARY: [(Kind, Binary, Option<OwnedBinary>); 14] = [
            (Kind::Add, array::add, Some(elementwise::add_owned)),
            (
                Kind::Subtract,
                array::subtract,
                Some(elementwise::subtract_owned),
            ),
            (
                Kind::Multiply,
                array::multiply,
                Some(elementwise::multiply_owned),
            ),
            (Kind::Divide, array::divide, Some(elementwise::divide_owned)),
            (Kind::Pow, array::pow, None),
            (Kind::Equal, array::equal, None),
            (Kind::NotEqual, array::not_equal, None),
            (Kind::Less, array::less, None),
            (Kind::LessEqual, array::less_equal, None),
            (Kind::Greater, array::greater, None),
            (Kind::GreaterEqual, array::greater_equal, None),
            (Kind::LogicalAnd, array::logical_and, None),
            (Kind::LogicalOr, array::logical_or, None),
            (Kind::LogicalXor, array::logical_xor, None),
        ];
        let key = std::mem::discriminant(&kind);
        let matches_kind = |candidate: Kind| std::mem::discriminant(&candidate) == key;

        UNARY
            .iter()
            .find_map(|&(candidate, normal, owned)| {
                matches_kind(candidate).then_some(Self::Unary { normal, owned })
            })
            .or_else(|| {
                BINARY.iter().find_map(|&(candidate, normal, owned)| {
                    matches_kind(candidate).then_some(Self::Binary { normal, owned })
                })
            })
            .or_else(|| matches_kind(Kind::Where).then_some(Self::Where))
    }

    pub(super) const fn arity(&self) -> usize {
        match self {
            Self::Literal(_) => 0,
            Self::Unary { .. }
            | Self::Sma(_)
            | Self::Bbands(_)
            | Self::Stochrsi(_)
            | Self::Minmaxindex(_) => 1,
            Self::Binary { .. } | Self::Mavp(_) => 2,
            Self::Where | Self::Supertrend(_) => 3,
            Self::Bop | Self::Cdlengulfing(_) => 4,
        }
    }

    pub(super) fn evaluate(
        &self,
        args: &[&NativeArray],
        limits: &ArrayExecutionOptions,
    ) -> Result<Results> {
        let result = match self {
            Self::Literal(value) => value.array(limits),
            Self::Unary { normal, .. } => normal(args[0].view(), limits),
            Self::Binary { normal, .. } => normal(args[0].view(), args[1].view(), limits),
            Self::Where => array::where_(args[0].view(), args[1].view(), args[2].view(), limits),
            Self::Bop => ta::Bop::new(*limits).run(args[0], args[1], args[2], args[3]),
            Self::Sma(f) => f.with_execution(*limits).run(args[0]),
            _ => return self.evaluate_indicator(args, limits),
        };
        result.map(single_result)
    }

    fn evaluate_indicator(
        &self,
        args: &[&NativeArray],
        limits: &ArrayExecutionOptions,
    ) -> Result<Results> {
        match self {
            Self::Mavp(f) => f
                .with_execution(*limits)
                .run(args[0], args[1])
                .map(single_result),
            Self::Cdlengulfing(f) => f
                .with_execution(*limits)
                .run(args[0], args[1], args[2], args[3])
                .map(single_result),
            Self::Bbands(f) => f.with_execution(*limits).run(args[0]).map(|bands| {
                smallvec![
                    bands.real_upper_band,
                    bands.real_middle_band,
                    bands.real_lower_band
                ]
            }),
            Self::Stochrsi(f) => f
                .with_execution(*limits)
                .run(args[0])
                .map(|rsi| smallvec![rsi.fast_k, rsi.fast_d]),
            Self::Minmaxindex(f) => f
                .with_execution(*limits)
                .run(args[0])
                .map(|indices| smallvec![indices.min_idx, indices.max_idx]),
            Self::Supertrend(f) => f
                .with_execution(*limits)
                .run(args[0], args[1], args[2])
                .map(|trend| smallvec![trend.supertrend, trend.trend]),
            _ => unreachable!("indicator evaluation was delegated"),
        }
    }
}

fn compile_indicator<P: DeserializeOwned, T>(
    parameters: BTreeMap<String, Value>,
    prepare: impl FnOnce(P) -> Result<T>,
    wrap: impl FnOnce(T) -> Operation,
) -> Result<Operation> {
    prepare(decode(parameters)?).map(wrap)
}

fn single_result(value: NativeArray) -> Results {
    smallvec![value]
}

pub(super) fn output_descriptors(
    kind: Kind,
    operation: &Operation,
    args: &[Descriptor],
) -> Result<Descriptors> {
    let widest = args
        .iter()
        .map(|arg| arg.shape)
        .max_by_key(|shape| shape.rank())
        .unwrap_or(Shape::Scalar);
    let shape = args
        .iter()
        .try_fold(widest, |shape, arg| shape.broadcast(arg.shape))?;
    let dtypes = output_dtypes(kind, operation, args)?;
    Ok(dtypes
        .into_iter()
        .map(|dtype| Descriptor { dtype, shape })
        .collect())
}

type DTypes = SmallVec<[ArrayDType; 3]>;

fn output_dtypes(kind: Kind, operation: &Operation, args: &[Descriptor]) -> Result<DTypes> {
    if let Operation::Literal(scalar) = operation {
        return Ok(smallvec![scalar.dtype()]);
    }
    if let Some(dtypes) = indicator_dtypes(operation) {
        if args
            .iter()
            .any(|arg| arg.dtype != ArrayDType::Float64 || arg.shape.rank() != 1)
        {
            return Err(invalid(
                "graph.nodes.inputs",
                "TA indicators require rank-one float64 operands",
            ));
        }
        return Ok(dtypes);
    }
    pointwise_dtype(kind, args).map(|dtype| smallvec![dtype])
}

fn indicator_dtypes(operation: &Operation) -> Option<DTypes> {
    use ArrayDType::{Float64, Int32};

    match operation {
        Operation::Bop | Operation::Sma(_) | Operation::Mavp(_) => Some(smallvec![Float64]),
        Operation::Bbands(_) => Some(smallvec![Float64, Float64, Float64]),
        Operation::Stochrsi(_) => Some(smallvec![Float64, Float64]),
        Operation::Minmaxindex(_) => Some(smallvec![Int32, Int32]),
        Operation::Cdlengulfing(_) => Some(smallvec![Int32]),
        Operation::Supertrend(_) => Some(smallvec![Float64, Int32]),
        _ => None,
    }
}

fn pointwise_dtype(kind: Kind, args: &[Descriptor]) -> Result<ArrayDType> {
    use Kind::{
        Abs, Add, Divide, Equal, Exp, Greater, GreaterEqual, Less, LessEqual, Log, LogicalAnd,
        LogicalNot, LogicalOr, LogicalXor, Multiply, Neg, NotEqual, Pow, Sqrt, Subtract, Where,
    };

    match kind {
        Neg | Abs => args[0]
            .dtype
            .is_float()
            .then_some(args[0].dtype)
            .ok_or_else(incompatible_dtypes),
        Sqrt | Log | Exp => args[0]
            .dtype
            .is_float()
            .then_some(ArrayDType::Float64)
            .ok_or_else(incompatible_dtypes),
        LogicalNot | LogicalAnd | LogicalOr | LogicalXor => args
            .iter()
            .all(|arg| arg.dtype == ArrayDType::Boolean)
            .then_some(ArrayDType::Boolean)
            .ok_or_else(incompatible_dtypes),
        Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual => {
            comparison_dtype(kind, args)
        }
        Add | Subtract | Multiply | Divide | Pow => arithmetic_dtype(kind, args),
        Where => selection_dtype(args),
        _ => unreachable!("pointwise kind"),
    }
}

fn comparison_dtype(kind: Kind, args: &[Descriptor]) -> Result<ArrayDType> {
    let boolean_equality = matches!(kind, Kind::Equal | Kind::NotEqual)
        && args.iter().all(|arg| arg.dtype == ArrayDType::Boolean);
    (boolean_equality
        || args.iter().all(|arg| arg.dtype.is_float())
        || args.iter().all(|arg| arg.dtype == ArrayDType::Int32))
    .then_some(ArrayDType::Boolean)
    .ok_or_else(incompatible_dtypes)
}

fn arithmetic_dtype(kind: Kind, args: &[Descriptor]) -> Result<ArrayDType> {
    if !args.iter().all(|arg| arg.dtype.is_float()) {
        return Err(incompatible_dtypes());
    }
    if matches!(kind, Kind::Pow) && args[1].shape.rank() != 0 {
        return Err(invalid(
            "graph.nodes.inputs",
            "pow requires a scalar exponent",
        ));
    }
    Ok(if args.iter().any(|arg| arg.dtype == ArrayDType::Float64) {
        ArrayDType::Float64
    } else {
        ArrayDType::Float32
    })
}

fn selection_dtype(args: &[Descriptor]) -> Result<ArrayDType> {
    if args[0].dtype != ArrayDType::Boolean {
        return Err(incompatible_dtypes());
    }
    let left = args[1].dtype;
    let right = args[2].dtype;
    if left == right {
        Ok(left)
    } else if left.is_float() && right.is_float() {
        Ok(ArrayDType::Float64)
    } else {
        Err(incompatible_dtypes())
    }
}

fn incompatible_dtypes() -> crate::CalcFlowError {
    invalid("graph.nodes.inputs", "incompatible operand dtypes")
}

pub(super) enum Scalar {
    Bool(bool),
    F32(f32),
    F64(f64),
    I32(i32),
}
impl Scalar {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "float32 constants round to the declared precision"
    )]
    fn new(literal: document::Literal) -> Result<Self> {
        let value = literal.value;
        match literal.dtype {
            document::DType::Bool => value.as_bool().map(Self::Bool),
            document::DType::Int32 => value
                .as_i64()
                .and_then(|value| i32::try_from(value).ok())
                .map(Self::I32),
            document::DType::Float32 => finite_number(&value)
                .map(|value| value as f32)
                .filter(|value| value.is_finite())
                .map(Self::F32),
            document::DType::Float64 => finite_number(&value).map(Self::F64),
        }
        .ok_or_else(|| {
            invalid(
                "graph.nodes.value",
                "invalid literal for the declared dtype",
            )
        })
    }
    const fn dtype(&self) -> ArrayDType {
        match self {
            Self::Bool(_) => ArrayDType::Boolean,
            Self::F32(_) => ArrayDType::Float32,
            Self::F64(_) => ArrayDType::Float64,
            Self::I32(_) => ArrayDType::Int32,
        }
    }
    fn array(&self, limits: &ArrayExecutionOptions) -> Result<NativeArray> {
        let bytes = elementwise::required_shape_bytes(self.dtype(), 1, 0, false)?;
        limits.validate_allocation(1, bytes, 0)?;
        match *self {
            Self::Bool(value) => NativeArray::from_boolean(
                BooleanBuffer::new(Buffer::from_vec(vec![u8::from(value)]), 0, 1),
                Vec::new(),
                None,
            ),
            Self::F32(value) => NativeArray::from_f32(vec![value], Vec::new(), None),
            Self::F64(value) => NativeArray::from_f64(vec![value], Vec::new(), None),
            Self::I32(value) => NativeArray::from_i32(vec![value], Vec::new(), None),
        }
    }
}

fn finite_number(value: &Value) -> Option<f64> {
    const MAX_EXACT_INTEGER: u64 = 1 << 53;
    if value
        .as_i64()
        .is_some_and(|integer| integer.unsigned_abs() > MAX_EXACT_INTEGER)
        || value
            .as_u64()
            .is_some_and(|integer| integer > MAX_EXACT_INTEGER)
    {
        return None;
    }
    value.as_f64().filter(|number| number.is_finite())
}
