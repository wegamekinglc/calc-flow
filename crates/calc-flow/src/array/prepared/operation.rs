use datafusion::arrow::buffer::{BooleanBuffer, Buffer};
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
type Binary = fn(ArrayView<'_>, ArrayView<'_>, &ArrayExecutionOptions) -> Result<NativeArray>;
pub(super) type OwnedBinary =
    fn(elementwise::OwnedF64, ArrayView<'_>, &ArrayExecutionOptions) -> Result<NativeArray>;
pub(super) type Descriptors = SmallVec<[Descriptor; 3]>;
pub(super) type Results = SmallVec<[NativeArray; 3]>;

pub(super) enum Operation {
    Literal(Scalar),
    Unary(Unary),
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
        parameters: std::collections::BTreeMap<String, Value>,
        execution: ArrayExecutionOptions,
    ) -> Result<Self> {
        let operation = match kind {
            Kind::Literal => return Scalar::new(decode(parameters)?).map(Self::Literal),
            Kind::Bop => Self::Bop,
            Kind::Sma => {
                let options: document::Period = decode(parameters)?;
                return Ok(Self::Sma(ta::Sma::new(options.time_period, execution)?));
            }
            Kind::Bbands => {
                let options: document::Bands = decode(parameters)?;
                return Ok(Self::Bbands(ta::Bbands::new(
                    options.time_period,
                    options.nb_dev_up,
                    options.nb_dev_dn,
                    execution,
                )?));
            }
            Kind::Mavp => {
                let options: document::Adaptive = decode(parameters)?;
                return Ok(Self::Mavp(ta::Mavp::new(
                    options.min_period,
                    options.max_period,
                    execution,
                )?));
            }
            Kind::Stochrsi => {
                let options: document::Stochastic = decode(parameters)?;
                return Ok(Self::Stochrsi(ta::StochRsi::new(
                    options.time,
                    options.fast_k,
                    options.fast_d,
                    execution,
                )?));
            }
            Kind::Minmaxindex => {
                let options: document::Period = decode(parameters)?;
                return Ok(Self::Minmaxindex(ta::MinMaxIndex::new(
                    options.time_period,
                    execution,
                )?));
            }
            Kind::Cdlengulfing => Self::Cdlengulfing(ta::CdlEngulfing::new(execution)?),
            Kind::Supertrend => {
                let options: document::Trend = decode(parameters)?;
                return Ok(Self::Supertrend(ta::Supertrend::new(
                    options.time_period,
                    options.multiplier,
                    execution,
                )?));
            }
            pointwise => Self::pointwise(pointwise),
        };
        let _: document::NoParameters = decode(parameters)?;
        Ok(operation)
    }

    const fn pointwise(kind: Kind) -> Self {
        match kind {
            Kind::Neg => Self::Unary(array::neg),
            Kind::Abs => Self::Unary(array::abs),
            Kind::Sqrt => Self::Unary(array::sqrt),
            Kind::Log => Self::Unary(array::log),
            Kind::Exp => Self::Unary(array::exp),
            Kind::LogicalNot => Self::Unary(array::logical_not),
            Kind::Add => Self::arithmetic(array::add, elementwise::add_owned),
            Kind::Subtract => Self::arithmetic(array::subtract, elementwise::subtract_owned),
            Kind::Multiply => Self::arithmetic(array::multiply, elementwise::multiply_owned),
            Kind::Divide => Self::arithmetic(array::divide, elementwise::divide_owned),
            Kind::Pow => Self::binary(array::pow),
            Kind::Equal => Self::binary(array::equal),
            Kind::NotEqual => Self::binary(array::not_equal),
            Kind::Less => Self::binary(array::less),
            Kind::LessEqual => Self::binary(array::less_equal),
            Kind::Greater => Self::binary(array::greater),
            Kind::GreaterEqual => Self::binary(array::greater_equal),
            Kind::LogicalAnd => Self::binary(array::logical_and),
            Kind::LogicalOr => Self::binary(array::logical_or),
            Kind::LogicalXor => Self::binary(array::logical_xor),
            Kind::Where => Self::Where,
            _ => unreachable!(),
        }
    }

    const fn arithmetic(normal: Binary, owned: OwnedBinary) -> Self {
        Self::Binary {
            normal,
            owned: Some(owned),
        }
    }

    const fn binary(normal: Binary) -> Self {
        Self::Binary {
            normal,
            owned: None,
        }
    }

    pub(super) const fn arity(&self) -> usize {
        match self {
            Self::Literal(_) => 0,
            Self::Unary(_)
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
        let value = match self {
            Self::Literal(value) => value.array(limits)?,
            Self::Unary(f) => f(args[0].view(), limits)?,
            Self::Binary { normal, .. } => normal(args[0].view(), args[1].view(), limits)?,
            Self::Where => array::where_(args[0].view(), args[1].view(), args[2].view(), limits)?,
            Self::Bop => ta::Bop::new(*limits).run(args[0], args[1], args[2], args[3])?,
            Self::Sma(f) => f.with_execution(*limits).run(args[0])?,
            Self::Mavp(f) => f.with_execution(*limits).run(args[0], args[1])?,
            Self::Cdlengulfing(f) => f
                .with_execution(*limits)
                .run(args[0], args[1], args[2], args[3])?,
            Self::Bbands(f) => {
                let bands = f.with_execution(*limits).run(args[0])?;
                return Ok(smallvec![
                    bands.real_upper_band,
                    bands.real_middle_band,
                    bands.real_lower_band
                ]);
            }
            Self::Stochrsi(f) => {
                let rsi = f.with_execution(*limits).run(args[0])?;
                return Ok(smallvec![rsi.fast_k, rsi.fast_d]);
            }
            Self::Minmaxindex(f) => {
                let indices = f.with_execution(*limits).run(args[0])?;
                return Ok(smallvec![indices.min_idx, indices.max_idx]);
            }
            Self::Supertrend(f) => {
                let trend = f.with_execution(*limits).run(args[0], args[1], args[2])?;
                return Ok(smallvec![trend.supertrend, trend.trend]);
            }
        };
        Ok(smallvec![value])
    }
}

pub(super) fn output_descriptors(
    kind: Kind,
    operation: &Operation,
    args: &[Descriptor],
) -> Result<Descriptors> {
    use ArrayDType::{Boolean, Float32, Float64, Int32};
    use Kind::{
        Abs, Add, Bbands, Bop, Cdlengulfing, Divide, Equal, Exp, Greater, GreaterEqual, Less,
        LessEqual, Literal, Log, LogicalAnd, LogicalNot, LogicalOr, LogicalXor, Mavp, Minmaxindex,
        Multiply, Neg, NotEqual, Pow, Sma, Sqrt, Stochrsi, Subtract, Supertrend, Where,
    };

    let widest = args
        .iter()
        .map(|arg| arg.shape)
        .max_by_key(|shape| shape.rank())
        .unwrap_or(Shape::Scalar);
    let shape = args
        .iter()
        .try_fold(widest, |shape, arg| shape.broadcast(arg.shape))?;
    let output = |dtype| Descriptor { dtype, shape };
    let dtypes = match kind {
        Literal => {
            let Operation::Literal(scalar) = operation else {
                unreachable!("compiled literal")
            };
            smallvec![scalar.dtype()]
        }
        Bop | Sma | Bbands | Mavp | Stochrsi | Minmaxindex | Cdlengulfing | Supertrend => {
            if args
                .iter()
                .any(|arg| arg.dtype != Float64 || arg.shape.rank() != 1)
            {
                return Err(invalid(
                    "graph.nodes.inputs",
                    "TA indicators require rank-one float64 operands",
                ));
            }
            match kind {
                Bbands => smallvec![Float64, Float64, Float64],
                Stochrsi => smallvec![Float64, Float64],
                Minmaxindex => smallvec![Int32, Int32],
                Cdlengulfing => smallvec![Int32],
                Supertrend => smallvec![Float64, Int32],
                _ => smallvec![Float64],
            }
        }
        Neg | Abs | Sqrt | Log | Exp if args[0].dtype.is_float() => smallvec![args[0].dtype],
        LogicalNot | LogicalAnd | LogicalOr | LogicalXor
            if args.iter().all(|arg| arg.dtype == Boolean) =>
        {
            smallvec![Boolean]
        }
        Equal | NotEqual if args.iter().all(|arg| arg.dtype == Boolean) => smallvec![Boolean],
        Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual
            if args.iter().all(|arg| arg.dtype.is_float())
                || args.iter().all(|arg| arg.dtype == Int32) =>
        {
            smallvec![Boolean]
        }
        Add | Subtract | Multiply | Divide | Pow if args.iter().all(|arg| arg.dtype.is_float()) => {
            if matches!(kind, Pow) && args[1].shape.rank() != 0 {
                return Err(invalid(
                    "graph.nodes.inputs",
                    "pow requires a scalar exponent",
                ));
            }
            smallvec![if args.iter().any(|arg| arg.dtype == Float64) {
                Float64
            } else {
                Float32
            }]
        }
        Where if args[0].dtype == Boolean && args[1].dtype == args[2].dtype => {
            smallvec![args[1].dtype]
        }
        Where if args[0].dtype == Boolean && args[1..].iter().all(|arg| arg.dtype.is_float()) => {
            smallvec![Float64]
        }
        _ => return Err(invalid("graph.nodes.inputs", "incompatible operand dtypes")),
    };
    let dtypes: SmallVec<[ArrayDType; 3]> = dtypes;
    Ok(dtypes.into_iter().map(output).collect())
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
