use serde::{Deserialize, Deserializer};

use super::super::{ArrayDType, ArrayExecutionOptions, invalid};
use crate::Result;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(in crate::array) enum DType {
    Bool,
    Float32,
    Float64,
}

impl DType {
    pub(super) const fn native(self) -> ArrayDType {
        match self {
            Self::Bool => ArrayDType::Boolean,
            Self::Float32 => ArrayDType::Float32,
            Self::Float64 => ArrayDType::Float64,
        }
    }
    pub(super) const fn spelling(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }
    pub(super) const fn width(self) -> usize {
        match self {
            Self::Bool => 0,
            Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(in crate::array) struct Input {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<Option<usize>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::array) struct Assertion {
    pub dtype: DType,
    pub shape: Vec<Option<usize>>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::array) struct Output {
    pub name: String,
    pub node: String,
    pub assertion: Option<Assertion>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::array) enum Unary {
    Neg,
    Abs,
    Sqrt,
    Log,
    Exp,
    LogicalNot,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::array) enum Binary {
    Add,
    Subtract,
    Multiply,
    Divide,
    Pow,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    LogicalAnd,
    LogicalOr,
    LogicalXor,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::array) enum Reduce {
    Sum,
    Mean,
    Min,
    Max,
    Var,
    Std,
}

impl Reduce {
    pub(super) const fn uses_ddof(self) -> bool {
        matches!(self, Self::Var | Self::Std)
    }

    pub(super) fn native(self, ddof: Option<u8>) -> crate::array::Reduction {
        let ddof = ddof.unwrap_or(1);
        match self {
            Self::Sum => crate::array::Reduction::Sum,
            Self::Mean => crate::array::Reduction::Mean,
            Self::Min => crate::array::Reduction::Min,
            Self::Max => crate::array::Reduction::Max,
            Self::Var => crate::array::Reduction::Variance { ddof },
            Self::Std => crate::array::Reduction::Stddev { ddof },
        }
    }
}

fn parse_ddof<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<u8>, D::Error> {
    u8::deserialize(deserializer).map(Some)
}

pub(super) const fn one() -> u64 {
    1
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(in crate::array) enum Node {
    Input {
        id: String,
        name: String,
    },
    Literal {
        id: String,
        dtype: DType,
        value: serde_json::Value,
    },
    Unary {
        id: String,
        function: Unary,
        input: String,
    },
    Binary {
        id: String,
        function: Binary,
        left: String,
        right: String,
    },
    Where {
        id: String,
        condition: String,
        if_true: String,
        if_false: String,
    },
    Reduce {
        id: String,
        function: Reduce,
        input: String,
        #[serde(default)]
        skip_nulls: bool,
        #[serde(default)]
        axis: Option<usize>,
        #[serde(default)]
        keepdims: bool,
        #[serde(default, deserialize_with = "parse_ddof")]
        ddof: Option<u8>,
    },
    RollingMean {
        id: String,
        input: String,
        window: u64,
        #[serde(default = "one")]
        min_periods: u64,
    },
    RollingStd {
        id: String,
        input: String,
        window: u64,
        #[serde(default = "one")]
        min_periods: u64,
        #[serde(default, deserialize_with = "parse_ddof")]
        ddof: Option<u8>,
    },
    Ewma {
        id: String,
        input: String,
        span: u64,
        #[serde(default = "one")]
        min_periods: u64,
    },
    Matmul {
        id: String,
        left: String,
        right: String,
    },
    Reshape {
        id: String,
        input: String,
        shape: Vec<usize>,
    },
    Transpose {
        id: String,
        input: String,
    },
}

impl Node {
    pub(super) fn id(&self) -> &str {
        match self {
            Self::Input { id, .. }
            | Self::Literal { id, .. }
            | Self::Unary { id, .. }
            | Self::Binary { id, .. }
            | Self::Where { id, .. }
            | Self::Reduce { id, .. }
            | Self::RollingMean { id, .. }
            | Self::RollingStd { id, .. }
            | Self::Ewma { id, .. }
            | Self::Matmul { id, .. }
            | Self::Reshape { id, .. }
            | Self::Transpose { id, .. } => id,
        }
    }
    pub(super) fn references(&self) -> Vec<&str> {
        match self {
            Self::Input { .. } | Self::Literal { .. } => vec![],
            Self::Unary { input, .. }
            | Self::Reduce { input, .. }
            | Self::RollingMean { input, .. }
            | Self::RollingStd { input, .. }
            | Self::Ewma { input, .. }
            | Self::Reshape { input, .. }
            | Self::Transpose { input, .. } => vec![input],
            Self::Binary { left, right, .. } | Self::Matmul { left, right, .. } => {
                vec![left, right]
            }
            Self::Where {
                condition,
                if_true,
                if_false,
                ..
            } => vec![condition, if_true, if_false],
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(in crate::array) struct Execution {
    pub max_elements: usize,
    pub max_allocation_bytes: usize,
}
impl Default for Execution {
    fn default() -> Self {
        let defaults = ArrayExecutionOptions::default();
        Self {
            max_elements: defaults.max_elements(),
            max_allocation_bytes: defaults.max_allocation_bytes(),
        }
    }
}
impl Execution {
    pub(super) fn options(&self) -> ArrayExecutionOptions {
        ArrayExecutionOptions::default()
            .with_max_elements(self.max_elements)
            .with_max_allocation_bytes(self.max_allocation_bytes)
    }
}

#[derive(Clone, Debug)]
pub(in crate::array) struct Program {
    pub ir_version: u8,
    pub inputs: Vec<Input>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<Output>,
    pub execution: Execution,
}

pub(super) fn validate_shape(shape: &[Option<usize>], maximum: usize, field: &str) -> Result<()> {
    if shape.len() > maximum {
        Err(invalid(field, "shape rank exceeds the declaration version"))
    } else {
        if let Some(product) = shape.iter().copied().collect::<Option<Vec<_>>>() {
            product.iter().try_fold(1_usize, |total, value| {
                total
                    .checked_mul(*value)
                    .ok_or_else(|| invalid(field, "shape product overflowed usize"))
            })?;
        }
        Ok(())
    }
}
