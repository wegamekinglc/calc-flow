use std::collections::BTreeMap;

use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;

use super::super::{ArrayDType, invalid};
use crate::Result;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Document {
    pub inputs: Vec<Input>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<Reference>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Input {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<Option<usize>>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum DType {
    Bool,
    Float32,
    Float64,
    Int32,
}

impl From<DType> for ArrayDType {
    fn from(value: DType) -> Self {
        match value {
            DType::Bool => Self::Boolean,
            DType::Float32 => Self::Float32,
            DType::Float64 => Self::Float64,
            DType::Int32 => Self::Int32,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Reference {
    pub node: usize,
    pub port: usize,
}

#[derive(Deserialize)]
pub(super) struct Node {
    pub op: Kind,
    pub inputs: Vec<Reference>,
    #[serde(flatten)]
    pub parameters: BTreeMap<String, Value>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Kind {
    Literal,
    Add,
    Subtract,
    Multiply,
    Divide,
    Pow,
    Neg,
    Abs,
    Sqrt,
    Log,
    Exp,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    LogicalNot,
    LogicalAnd,
    LogicalOr,
    LogicalXor,
    Where,
    Bop,
    Sma,
    Bbands,
    Mavp,
    Stochrsi,
    Minmaxindex,
    Cdlengulfing,
    Supertrend,
}

pub(super) fn decode<T: DeserializeOwned>(parameters: BTreeMap<String, Value>) -> Result<T> {
    serde_json::from_value(Value::Object(parameters.into_iter().collect()))
        .map_err(|error| invalid("graph.nodes.options", error.to_string()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Literal {
    pub dtype: DType,
    pub value: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Period {
    pub time_period: i32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bands {
    pub time_period: i32,
    pub nb_dev_up: f64,
    pub nb_dev_dn: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Adaptive {
    pub min_period: i32,
    pub max_period: i32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stochastic {
    #[serde(rename = "time_period")]
    pub time: i32,
    #[serde(rename = "fast_k_period")]
    pub fast_k: i32,
    #[serde(rename = "fast_d_period")]
    pub fast_d: i32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trend {
    pub time_period: i32,
    pub multiplier: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NoParameters {}
