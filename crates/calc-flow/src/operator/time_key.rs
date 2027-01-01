//! Canonical components of rolling and cross-section row identities.

use crate::{CalcFlowError, Result};
use datafusion::common::ScalarValue;
use std::cmp::Ordering;

/// One entity, partition, or sequence key component in the Arrow total
/// order (null before non-null); floats compare with the IEEE total order
/// (SCE-00 D4).
#[derive(Clone, Debug)]
pub(super) enum KeyValue {
    Boolean(bool),
    Signed(i64),
    Unsigned(u64),
    Float32(f32),
    Float64(f64),
    String(String),
    Date32(i32),
    Date64(i64),
    Timestamp(i64),
}

impl KeyValue {
    pub(super) fn from_nullable_scalar(
        scalar: &ScalarValue,
        node_id: &str,
        operator: &str,
    ) -> Result<Option<Self>> {
        if scalar.is_null() {
            return Ok(None);
        }
        Self::from_required_scalar(scalar, node_id, operator).map(Some)
    }

    pub(super) fn from_required_scalar(
        scalar: &ScalarValue,
        node_id: &str,
        operator: &str,
    ) -> Result<Self> {
        let value = match scalar {
            ScalarValue::Boolean(value) => value.map(Self::Boolean),
            ScalarValue::Int8(value) => value.map(|value| Self::Signed(i64::from(value))),
            ScalarValue::Int16(value) => value.map(|value| Self::Signed(i64::from(value))),
            ScalarValue::Int32(value) => value.map(|value| Self::Signed(i64::from(value))),
            ScalarValue::Int64(value) => value.map(Self::Signed),
            ScalarValue::UInt8(value) => value.map(|value| Self::Unsigned(u64::from(value))),
            ScalarValue::UInt16(value) => value.map(|value| Self::Unsigned(u64::from(value))),
            ScalarValue::UInt32(value) => value.map(|value| Self::Unsigned(u64::from(value))),
            ScalarValue::UInt64(value) => value.map(Self::Unsigned),
            ScalarValue::Float32(value) => value.map(Self::Float32),
            ScalarValue::Float64(value) => value.map(Self::Float64),
            ScalarValue::Utf8(value) | ScalarValue::LargeUtf8(value) => {
                value.clone().map(Self::String)
            }
            ScalarValue::Date32(value) => value.map(Self::Date32),
            ScalarValue::Date64(value) => value.map(Self::Date64),
            ScalarValue::TimestampMicrosecond(value, _) => value.map(Self::Timestamp),
            other => {
                return Err(CalcFlowError::Operator {
                    node_id: node_id.into(),
                    message: format!(
                        "{operator} key column has unsupported value type {}",
                        other.data_type()
                    ),
                });
            }
        };
        value.ok_or_else(|| CalcFlowError::Operator {
            node_id: node_id.into(),
            message: format!("{operator} sequence key value is null"),
        })
    }
}

impl PartialEq for KeyValue {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for KeyValue {}

impl PartialOrd for KeyValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KeyValue {
    fn cmp(&self, other: &Self) -> Ordering {
        fn rank(value: &KeyValue) -> u8 {
            match value {
                KeyValue::Boolean(_) => 0,
                KeyValue::Signed(_) => 1,
                KeyValue::Unsigned(_) => 2,
                KeyValue::Float32(_) => 3,
                KeyValue::Float64(_) => 4,
                KeyValue::String(_) => 5,
                KeyValue::Date32(_) => 6,
                KeyValue::Date64(_) => 7,
                KeyValue::Timestamp(_) => 8,
            }
        }
        match (self, other) {
            (Self::Boolean(left), Self::Boolean(right)) => left.cmp(right),
            (Self::Unsigned(left), Self::Unsigned(right)) => left.cmp(right),
            (Self::Float32(left), Self::Float32(right)) => left.total_cmp(right),
            (Self::Float64(left), Self::Float64(right)) => left.total_cmp(right),
            (Self::String(left), Self::String(right)) => left.cmp(right),
            (Self::Date32(left), Self::Date32(right)) => i64::from(*left).cmp(&i64::from(*right)),
            (Self::Signed(left), Self::Signed(right))
            | (Self::Date64(left), Self::Date64(right))
            | (Self::Timestamp(left), Self::Timestamp(right)) => left.cmp(right),
            _ => rank(self).cmp(&rank(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nullable_key_preserves_signed_zero_and_nan_payload_order() {
        let floats = [
            -f64::NAN,
            f64::NEG_INFINITY,
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(f64::NAN.to_bits() + 1),
        ];
        for operator in ["rolling", "cross-section"] {
            let null = ScalarValue::Float64(None);
            let mut previous = KeyValue::from_nullable_scalar(&null, "n", operator).unwrap();
            assert!(previous.is_none());
            for f in floats {
                let key =
                    KeyValue::from_nullable_scalar(&ScalarValue::Float64(Some(f)), "n", operator)
                        .unwrap();
                assert!(previous < key);
                previous = key;
            }
            assert!(KeyValue::Float32(-0.0) < KeyValue::Float32(0.0));
            assert!(KeyValue::Float32(f32::INFINITY) < KeyValue::Float32(f32::NAN));
            let error = KeyValue::from_required_scalar(&ScalarValue::UInt64(None), "n", operator)
                .unwrap_err();
            assert!(matches!(error, CalcFlowError::Operator { node_id, message }
                if node_id == "n" && message == format!("{operator} sequence key value is null")));
        }
    }
}
