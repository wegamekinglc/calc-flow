use super::{RecordColumns, ScalarColumn, TypedValues};

/// A bounded prefix of group keys in first-seen order. Verify every
/// prediction against the full key so missing, late or reordered rows
/// cannot silently select a different group.
#[derive(Default)]
pub(super) struct GroupOrder<K> {
    first: Vec<K>,
    last: Option<(K, usize)>,
}

impl<K: Copy + Eq> GroupOrder<K> {
    #[inline]
    pub(super) fn predict(&mut self, key: K, groups: usize) -> Option<usize> {
        let (previous, group) = self.last?;
        if previous == key {
            return Some(group);
        }
        let next = if group + 1 == groups { 0 } else { group + 1 };
        if self.first.get(next) != Some(&key) {
            return None;
        }
        self.last = Some((key, next));
        Some(next)
    }

    pub(super) fn remember(&mut self, key: K, group: usize) {
        if group == self.first.len() && group < crate::operator::keyed::MORSEL_ROWS {
            self.first.push(key);
        }
        self.last = Some((key, group));
    }
}

#[derive(Clone, Copy, Default, Eq, Hash, PartialEq)]
pub(super) struct IntegerKey {
    values: [u64; 2],
    valid: u8,
}

impl IntegerKey {
    #[inline]
    pub(super) const fn fast_hash(self) -> u64 {
        self.values[0].wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ self.values[1].wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (self.valid as u64)
    }

    #[expect(
        clippy::inline_always,
        reason = "an outlined key read copies the nullable composite key on every input row"
    )]
    #[inline(always)]
    pub(super) fn read(columns: &RecordColumns<'_>, row: usize) -> Option<Self> {
        if !matches!(columns.groups.len(), 1 | 2) {
            return None;
        }
        let mut key = Self {
            values: [0; 2],
            valid: 0,
        };
        for (ordinal, (column, _)) in columns.groups.iter().enumerate() {
            match integer_value(column, row) {
                IntegerValue::Unsupported => return None,
                IntegerValue::Null => {}
                IntegerValue::Value(value) => {
                    key.values[ordinal] = value;
                    key.valid |= 1 << ordinal;
                }
            }
        }
        Some(key)
    }
}

enum IntegerValue {
    Unsupported,
    Null,
    Value(u64),
}

#[expect(
    clippy::inline_always,
    reason = "keep the per-column read in the key loop across codegen units"
)]
#[inline(always)]
fn integer_value(column: &ScalarColumn<'_>, row: usize) -> IntegerValue {
    let value = match column.values {
        TypedValues::Int8(array) => u64::from_ne_bytes(i64::from(array.value(row)).to_ne_bytes()),
        TypedValues::Int16(array) => u64::from_ne_bytes(i64::from(array.value(row)).to_ne_bytes()),
        TypedValues::Int32(array) => u64::from_ne_bytes(i64::from(array.value(row)).to_ne_bytes()),
        TypedValues::Int64(array) => u64::from_ne_bytes(array.value(row).to_ne_bytes()),
        TypedValues::UInt8(array) => u64::from(array.value(row)),
        TypedValues::UInt16(array) => u64::from(array.value(row)),
        TypedValues::UInt32(array) => u64::from(array.value(row)),
        TypedValues::UInt64(array) => array.value(row),
        _ => return IntegerValue::Unsupported,
    };
    if column.is_null(row) {
        IntegerValue::Null
    } else {
        IntegerValue::Value(value)
    }
}
