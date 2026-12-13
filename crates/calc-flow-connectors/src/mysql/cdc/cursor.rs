use calc_flow::{Cursor, JsonMap, Result};
use serde_json::Value;

use super::fail;

const VERSION: u64 = 1;
const FIELD_COUNT: usize = 9;
pub(super) const FIRST_BINLOG_OFFSET: u64 = 4;
const MAX_BINLOG_OFFSET: u64 = u32::MAX as u64;
const MAX_BINLOG_FILE_BYTES: usize = 255;

#[derive(Clone, Copy)]
pub(super) struct BindingIdentity<'a> {
    pub database: &'a str,
    pub table: &'a str,
    pub primary_key: &'a str,
    pub value_column: &'a str,
}

impl<'a> BindingIdentity<'a> {
    fn fields(&self) -> [(&'static str, &'a str); 4] {
        [
            ("database", self.database),
            ("table", self.table),
            ("primary_key", self.primary_key),
            ("value_column", self.value_column),
        ]
    }

    fn validate(&self) -> Result<()> {
        if self
            .fields()
            .iter()
            .all(|(_, value)| valid_identifier(value))
        {
            Ok(())
        } else {
            Err(fail("cursor", "invalid MySQL CDC binding identity"))
        }
    }

    fn matches(&self, payload: &JsonMap) -> bool {
        self.fields()
            .iter()
            .all(|(key, value)| payload.get(*key).and_then(Value::as_str) == Some(value))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Position {
    pub server_uuid: String,
    pub file: String,
    pub offset: u64,
    pub sequence: u64,
}

impl Position {
    pub fn encode(&self, identity: BindingIdentity<'_>) -> Result<Cursor> {
        identity.validate()?;
        validate_position(&self.server_uuid, &self.file, self.offset, self.sequence)?;
        let mut payload = JsonMap::from([
            ("version".into(), Value::from(VERSION)),
            ("server_uuid".into(), Value::from(self.server_uuid.as_str())),
            ("file".into(), Value::from(self.file.as_str())),
            ("offset".into(), Value::from(self.offset)),
            ("sequence".into(), Value::from(self.sequence)),
        ]);
        payload.extend(
            identity
                .fields()
                .map(|(key, value)| (key.into(), Value::from(value))),
        );
        Cursor::unbound(self.sequence.to_be_bytes().to_vec(), payload)
            .map_err(|_| fail("cursor", "could not encode a MySQL CDC cursor"))
    }

    pub fn decode(cursor: &Cursor, identity: BindingIdentity<'_>) -> Result<Self> {
        let payload = cursor.payload();
        validate_payload(payload, &identity)?;
        let server_uuid = string(payload, "server_uuid")?;
        let file = string(payload, "file")?;
        let offset = number(payload, "offset")?;
        let sequence = number(payload, "sequence")?;
        validate_position(server_uuid, file, offset, sequence)?;
        if cursor.order() != sequence.to_be_bytes() {
            return Err(fail(
                "cursor",
                "MySQL CDC cursor order does not match its sequence",
            ));
        }
        Ok(Self {
            server_uuid: server_uuid.to_owned(),
            file: file.to_owned(),
            offset,
            sequence,
        })
    }
}

fn validate_payload(payload: &JsonMap, identity: &BindingIdentity<'_>) -> Result<()> {
    identity.validate()?;
    if payload.len() != FIELD_COUNT
        || payload.get("version").and_then(Value::as_u64) != Some(VERSION)
    {
        return Err(fail("cursor", "unsupported MySQL CDC cursor format"));
    }
    if !identity.matches(payload) {
        return Err(fail(
            "cursor",
            "MySQL CDC cursor belongs to a different binding",
        ));
    }
    Ok(())
}

fn string<'a>(payload: &'a JsonMap, key: &str) -> Result<&'a str> {
    payload
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| fail("cursor", "invalid MySQL CDC cursor text field"))
}

fn number(payload: &JsonMap, key: &str) -> Result<u64> {
    payload
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| fail("cursor", "invalid MySQL CDC cursor numeric field"))
}

fn validate_position(server_uuid: &str, file: &str, offset: u64, sequence: u64) -> Result<()> {
    if !valid_uuid(server_uuid) {
        return Err(fail("cursor", "invalid MySQL CDC server UUID"));
    }
    if !valid_file(file) || !(FIRST_BINLOG_OFFSET..=MAX_BINLOG_OFFSET).contains(&offset) {
        return Err(fail("cursor", "invalid MySQL CDC binary log position"));
    }
    if sequence == 0 {
        return Err(fail("cursor", "MySQL CDC cursor sequence must be positive"));
    }
    Ok(())
}

fn valid_identifier(value: &str) -> bool {
    let Some((first, rest)) = value.as_bytes().split_first() else {
        return false;
    };
    value.len() <= 64
        && (first.is_ascii_alphabetic() || *first == b'_')
        && rest
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
}

fn valid_uuid(value: &str) -> bool {
    value.len() == 36
        && value.bytes().enumerate().all(|(index, byte)| match index {
            8 | 13 | 18 | 23 => byte == b'-',
            _ => byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte),
        })
}

fn valid_file(file: &str) -> bool {
    let Some((stem, suffix)) = file.rsplit_once('.') else {
        return false;
    };
    file.len() <= MAX_BINLOG_FILE_BYTES
        && suffix.len() == 6
        && suffix.bytes().all(|byte| byte.is_ascii_digit())
        && !stem.is_empty()
        && stem
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
}

#[cfg(test)]
mod tests {
    use calc_flow::Cursor;
    use serde_json::json;

    use super::{BindingIdentity, Position};

    const BINDING: BindingIdentity<'static> = BindingIdentity {
        database: "calcflow",
        table: "changes",
        primary_key: "row_id",
        value_column: "payload",
    };

    fn position() -> Position {
        Position {
            server_uuid: "352020ff-2a47-11ef-aae1-0242ac120002".into(),
            file: "mysql-bin.000001".into(),
            offset: 4,
            sequence: 1,
        }
    }

    #[test]
    fn test_cdc_cursor_round_trips_physical_position_and_orders_by_sequence() {
        let first = position();
        let last = Position {
            file: "mysql-bin.000002".into(),
            offset: u64::from(u32::MAX),
            sequence: 256,
            ..position()
        };
        let first_cursor = first.encode(BINDING).unwrap();
        let last_cursor = last.encode(BINDING).unwrap();
        assert_eq!(first_cursor.source_id(), None);
        assert_eq!(first_cursor.payload().len(), 9);
        assert_eq!(first_cursor.payload().get("version"), Some(&json!(1)));
        assert_eq!(first_cursor.order(), 1_u64.to_be_bytes());
        assert_eq!(last_cursor.order(), 256_u64.to_be_bytes());
        assert!(first_cursor.order() < last_cursor.order());
        assert_eq!(Position::decode(&first_cursor, BINDING).unwrap(), first);
        assert_eq!(Position::decode(&last_cursor, BINDING).unwrap(), last);
    }

    #[test]
    fn test_cdc_cursor_rejects_different_binding_identity() {
        let cursor = position().encode(BINDING).unwrap();
        let other_bindings = [
            BindingIdentity {
                database: "other",
                ..BINDING
            },
            BindingIdentity {
                table: "other",
                ..BINDING
            },
            BindingIdentity {
                primary_key: "other",
                ..BINDING
            },
            BindingIdentity {
                value_column: "other",
                ..BINDING
            },
        ];
        for other in other_bindings {
            assert!(Position::decode(&cursor, other).is_err());
        }
    }

    #[test]
    fn test_cdc_cursor_rejects_malformed_or_unknown_fields_without_leaking_them() {
        let cursor = position().encode(BINDING).unwrap();
        let corrupt_fields = [
            ("version", json!(2)),
            ("database", json!(null)),
            ("offset", json!(4.0)),
            ("offset", json!(u64::from(u32::MAX) + 1)),
            ("sequence", json!(0)),
            ("sequence", json!(256)),
            ("file", json!("../never-print-this.000001")),
            ("server_uuid", json!("352020FF-2a47-11ef-aae1-0242ac120002")),
            ("unknown", json!("never-print-this")),
        ];
        for (field, value) in corrupt_fields {
            let mut payload = cursor.payload().clone();
            payload.insert(field.into(), value);
            let cursor = Cursor::unbound(cursor.order().to_vec(), payload).unwrap();
            let error = Position::decode(&cursor, BINDING).unwrap_err();
            assert!(!error.to_string().contains("never-print-this"));
        }
        let mut payload = cursor.payload().clone();
        payload.remove("file");
        payload.insert("unknown".into(), json!("mysql-bin.000001"));
        let unknown_field = Cursor::unbound(cursor.order().to_vec(), payload).unwrap();
        assert!(Position::decode(&unknown_field, BINDING).is_err());

        let wrong_order = Cursor::unbound(vec![1], cursor.payload().clone()).unwrap();
        assert!(Position::decode(&wrong_order, BINDING).is_err());
    }

    #[test]
    fn test_cdc_cursor_rejects_invalid_positions_before_encoding() {
        for file in [
            "../bin.000001",
            ".000001",
            "bin.00001",
            "bin.00000x",
            "bin-é.000001",
        ] {
            let bad = Position {
                file: file.into(),
                ..position()
            };
            assert!(bad.encode(BINDING).is_err());
        }
        for offset in [0, 3, u64::from(u32::MAX) + 1] {
            let bad = Position {
                offset,
                ..position()
            };
            assert!(bad.encode(BINDING).is_err());
        }
        let zero_sequence = Position {
            sequence: 0,
            ..position()
        };
        assert!(zero_sequence.encode(BINDING).is_err());
        let bad_binding = BindingIdentity {
            table: "never-print-this;drop-table",
            ..BINDING
        };
        let error = position().encode(bad_binding).unwrap_err();
        assert!(!error.to_string().contains("never-print-this"));
    }
}
