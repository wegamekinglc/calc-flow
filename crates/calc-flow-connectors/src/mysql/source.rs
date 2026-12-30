use super::{
    config::{ConnectionConfig, SourceConfig, identifier},
    connect, database, fail, require_innodb, start_snapshot, types,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use calc_flow::{
    ArrowFieldSpec, Batch, BatchMetadata, Cursor, JsonMap, NativeWatermarkCapability,
    ReplayPositioning, Result, SourceCapabilities, SourceDeliveryCapability, SourceEvent,
    SourceSchema, StreamSource,
};
use mysql_async::{
    Column, Conn, Row, Value,
    consts::{ColumnFlags, ColumnType},
    prelude::Queryable,
};
use serde_json::json;
use std::{collections::BTreeMap, fmt::Write as _, sync::Arc};

pub(super) struct MySqlSource {
    config: SourceConfig,
    url: Option<String>,
    conn: Option<Conn>,
    capabilities: SourceCapabilities,
    schema: SchemaRef,
    ordering: Vec<String>,
    values: Vec<Value>,
    sequence: u64,
    offset: u64,
    keyset: bool,
    exhausted: bool,
    idle: bool,
}

impl MySqlSource {
    pub fn new(config: SourceConfig, url: String) -> Result<Self> {
        let schema = crate::arrow_schema::schema_from_spec(&config.columns)?;
        let capabilities = SourceCapabilities {
            replay_positioning: if config.incremental {
                ReplayPositioning::ExactPauseReportAndSeek
            } else {
                ReplayPositioning::Unsupported
            },
            delivery: if config.incremental {
                SourceDeliveryCapability::Lossless
            } else {
                SourceDeliveryCapability::Lossy
            },
            max_batch_rows: usize::try_from(config.rows).unwrap_or(usize::MAX),
            max_batch_bytes: usize::try_from(config.bytes).unwrap_or(usize::MAX),
            schema: if config.columns.is_empty() {
                SourceSchema::DynamicOrUnknown
            } else {
                SourceSchema::Exact(Arc::clone(&schema))
            },
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        };
        Ok(Self {
            config,
            url: Some(url),
            conn: None,
            capabilities,
            schema,
            ordering: Vec::new(),
            values: Vec::new(),
            sequence: 0,
            offset: 0,
            keyset: false,
            exhausted: false,
            idle: false,
        })
    }

    async fn load_schema(&self, conn: &mut Conn) -> Result<SchemaRef> {
        load_schema(conn, &self.config.connection, &self.config.columns).await
    }

    async fn load_ordering(&mut self, conn: &mut Conn) -> Result<()> {
        let indexes: Vec<(String, Option<String>, Option<u64>)> = database("schema", self.config.connection.timeout, conn.exec(
            "SELECT INDEX_NAME, COLUMN_NAME, SUB_PART FROM information_schema.STATISTICS WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? AND NON_UNIQUE = 0 ORDER BY INDEX_NAME, SEQ_IN_INDEX", (&self.config.connection.table,)
        )).await?;
        let mut unique = unique_indexes(indexes);
        self.ordering = if self.config.incremental {
            self.validate_incremental_ordering(&unique)?;
            self.config.cursors.clone()
        } else {
            snapshot_ordering(&mut unique)?
        };
        self.keyset = self.config.incremental
            || self
                .ordering
                .iter()
                .all(|name| self.schema.field_with_name(name).is_ok());
        self.ordering
            .iter()
            .try_for_each(|name| identifier(name).map(drop))
    }

    fn validate_incremental_ordering(&self, unique: &UniqueIndexes) -> Result<()> {
        for name in &self.config.cursors {
            let field = self
                .schema
                .field_with_name(name)
                .map_err(|_| fail("open", "cursor column is missing"))?;
            if field.is_nullable() || !field.data_type().is_integer() {
                return Err(fail("open", "cursor columns must be non-null integers"));
            }
        }
        if !unique
            .values()
            .any(|names| complete_unique_index(names, &self.config.cursors))
        {
            return Err(fail(
                "open",
                "cursor must contain a complete unique index without prefix or expression columns",
            ));
        }
        Ok(())
    }

    fn restore(&mut self, cursor: &Cursor) -> Result<()> {
        if !self.config.incremental {
            return Err(fail("recover", "snapshot transactions cannot be resumed"));
        }
        let sequence = cursor
            .payload()
            .get("sequence")
            .and_then(serde_json::Value::as_u64)
            .filter(|n| *n > 0)
            .ok_or_else(|| fail("recover", "invalid cursor sequence"))?;
        self.validate_cursor_identity(cursor, sequence)?;
        self.values = self.restore_values(cursor)?;
        self.sequence = sequence;
        Ok(())
    }

    fn validate_cursor_identity(&self, cursor: &Cursor, sequence: u64) -> Result<()> {
        let payload = cursor.payload();
        if cursor.order() != sequence.to_be_bytes()
            || payload.get("table") != Some(&json!(self.config.connection.table))
            || payload.get("columns") != Some(&json!(self.ordering))
            || payload.get("schema") != Some(&json!(self.schema_hash()))
        {
            return Err(fail(
                "recover",
                "cursor identity, schema, or order mismatch",
            ));
        }
        Ok(())
    }

    fn restore_values(&self, cursor: &Cursor) -> Result<Vec<Value>> {
        let values = cursor
            .payload()
            .get("values")
            .and_then(serde_json::Value::as_array)
            .filter(|values| values.len() == self.ordering.len())
            .ok_or_else(|| fail("recover", "invalid cursor width"))?;
        values
            .iter()
            .zip(&self.ordering)
            .map(|(value, name)| {
                let kind = self
                    .schema
                    .field_with_name(name)
                    .map_err(|_| fail("recover", "cursor field missing"))?
                    .data_type();
                restore_integer(value, kind)
            })
            .collect()
    }

    fn schema_hash(&self) -> String {
        crate::evidence::sha256_hex(format!("{:?}", self.schema).as_bytes())
    }

    fn cursor(&self) -> Result<Cursor> {
        let values = self
            .values
            .iter()
            .map(|value| match value {
                Value::Int(n) => Ok(json!(n)),
                Value::UInt(n) => Ok(json!(n)),
                _ if self.config.incremental => {
                    Err(fail("read", "incremental cursor value is not an integer"))
                }
                _ => Ok(serde_json::Value::Null),
            })
            .collect::<Result<Vec<_>>>()?;
        Cursor::unbound(
            self.sequence.to_be_bytes().to_vec(),
            JsonMap::from([
                ("sequence".into(), json!(self.sequence)),
                ("table".into(), json!(self.config.connection.table)),
                ("columns".into(), json!(self.ordering)),
                ("schema".into(), json!(self.schema_hash())),
                ("values".into(), json!(values)),
            ]),
        )
    }

    fn query(&self) -> Result<(String, Vec<Value>)> {
        let names = self
            .schema
            .fields()
            .iter()
            .map(|field| identifier(field.name()))
            .collect::<Result<Vec<_>>>()?
            .join(", ");
        let ordering = self
            .ordering
            .iter()
            .map(|name| identifier(name))
            .collect::<Result<Vec<_>>>()?
            .join(", ");
        let mut sql = format!(
            "SELECT {names} FROM {}",
            identifier(&self.config.connection.table)?
        );
        let mut params = self.values.clone();
        if !params.is_empty() {
            write!(
                sql,
                " WHERE ({ordering}) > ({})",
                vec!["?"; params.len()].join(", ")
            )
            .expect("write to string");
        }
        write!(sql, " ORDER BY {ordering} LIMIT ?").expect("write to string");
        params.push(Value::UInt(self.config.rows));
        if !self.config.incremental && !self.keyset {
            sql.push_str(" OFFSET ?");
            params.push(Value::UInt(self.offset));
        }
        Ok((sql, params))
    }

    async fn fetch(&self, conn: &mut Conn) -> Result<Vec<Row>> {
        let (sql, params) = self.query()?;
        let mut result = database(
            "read",
            self.config.connection.timeout,
            conn.exec_iter(sql, params),
        )
        .await?;
        validate_result_columns(result.columns_ref(), &self.schema)?;
        let mut rows = Vec::new();
        let mut bytes = 0_u64;
        while let Some(row) =
            database("read", self.config.connection.timeout, result.next()).await?
        {
            bytes = self.check_row_bounds(&row, bytes, rows.len())?;
            rows.push(row);
        }
        database("read", self.config.connection.timeout, result.drop_result()).await?;
        Ok(rows)
    }

    fn check_row_bounds(&self, row: &Row, bytes: u64, rows: usize) -> Result<u64> {
        let bytes = bytes
            .checked_add(row_bytes(row))
            .ok_or_else(|| fail("read", "batch byte count overflow"))?;
        if bytes > self.config.bytes || rows as u64 >= self.config.rows {
            return Err(fail("read", "batch exceeds configured bounds"));
        }
        Ok(bytes)
    }

    async fn open_connection(&mut self) -> Result<Conn> {
        let url = self
            .url
            .take()
            .ok_or_else(|| fail("open", "source has already been opened"))?;
        let mut conn = connect(&url, &self.config.connection, self.config.bytes).await?;
        require_innodb(
            &mut conn,
            &self.config.connection.table,
            self.config.connection.timeout,
        )
        .await?;
        Ok(conn)
    }

    async fn initialize(&mut self, conn: &mut Conn) -> Result<()> {
        if !self.config.incremental {
            start_snapshot(conn, self.config.connection.timeout).await?;
        }
        self.schema = self.load_schema(conn).await?;
        self.load_ordering(conn).await
    }

    async fn next_page(&mut self) -> Result<Option<SourceEvent>> {
        // Own the connection across this operation: cancellation/error drops it
        // instead of leaving a partially consumed result available for reuse.
        let mut conn = self
            .conn
            .take()
            .ok_or_else(|| fail("read", "source is not open"))?;
        let rows = self.fetch(&mut conn).await?;
        let event = self.finish_page(&mut conn, &rows).await?;
        self.conn = Some(conn);
        Ok(event)
    }

    async fn finish_page(&mut self, conn: &mut Conn, rows: &[Row]) -> Result<Option<SourceEvent>> {
        if !rows.is_empty() {
            return self.data_event(rows).map(Some);
        }
        self.idle = self.config.incremental;
        self.exhausted = !self.config.incremental;
        if self.exhausted {
            database(
                "read",
                self.config.connection.timeout,
                conn.query_drop("ROLLBACK"),
            )
            .await?;
        }
        Ok(self.idle.then_some(SourceEvent::Idle))
    }

    fn data_event(&mut self, rows: &[Row]) -> Result<SourceEvent> {
        let record = types::record(rows, Arc::clone(&self.schema))?;
        if record.get_array_memory_size() as u64 > self.config.bytes {
            return Err(fail("read", "decoded batch exceeds max_batch_bytes"));
        }
        self.advance_position(rows)?;
        let batch = Batch::table(
            vec![record],
            BatchMetadata::new("mysql", self.sequence, BTreeMap::new())?,
        )?;
        let cursor = self.cursor()?;
        self.idle = false;
        Ok(SourceEvent::Data { batch, cursor })
    }

    fn advance_position(&mut self, rows: &[Row]) -> Result<()> {
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| fail("read", "cursor sequence exhausted"))?;
        if self.keyset {
            self.values = self.last_cursor_values(rows.last().expect("nonempty rows"))?;
        } else {
            self.offset = self
                .offset
                .checked_add(rows.len() as u64)
                .ok_or_else(|| fail("read", "snapshot offset exhausted"))?;
            self.values.clear();
        }
        Ok(())
    }

    fn last_cursor_values(&self, last: &Row) -> Result<Vec<Value>> {
        self.ordering
            .iter()
            .map(|name| {
                let index = self
                    .schema
                    .index_of(name)
                    .map_err(|_| fail("read", "cursor column missing"))?;
                last.as_ref(index)
                    .cloned()
                    .ok_or_else(|| fail("read", "cursor value missing"))
            })
            .collect()
    }
}

pub(super) async fn load_schema(
    conn: &mut Conn,
    config: &ConnectionConfig,
    columns: &[ArrowFieldSpec],
) -> Result<SchemaRef> {
    let rows: Vec<(String, String, String, String)> = database("schema", config.timeout, conn.exec(
        "SELECT COLUMN_NAME, DATA_TYPE, COLUMN_TYPE, IS_NULLABLE FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? ORDER BY ORDINAL_POSITION", (&config.table,)
    )).await?;
    schema_from_columns(&rows, columns)
}

fn schema_from_columns(
    rows: &[(String, String, String, String)],
    columns: &[ArrowFieldSpec],
) -> Result<SchemaRef> {
    let fields = rows
        .iter()
        .filter(|(name, _, _, _)| {
            columns.is_empty() || columns.iter().any(|field| &field.name == name)
        })
        .map(mysql_field)
        .collect::<Result<Vec<_>>>()?;
    let schema = Arc::new(Schema::new(project_fields(fields, columns)?));
    if !columns.is_empty() && schema != crate::arrow_schema::schema_from_spec(columns)? {
        return Err(fail(
            "schema",
            "table schema differs from the declared Arrow projection",
        ));
    }
    Ok(schema)
}

fn project_fields(fields: Vec<Field>, columns: &[ArrowFieldSpec]) -> Result<Vec<Field>> {
    if fields.is_empty() {
        return Err(fail("schema", "table projection is empty"));
    }
    if columns.is_empty() {
        return Ok(fields);
    }
    columns
        .iter()
        .map(|spec| {
            fields
                .iter()
                .find(|field| field.name() == &spec.name)
                .cloned()
                .ok_or_else(|| fail("schema", "projection column is missing"))
        })
        .collect()
}

type UniqueIndexes = BTreeMap<String, Vec<Option<String>>>;

fn mysql_field((name, kind, full, nullable): &(String, String, String, String)) -> Result<Field> {
    identifier(name)?;
    Ok(Field::new(
        name,
        types::data_type(kind, full)?,
        nullable == "YES",
    ))
}

fn unique_indexes(indexes: Vec<(String, Option<String>, Option<u64>)>) -> UniqueIndexes {
    let mut unique = UniqueIndexes::new();
    for (index, name, prefix) in indexes {
        unique
            .entry(index)
            .or_default()
            .push(if prefix.is_none() { name } else { None });
    }
    unique
}

fn complete_unique_index(names: &[Option<String>], cursors: &[String]) -> bool {
    !names.is_empty()
        && names
            .iter()
            .all(|name| name.as_ref().is_some_and(|name| cursors.contains(name)))
}

fn snapshot_ordering(unique: &mut UniqueIndexes) -> Result<Vec<String>> {
    unique
        .remove("PRIMARY")
        .ok_or_else(|| fail("open", "snapshot pagination requires a primary key"))?
        .into_iter()
        .map(|name| name.ok_or_else(|| fail("open", "unsupported primary key")))
        .collect()
}

fn restore_integer(value: &serde_json::Value, kind: &DataType) -> Result<Value> {
    let candidate = if kind.is_unsigned_integer() {
        value.as_u64().map(Value::UInt)
    } else {
        value.as_i64().map(Value::Int)
    };
    candidate
        .filter(|value| cursor_in_range(value, kind))
        .ok_or_else(|| fail("recover", "cursor integer out of range"))
}

pub(super) fn row_bytes(row: &Row) -> u64 {
    (0..row.len())
        .map(|index| match row.as_ref(index) {
            Some(Value::Bytes(bytes)) => bytes.len() as u64 + 32,
            _ => 32,
        })
        .sum()
}

fn validate_result_columns(columns: &[Column], schema: &SchemaRef) -> Result<()> {
    if columns.len() != schema.fields().len() {
        return Err(fail("read", "table schema changed while reading"));
    }
    for (col, field) in columns.iter().zip(schema.fields()) {
        let nullable = !col.flags().contains(ColumnFlags::NOT_NULL_FLAG);
        if nullable != field.is_nullable()
            || wire_column_type(col).as_ref() != Some(field.data_type())
        {
            return Err(fail("read", "table schema changed while reading"));
        }
    }
    Ok(())
}

fn wire_column_type(col: &Column) -> Option<DataType> {
    let ct = col.column_type();
    let unsigned = col.flags().contains(ColumnFlags::UNSIGNED_FLAG);
    let int_type = if unsigned {
        wire_unsigned_int_type(ct)
    } else {
        wire_signed_int_type(ct)
    };
    int_type
        .or_else(|| wire_temporal_or_float_type(ct))
        .or_else(|| wire_text_or_binary_type(col, ct))
}

fn wire_unsigned_int_type(ct: ColumnType) -> Option<DataType> {
    match ct {
        ColumnType::MYSQL_TYPE_TINY => Some(DataType::UInt8),
        ColumnType::MYSQL_TYPE_SHORT | ColumnType::MYSQL_TYPE_YEAR => Some(DataType::UInt16),
        ColumnType::MYSQL_TYPE_INT24 | ColumnType::MYSQL_TYPE_LONG => Some(DataType::UInt32),
        ColumnType::MYSQL_TYPE_LONGLONG => Some(DataType::UInt64),
        _ => None,
    }
}

fn wire_signed_int_type(ct: ColumnType) -> Option<DataType> {
    match ct {
        ColumnType::MYSQL_TYPE_TINY => Some(DataType::Int8),
        ColumnType::MYSQL_TYPE_SHORT => Some(DataType::Int16),
        ColumnType::MYSQL_TYPE_YEAR => Some(DataType::UInt16),
        ColumnType::MYSQL_TYPE_INT24 | ColumnType::MYSQL_TYPE_LONG => Some(DataType::Int32),
        ColumnType::MYSQL_TYPE_LONGLONG => Some(DataType::Int64),
        _ => None,
    }
}

fn wire_temporal_or_float_type(ct: ColumnType) -> Option<DataType> {
    match ct {
        ColumnType::MYSQL_TYPE_FLOAT => Some(DataType::Float32),
        ColumnType::MYSQL_TYPE_DOUBLE => Some(DataType::Float64),
        ColumnType::MYSQL_TYPE_DATE => Some(DataType::Date32),
        ColumnType::MYSQL_TYPE_DATETIME | ColumnType::MYSQL_TYPE_TIMESTAMP => Some(
            DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
        ),
        _ => None,
    }
}

fn wire_text_or_binary_type(col: &Column, ct: ColumnType) -> Option<DataType> {
    const BINARY_CHARSET: u16 = 63;
    match ct {
        ColumnType::MYSQL_TYPE_BIT => Some(DataType::Binary),
        ColumnType::MYSQL_TYPE_TIME
        | ColumnType::MYSQL_TYPE_DECIMAL
        | ColumnType::MYSQL_TYPE_NEWDECIMAL
        | ColumnType::MYSQL_TYPE_JSON
        | ColumnType::MYSQL_TYPE_ENUM
        | ColumnType::MYSQL_TYPE_SET => Some(DataType::Utf8),
        ColumnType::MYSQL_TYPE_STRING
        | ColumnType::MYSQL_TYPE_VAR_STRING
        | ColumnType::MYSQL_TYPE_VARCHAR
        | ColumnType::MYSQL_TYPE_TINY_BLOB
        | ColumnType::MYSQL_TYPE_BLOB
        | ColumnType::MYSQL_TYPE_MEDIUM_BLOB
        | ColumnType::MYSQL_TYPE_LONG_BLOB => Some(if col.character_set() == BINARY_CHARSET {
            DataType::Binary
        } else {
            DataType::Utf8
        }),
        _ => None,
    }
}

fn cursor_in_range(value: &Value, kind: &DataType) -> bool {
    match (value, kind) {
        (Value::Int(n), DataType::Int8) => i8::try_from(*n).is_ok(),
        (Value::Int(n), DataType::Int16) => i16::try_from(*n).is_ok(),
        (Value::Int(n), DataType::Int32) => i32::try_from(*n).is_ok(),
        (Value::UInt(n), DataType::UInt8) => u8::try_from(*n).is_ok(),
        (Value::UInt(n), DataType::UInt16) => u16::try_from(*n).is_ok(),
        (Value::UInt(n), DataType::UInt32) => u32::try_from(*n).is_ok(),
        (Value::Int(_), DataType::Int64) | (Value::UInt(_), DataType::UInt64) => true,
        _ => false,
    }
}

#[async_trait]
impl StreamSource for MySqlSource {
    fn capabilities(&self) -> SourceCapabilities {
        self.capabilities.clone()
    }
    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if cursor.is_some() && !self.config.incremental {
            return Err(fail("open", "snapshot transactions cannot be resumed"));
        }
        let mut conn = self.open_connection().await?;
        self.initialize(&mut conn).await?;
        if let Some(cursor) = cursor {
            self.restore(&cursor)?;
        }
        self.conn = Some(conn);
        Ok(())
    }
    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.exhausted {
            return Ok(None);
        }
        if self.idle {
            tokio::time::sleep(self.config.poll).await;
        }
        self.next_page().await
    }
    async fn close(&mut self) -> Result<()> {
        self.url = None;
        if let Some(conn) = self.conn.take() {
            database("close", self.config.connection.timeout, conn.disconnect()).await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot_source() -> MySqlSource {
        let config = SourceConfig::parse(&JsonMap::from([
            ("table".into(), json!("orders")),
            ("mode".into(), json!("snapshot")),
            ("max_batch_rows".into(), json!(2)),
        ]))
        .unwrap();
        let mut source = MySqlSource::new(config, String::new()).unwrap();
        source.schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8, false),
        ]));
        source.ordering = vec!["id".into()];
        source.keyset = true;
        source
    }

    #[test]
    fn snapshot_pagination_uses_a_primary_key_keyset() {
        let mut source = snapshot_source();
        let (sql, params) = source.query().unwrap();
        assert_eq!(
            sql,
            "SELECT `id`, `label` FROM `orders` ORDER BY `id` LIMIT ?"
        );
        assert_eq!(params.len(), 1);
        assert!(!sql.contains("OFFSET"));
        source.values = vec![Value::Int(7)];
        let (sql, params) = source.query().unwrap();
        assert_eq!(
            sql,
            "SELECT `id`, `label` FROM `orders` WHERE (`id`) > (?) ORDER BY `id` LIMIT ?"
        );
        assert_eq!(params.len(), 2);
        assert_eq!(params[0], Value::Int(7));
        assert_eq!(params[1], Value::UInt(2));
        assert!(!sql.contains("OFFSET"));
    }

    #[test]
    fn snapshot_keyset_cursor_does_not_require_integer_primary_keys() {
        let mut source = snapshot_source();
        source.schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        source.sequence = 1;
        source.values = vec![Value::Bytes(b"orders-1".to_vec())];

        let cursor = source.cursor().unwrap();
        assert_eq!(cursor.payload()["sequence"], json!(1));
        assert_eq!(cursor.payload()["columns"], json!(["id"]));
    }

    #[test]
    fn snapshot_projection_without_primary_key_keeps_offset_fallback() {
        let mut source = snapshot_source();
        source.schema = Arc::new(Schema::new(vec![Field::new(
            "label",
            DataType::Utf8,
            false,
        )]));
        source.keyset = false;
        source.offset = 4;
        let (sql, params) = source.query().unwrap();
        assert_eq!(
            sql,
            "SELECT `label` FROM `orders` ORDER BY `id` LIMIT ? OFFSET ?"
        );
        assert_eq!(params, vec![Value::UInt(2), Value::UInt(4)]);
    }
}
