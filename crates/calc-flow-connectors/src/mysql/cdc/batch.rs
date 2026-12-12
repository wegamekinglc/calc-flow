use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{Array, StringArray, StringBuilder, UInt64Array, UInt64Builder};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use calc_flow::{Batch, BatchMetadata, Result};

use super::config::CdcConfig;
use super::decode::{Change, Image, Operation};
use super::fail;

pub(super) const MAX_VALUE_BYTES: usize = 256;

pub(super) fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("op", DataType::Utf8, false),
        Field::new("before_id", DataType::UInt64, true),
        Field::new("before_value", DataType::Utf8, true),
        Field::new("after_id", DataType::UInt64, true),
        Field::new("after_value", DataType::Utf8, true),
    ]))
}

#[derive(Default)]
struct ImageColumns {
    id: UInt64Builder,
    value: StringBuilder,
}

impl ImageColumns {
    fn append(&mut self, image: Option<(u64, &str)>) {
        self.id.append_option(image.map(|(id, _)| id));
        self.value.append_option(image.map(|(_, text)| text));
    }
}

#[derive(Default)]
pub(super) struct EventBatch {
    op: StringBuilder,
    before: ImageColumns,
    after: ImageColumns,
    rows: usize,
    bytes: usize,
}

impl EventBatch {
    pub(super) fn for_changes(changes: &[Change]) -> Self {
        let len = changes.len();
        let images = |get: fn(&Change) -> Option<&Image>| {
            let bytes = changes
                .iter()
                .filter_map(get)
                .map(|image| image.text.len())
                .sum();
            ImageColumns {
                id: UInt64Builder::with_capacity(len),
                value: StringBuilder::with_capacity(len, bytes),
            }
        };
        Self {
            op: StringBuilder::with_capacity(len, 6 * len),
            before: images(|row| row.before.as_ref()),
            after: images(|row| row.after.as_ref()),
            rows: 0,
            bytes: 0,
        }
    }

    pub(super) fn append_snapshot(&mut self, page: &RecordBatch, config: &CdcConfig) -> Result<()> {
        let ids = page.column(0).as_any().downcast_ref::<UInt64Array>();
        let values = page.column(1).as_any().downcast_ref::<StringArray>();
        let (Some(ids), Some(values)) = (ids, values) else {
            return Err(fail("read", "snapshot columns changed after validation"));
        };
        for (id, value) in ids.iter().zip(values.iter()) {
            let (Some(id), Some(value)) = (id, value) else {
                return Err(fail("read", "snapshot key and value must be non-null"));
            };
            self.append("snapshot", None, Some((id, value)), config)?;
        }
        Ok(())
    }

    pub(super) fn append_changes(&mut self, changes: &[Change], config: &CdcConfig) -> Result<()> {
        for change in changes {
            let op = match change.op {
                Operation::Insert => "insert",
                Operation::Update => "update",
                Operation::Delete => "delete",
            };
            self.append(
                op,
                image(change.before.as_ref()),
                image(change.after.as_ref()),
                config,
            )?;
        }
        Ok(())
    }

    fn append(
        &mut self,
        op: &str,
        before: Option<(u64, &str)>,
        after: Option<(u64, &str)>,
        config: &CdcConfig,
    ) -> Result<()> {
        let before_bytes = value_size(before)?;
        let after_bytes = value_size(after)?;
        // Include fixed-width IDs, offsets, validity bits and operation bytes.
        let new_bytes = self.bytes + 32 + op.len() + before_bytes + after_bytes;
        if self.rows >= config.max_batch_rows || new_bytes > config.max_batch_bytes {
            return Err(fail(
                "read",
                "initial snapshot or transaction exceeds its batch budget",
            ));
        }
        self.op.append_value(op);
        self.before.append(before);
        self.after.append(after);
        self.rows += 1;
        self.bytes = new_bytes;
        Ok(())
    }

    pub(super) fn seal(mut self, sequence: u64, config: &CdcConfig) -> Result<Batch> {
        let record = RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(self.op.finish()),
                Arc::new(self.before.id.finish()),
                Arc::new(self.before.value.finish()),
                Arc::new(self.after.id.finish()),
                Arc::new(self.after.value.finish()),
            ],
        )
        .map_err(|_| fail("read", "could not construct the change batch"))?;
        let batch = Batch::table(
            vec![record],
            BatchMetadata::new("mysql-cdc", sequence, BTreeMap::new())?,
        )?;
        if batch.estimated_bytes()? > config.max_batch_bytes {
            return Err(fail("read", "change batch exceeds max_batch_bytes"));
        }
        Ok(batch)
    }
}

fn image(image: Option<&Image>) -> Option<(u64, &str)> {
    image.map(|image| (image.id, image.text.as_str()))
}

fn value_size(image: Option<(u64, &str)>) -> Result<usize> {
    let bytes = image.map_or(0, |(_, value)| value.len());
    if bytes > MAX_VALUE_BYTES {
        return Err(fail("read", "change value exceeds the text byte limit"));
    }
    Ok(bytes)
}
