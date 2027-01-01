//! Preflight checks common to bounded order and distinct histories.

use super::{distinct::owned, stream::LateMetricDelta};
use crate::{CalcFlowError, Result};
use datafusion::arrow::ipc;

#[derive(Clone, Copy)]
pub(super) struct History(pub(super) &'static str);

impl History {
    pub(super) fn mismatch(self, message: impl std::fmt::Display) -> CalcFlowError {
        CalcFlowError::CheckpointMismatch {
            message: format!("{}: {message}", self.0),
        }
    }

    pub(super) fn validate_metrics(self, m: LateMetricDelta, closed: bool) -> Result<()> {
        if m.null_event_time_rows != 0 || m.null_event_time_batches != 0 {
            return Err(self.mismatch("unexpected null-time telemetry"));
        }
        if m.late_rows == 0 {
            return self.validate_zero_metrics(m);
        }
        if !closed
            || m.affected_batches == 0
            || m.affected_batches > m.late_rows
            || m.max_lateness_micros.is_none_or(|n| n == 0)
        {
            return Err(self.mismatch("invalid late totals"));
        }
        Ok(())
    }

    fn validate_zero_metrics(self, m: LateMetricDelta) -> Result<()> {
        if m.affected_batches != 0 || m.max_lateness_micros.is_some() {
            return Err(self.mismatch("inconsistent zero metrics"));
        }
        Ok(())
    }
    pub(super) fn validate_ipc(self, bytes: &[u8], rows: usize, columns: usize) -> Result<()> {
        let (footer, start) = self.read_footer(bytes)?;
        let mut total = 0;
        if let Some(blocks) = footer.recordBatches() {
            for block in blocks {
                total = owned::add(total, self.validate_block(bytes, block, start, columns)?)?;
            }
        }
        if total != rows {
            return Err(self.mismatch("IPC retained row count mismatch"));
        }
        Ok(())
    }

    fn read_footer(self, bytes: &[u8]) -> Result<(ipc::Footer<'_>, usize)> {
        if bytes.len() < 10 || &bytes[bytes.len() - 6..] != b"ARROW1" {
            return Err(self.mismatch("invalid IPC trailer"));
        }
        let size = u32::from_le_bytes(bytes[bytes.len() - 10..bytes.len() - 6].try_into().unwrap())
            as usize;
        let start = bytes
            .len()
            .checked_sub(owned::add(size, 10)?)
            .ok_or_else(|| self.mismatch("IPC footer length"))?;
        let footer =
            ipc::root_as_footer(&bytes[start..bytes.len() - 10]).map_err(|e| self.mismatch(e))?;
        if footer.dictionaries().is_some_and(|v| !v.is_empty()) {
            return Err(self.mismatch("dictionary history is unsupported"));
        }
        Ok((footer, start))
    }

    fn validate_block(
        self,
        bytes: &[u8],
        block: &ipc::Block,
        start: usize,
        columns: usize,
    ) -> Result<usize> {
        let batch = self.read_record(bytes, block, start)?;
        self.validate_nodes(batch, columns)?;
        self.validate_buffers(batch, block.bodyLength())?;
        usize::try_from(batch.length()).map_err(|e| self.mismatch(e))
    }

    fn read_record<'a>(
        self,
        bytes: &'a [u8],
        block: &ipc::Block,
        start: usize,
    ) -> Result<ipc::RecordBatch<'a>> {
        let offset = usize::try_from(block.offset()).map_err(|e| self.mismatch(e))?;
        let metadata = usize::try_from(block.metaDataLength()).map_err(|e| self.mismatch(e))?;
        self.validate_block_range(offset, metadata, block.bodyLength(), start)?;
        let message = self.read_message(bytes, offset, metadata)?;
        let batch = message
            .header_as_record_batch()
            .ok_or_else(|| self.mismatch("non-record history message"))?;
        if batch.compression().is_some() {
            return Err(self.mismatch("compressed history is unsupported"));
        }
        Ok(batch)
    }

    fn validate_block_range(
        self,
        offset: usize,
        metadata: usize,
        body: i64,
        start: usize,
    ) -> Result<()> {
        let body = usize::try_from(body).map_err(|e| self.mismatch(e))?;
        if owned::add(owned::add(offset, metadata)?, body)? > start || metadata < 8 {
            return Err(self.mismatch("IPC block exceeds file"));
        }
        Ok(())
    }

    fn read_message(
        self,
        bytes: &[u8],
        offset: usize,
        metadata: usize,
    ) -> Result<ipc::Message<'_>> {
        let prefix = if bytes.get(offset..offset + 4) == Some(&[255, 255, 255, 255]) {
            8
        } else {
            4
        };
        let range = bytes
            .get(offset + prefix..offset + metadata)
            .ok_or_else(|| self.mismatch("IPC message range"))?;
        ipc::root_as_message(range).map_err(|e| self.mismatch(e))
    }

    fn validate_nodes(self, batch: ipc::RecordBatch<'_>, columns: usize) -> Result<()> {
        let nodes = batch
            .nodes()
            .ok_or_else(|| self.mismatch("missing IPC nodes"))?;
        if nodes.len() != columns || nodes.iter().any(|n| Self::invalid_node(n, batch.length())) {
            return Err(self.mismatch("IPC row/node count mismatch"));
        }
        Ok(())
    }

    fn invalid_node(node: &ipc::FieldNode, length: i64) -> bool {
        node.length() != length || node.null_count() < 0 || node.null_count() > length
    }

    fn validate_buffers(self, batch: ipc::RecordBatch<'_>, body: i64) -> Result<()> {
        let buffers = batch
            .buffers()
            .ok_or_else(|| self.mismatch("missing IPC buffers"))?;
        if buffers.iter().any(|b| Self::invalid_buffer(b, body)) {
            return Err(self.mismatch("IPC buffer exceeds body"));
        }
        Ok(())
    }

    fn invalid_buffer(buffer: &ipc::Buffer, body: i64) -> bool {
        buffer.offset() < 0
            || buffer.length() < 0
            || buffer
                .offset()
                .checked_add(buffer.length())
                .is_none_or(|end| end > body)
    }
}
