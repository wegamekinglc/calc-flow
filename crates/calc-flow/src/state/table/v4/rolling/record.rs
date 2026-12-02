//! Local Arrow record validation for Rolling checkpoint pages.

use datafusion::arrow::{ipc, record_batch::RecordBatch};

use super::super::read_record;
use crate::{CalcFlowError, Result, state::v4::mismatch};

pub(super) fn read_rolling_record(bytes: &[u8]) -> Result<RecordBatch> {
    let (footer, footer_start) = read_arrow_footer(bytes)?;
    let records = footer
        .recordBatches()
        .filter(|records| records.len() == 1)
        .ok_or_else(|| mismatch("Rolling Arrow page requires one record".into()))?;
    if footer.schema().is_none() {
        return Err(mismatch("Rolling Arrow footer schema is absent".into()));
    }
    for block in footer.dictionaries().into_iter().flatten().chain(records) {
        validate_arrow_block(&bytes[..footer_start], block)?;
    }
    read_record(bytes)
}

fn read_arrow_footer(bytes: &[u8]) -> Result<(ipc::Footer<'_>, usize)> {
    let trailer_start = bytes
        .len()
        .checked_sub(10)
        .ok_or_else(|| mismatch("Rolling Arrow footer length is absent".into()))?;
    let trailer: [u8; 10] = bytes[trailer_start..]
        .try_into()
        .expect("checked trailer size");
    let footer_len = ipc::reader::read_footer_length(trailer)
        .map_err(|_| mismatch("Rolling Arrow footer length is invalid".into()))?;
    let footer_start = trailer_start
        .checked_sub(footer_len)
        .filter(|start| *start >= 8)
        .ok_or_else(|| mismatch("Rolling Arrow footer length exceeds the page".into()))?;
    if !bytes.starts_with(b"ARROW1") {
        return Err(mismatch("Rolling Arrow file magic differs".into()));
    }
    let footer = ipc::root_as_footer(&bytes[footer_start..trailer_start])
        .map_err(|_| mismatch("Rolling Arrow footer is invalid".into()))?;
    Ok((footer, footer_start))
}

fn read_arrow_block_message<'a>(bytes: &'a [u8], block: &ipc::Block) -> Result<ipc::Message<'a>> {
    let metadata = read_arrow_block_metadata(bytes, block)?;
    let prefix = if metadata.starts_with(&[255; 4]) {
        8
    } else {
        4
    };
    ipc::root_as_message(metadata.get(prefix..).ok_or_else(invalid_arrow_block)?)
        .map_err(|_| mismatch("Rolling Arrow block metadata is invalid".into()))
}

fn read_arrow_block_metadata<'a>(bytes: &'a [u8], block: &ipc::Block) -> Result<&'a [u8]> {
    let offset = usize::try_from(block.offset()).map_err(|_| invalid_arrow_block())?;
    let metadata_len =
        usize::try_from(block.metaDataLength()).map_err(|_| invalid_arrow_block())?;
    let body_len = usize::try_from(block.bodyLength()).map_err(|_| invalid_arrow_block())?;
    let metadata_end = offset
        .checked_add(metadata_len)
        .ok_or_else(invalid_arrow_block)?;
    let body_end = metadata_end
        .checked_add(body_len)
        .ok_or_else(invalid_arrow_block)?;
    if offset < 8 || body_end > bytes.len() {
        return Err(invalid_arrow_block());
    }
    Ok(&bytes[offset..metadata_end])
}

fn invalid_arrow_block() -> CalcFlowError {
    mismatch("Rolling Arrow block exceeds its page bounds".into())
}

fn validate_arrow_block(bytes: &[u8], block: &ipc::Block) -> Result<()> {
    let message = read_arrow_block_message(bytes, block)?;
    let record = message
        .header_as_record_batch()
        .or_else(|| {
            message
                .header_as_dictionary_batch()
                .and_then(|value| value.data())
        })
        .ok_or_else(|| mismatch("Rolling Arrow block record is absent".into()))?;
    if message.bodyLength() != block.bodyLength() || record.length() < 0 {
        return Err(invalid_arrow_block());
    }
    if record.compression().is_some() {
        return Err(mismatch(
            "Rolling Arrow page compression is unsupported".into(),
        ));
    }
    validate_arrow_buffers(record, block.bodyLength())
}

fn validate_arrow_buffers(record: ipc::RecordBatch<'_>, body_length: i64) -> Result<()> {
    for buffer in record.buffers().into_iter().flatten() {
        if buffer.offset() < 0
            || buffer.length() < 0
            || buffer
                .offset()
                .checked_add(buffer.length())
                .is_none_or(|end| end > body_length)
        {
            return Err(invalid_arrow_block());
        }
    }
    Ok(())
}
