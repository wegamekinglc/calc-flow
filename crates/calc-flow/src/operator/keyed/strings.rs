//! Owned key text in bounded pages. A single longer string gets its own page.
use super::{GroupId, VARIABLE_STEP_BYTES, keyed_error};
use crate::Result;
use datafusion::arrow::{
    array::{ArrayRef, GenericStringArray, GenericStringBuilder, OffsetSizeTrait},
    buffer::{Buffer, OffsetBuffer},
};
use std::sync::Arc;

#[derive(Default)]
pub(super) struct StringKeys {
    pages: Vec<String>,
    spans: Vec<Span>,
}

struct Span {
    page: u32,
    start: u16,
    valid: bool,
    len: usize,
}

impl Span {
    fn end(&self) -> usize {
        usize::from(self.start) + self.len
    }
}

impl StringKeys {
    pub(super) fn push(&mut self, value: Option<&str>) -> Result<()> {
        let text = value.unwrap_or_default();
        if self.pages.last().is_none_or(|page| {
            page.len() >= VARIABLE_STEP_BYTES || text.len() > VARIABLE_STEP_BYTES - page.len()
        }) {
            self.pages.push(String::new());
        }
        let page = u32::try_from(self.pages.len() - 1)
            .map_err(|_| keyed_error("string key page count overflowed"))?;
        let payload = &mut self.pages[page as usize];
        let start = u16::try_from(payload.len())
            .map_err(|_| keyed_error("string key page offset overflowed"))?;
        payload.push_str(text);
        self.spans.push(Span {
            page,
            start,
            valid: value.is_some(),
            len: text.len(),
        });
        Ok(())
    }

    pub(super) fn truncate(&mut self, groups: usize) {
        self.spans.truncate(groups);
        if let Some(last) = self.spans.last() {
            self.pages.truncate(last.page as usize + 1);
            self.pages[last.page as usize].truncate(last.end());
        } else {
            self.pages.clear();
        }
    }

    pub(super) fn get(&self, index: usize) -> Option<&str> {
        let span = &self.spans[index];
        span.valid
            .then(|| &self.pages[span.page as usize][usize::from(span.start)..span.end()])
    }

    pub(super) fn array<O: OffsetSizeTrait>(&self, groups: &[GroupId]) -> Result<ArrayRef> {
        if self.spans.len() == groups.len()
            && groups
                .iter()
                .enumerate()
                .all(|(i, group)| group.index() == i)
            && self.spans.iter().all(|span| span.valid)
        {
            return self.full_array::<O>();
        }
        let bytes = groups.iter().try_fold(0_usize, |total, group| {
            total
                .checked_add(self.spans[group.index()].len)
                .ok_or_else(|| keyed_error("key output byte count overflowed"))
        })?;
        checked_offset::<O>(bytes)?;
        let mut builder = GenericStringBuilder::<O>::with_capacity(groups.len(), bytes);
        builder.extend(groups.iter().map(|group| self.get(group.index())));
        Ok(Arc::new(builder.finish()))
    }

    // A complete ordered snapshot can copy each page in one operation.
    fn full_array<O: OffsetSizeTrait>(&self) -> Result<ArrayRef> {
        let mut offsets = Vec::with_capacity(self.spans.len() + 1);
        offsets.push(O::default());
        let mut total = 0_usize;
        for span in &self.spans {
            total = total
                .checked_add(span.len)
                .ok_or_else(|| keyed_error("key output byte count overflowed"))?;
            offsets.push(checked_offset::<O>(total)?);
        }
        let mut bytes = Vec::with_capacity(total);
        for page in &self.pages {
            bytes.extend_from_slice(page.as_bytes());
        }
        let array = GenericStringArray::<O>::try_new(
            OffsetBuffer::new(offsets.into()),
            Buffer::from_vec(bytes),
            None,
        )
        .map_err(|error| keyed_error(error.to_string()))?;
        Ok(Arc::new(array))
    }
}

fn checked_offset<O: OffsetSizeTrait>(bytes: usize) -> Result<O> {
    O::from_usize(bytes).ok_or_else(|| keyed_error("key output exceeds string offset range"))
}

impl super::KeyStore {
    /// A single unfiltered string column needs no row-sized vector of partial hashes.
    pub(super) fn route_string_column(
        &mut self,
        arrays: &[ArrayRef],
        limit: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Option<Result<Vec<GroupId>>> {
        use datafusion::arrow::{
            array::{LargeStringArray, StringArray},
            datatypes::DataType,
        };
        let [array] = arrays else {
            return None;
        };
        match array.data_type() {
            DataType::Utf8 => Some(self.route_text::<StringArray>(array, limit, check)),
            DataType::LargeUtf8 => Some(self.route_text::<LargeStringArray>(array, limit, check)),
            _ => None,
        }
    }

    fn route_text<T: super::StringKeyArray + 'static>(
        &mut self,
        array: &ArrayRef,
        limit: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<GroupId>> {
        #[cfg(test)]
        super::HASH_CALLS.with(|count| count.set(count.get() + 1));
        let input = super::typed_string::<T>(array)?;
        let mut seed = super::StableHash::new();
        seed.bytes(&[super::canonical_tag(input.data_type())?]);
        let mut variable = super::VariableWork::new(check);
        let mut groups = Vec::with_capacity(input.len());
        for row in 0..input.len() {
            let mut hash = seed;
            super::hash_string(&mut hash, input, row, &mut variable)?;
            let hash = hash.finish();
            let group = match self.find_text(input, row, hash, &mut variable)? {
                Some(group) => group,
                None => self.birth(std::slice::from_ref(array), row, hash, limit, &mut variable)?,
            };
            groups.push(group);
        }
        Ok(groups)
    }

    fn find_text<T: super::StringKeyArray>(
        &self,
        input: &T,
        row: usize,
        hash: u64,
        variable: &mut super::VariableWork<'_>,
    ) -> Result<Option<GroupId>> {
        let (super::KeyColumn::Utf8(keys) | super::KeyColumn::LargeUtf8(keys)) = &self.columns[0]
        else {
            unreachable!("compiled single string column")
        };
        for &group in self.index.iter_hash(hash) {
            if self.hashes[group.index()] == hash
                && super::string_equality(keys.get(group.index()), input, row, variable)?
            {
                return Ok(Some(group));
            }
        }
        Ok(None)
    }
}
