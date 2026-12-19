//! Bounded pages for single keys and individually owned text for composite keys.
use super::{GroupId, VARIABLE_STEP_BYTES, keyed_error};
use crate::Result;
use datafusion::arrow::{
    array::{ArrayRef, GenericStringArray, GenericStringBuilder, OffsetSizeTrait},
    buffer::{Buffer, OffsetBuffer},
};
use std::sync::Arc;

pub(super) enum TextColumn {
    Single(Box<StringKeys>),
    Composite(Vec<Option<Box<str>>>),
}

impl TextColumn {
    pub(super) fn new(single: bool) -> Self {
        if single {
            Self::Single(Box::default())
        } else {
            Self::Composite(Vec::new())
        }
    }

    pub(super) fn push(&mut self, value: Option<&str>) -> Result<()> {
        match self {
            Self::Single(keys) => keys.push(value),
            Self::Composite(values) => {
                // At most two slots per group, including the first allocation.
                if values.capacity() == 0 {
                    values.reserve_exact(2);
                }
                values.push(value.map(Box::from));
                Ok(())
            }
        }
    }

    pub(super) fn truncate(&mut self, groups: usize) {
        match self {
            Self::Single(keys) => keys.truncate(groups),
            Self::Composite(values) => {
                values.truncate(groups);
                if values.capacity().div_ceil(2) > groups {
                    values.shrink_to_fit();
                }
            }
        }
    }

    pub(super) fn get(&self, index: usize) -> Option<&str> {
        match self {
            Self::Single(keys) => keys.get(index),
            Self::Composite(values) => values[index].as_deref(),
        }
    }

    pub(super) fn array<O: OffsetSizeTrait>(&self, groups: &[GroupId]) -> Result<ArrayRef> {
        if let Self::Single(keys) = self
            && keys.is_complete(groups)
        {
            return keys.full_array::<O>();
        }
        let bytes = groups.iter().try_fold(0_usize, |total, group| {
            total
                .checked_add(self.get(group.index()).map_or(0, str::len))
                .ok_or_else(|| keyed_error("key output byte count overflowed"))
        })?;
        checked_offset::<O>(bytes)?;
        let mut builder = GenericStringBuilder::<O>::with_capacity(groups.len(), bytes);
        builder.extend(groups.iter().map(|group| self.get(group.index())));
        Ok(Arc::new(builder.finish()))
    }
}

#[derive(Default)]
pub(super) struct StringKeys {
    pages: Vec<String>,
    spans: Vec<Span>,
}

struct Span {
    page: u32,
    start: u16,
    valid: bool,
}

impl StringKeys {
    fn push(&mut self, value: Option<&str>) -> Result<()> {
        let text = value.unwrap_or_default();
        if self.pages.last().is_none_or(|page| {
            page.len() >= VARIABLE_STEP_BYTES || text.len() > VARIABLE_STEP_BYTES - page.len()
        }) {
            if let Some(closed) = self.pages.last_mut() {
                closed.shrink_to_fit();
            }
            self.pages.push(String::new());
        }
        let page = u32::try_from(self.pages.len() - 1)
            .map_err(|_| keyed_error("string key page count overflowed"))?;
        let payload = &mut self.pages[page as usize];
        let start = u16::try_from(payload.len())
            .map_err(|_| keyed_error("string key page offset overflowed"))?;
        append_text(payload, text, self.spans.len());
        self.spans.push(Span {
            page,
            start,
            valid: value.is_some(),
        });
        Ok(())
    }

    fn truncate(&mut self, groups: usize) {
        if groups >= self.spans.len() {
            return;
        }
        let end = groups.checked_sub(1).map(|last| self.end(last));
        self.spans.truncate(groups);
        if let (Some(last), Some(end)) = (self.spans.last(), end) {
            self.pages.truncate(last.page as usize + 1);
            let payload = &mut self.pages[last.page as usize];
            payload.truncate(end);
            payload.shrink_to_fit();
        } else {
            self.pages.clear();
        }
        self.pages.shrink_to_fit();
        self.spans.shrink_to_fit();
    }

    // Adjacent keys share a boundary, including null and empty strings.
    fn end(&self, index: usize) -> usize {
        let page = self.spans[index].page;
        match self.spans.get(index + 1) {
            Some(next) if next.page == page => usize::from(next.start),
            _ => self.pages[page as usize].len(),
        }
    }

    fn len_at(&self, index: usize) -> usize {
        self.end(index) - usize::from(self.spans[index].start)
    }

    fn get(&self, index: usize) -> Option<&str> {
        let span = &self.spans[index];
        span.valid
            .then(|| &self.pages[span.page as usize][usize::from(span.start)..self.end(index)])
    }

    fn is_complete(&self, groups: &[GroupId]) -> bool {
        self.spans.len() == groups.len()
            && groups
                .iter()
                .enumerate()
                .all(|(i, group)| group.index() == i)
            && self.spans.iter().all(|span| span.valid)
    }

    // A complete ordered snapshot can copy each page in one operation.
    fn full_array<O: OffsetSizeTrait>(&self) -> Result<ArrayRef> {
        let mut offsets = Vec::with_capacity(self.spans.len() + 1);
        offsets.push(O::default());
        let mut total = 0_usize;
        for i in 0..self.spans.len() {
            total = total
                .checked_add(self.len_at(i))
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

fn append_text(page: &mut String, text: &str, groups: usize) {
    let required = page.len() + text.len();
    if required > page.capacity() {
        // Only the open page has spare capacity. Up to half the
        // per-key overhead pays for growth, the rest for offsets.
        let spare = groups.saturating_mul(size_of::<Arc<str>>());
        let target = page
            .capacity()
            .saturating_mul(2)
            .min(required.saturating_add(spare))
            .min(VARIABLE_STEP_BYTES)
            .max(required);
        page.reserve_exact(target - page.len());
    }
    page.push_str(text);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_composite_rollbacks_release_odd_slot_capacities() {
        let mut column = TextColumn::new(false);
        for _ in 0..5 {
            column.push(Some("key")).unwrap();
        }
        for groups in [3, 1, 0] {
            column.truncate(groups);
            let TextColumn::Composite(values) = &column else {
                unreachable!();
            };
            assert_eq!(values.len(), groups);
            assert!(
                values.capacity() <= 2 * groups,
                "{groups} groups retained {} slots",
                values.capacity()
            );
        }
    }

    #[test]
    fn string_page_capacity_stays_within_the_key_charge() {
        let mut keys = StringKeys::default();
        let large = "x".repeat(VARIABLE_STEP_BYTES - 1);
        keys.push(Some(&large)).unwrap();
        keys.push(Some("y")).unwrap();
        let allocated: usize = keys.pages.iter().map(String::capacity).sum();
        assert!(
            allocated <= VARIABLE_STEP_BYTES + 2 * size_of::<Arc<str>>(),
            "{allocated}"
        );
        assert_eq!(keys.get(0), Some(large.as_str()));
        assert_eq!(keys.get(1), Some("y"));
    }

    #[test]
    fn string_page_rollback_releases_capacity_beyond_the_prefix() {
        let mut keys = StringKeys::default();
        keys.push(Some("a")).unwrap();
        keys.push(Some(&"b".repeat(32 << 10))).unwrap();
        keys.truncate(1);
        assert_eq!(keys.get(0), Some("a"));
        assert!(keys.pages[0].capacity() <= 1 + 2 * size_of::<Arc<str>>());
    }
}
