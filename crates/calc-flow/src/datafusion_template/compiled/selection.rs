//! Select the rows of a projected record using a Boolean mask.

use std::sync::Arc;

use datafusion::arrow::{
    array::{Array, ArrayRef, AsArray, BooleanArray, Float64Array, Int64Array, UInt64Array},
    buffer::Buffer,
    compute::{FilterBuilder, filter_record_batch},
    datatypes::{DataType, Float64Type, Int64Type, Schema, UInt64Type},
    error::ArrowError,
    record_batch::RecordBatch,
    util::bit_chunk_iterator::BitChunks,
};

use crate::runtime::streaming::morsel_pool::FilterBuffers;

#[derive(Clone, Copy)]
pub(super) enum PairOutput<'a> {
    ShareFull,
    Block(Option<&'a FilterBuffers>),
}

impl PairOutput<'_> {
    fn allocate(self, count: usize) -> Vec<u64> {
        match self {
            Self::Block(Some(buffers)) => buffers.take(count),
            _ => Vec::with_capacity(count),
        }
    }

    fn publish(self, words: Vec<u64>) -> Buffer {
        match self {
            Self::Block(Some(buffers)) => buffers.publish(words),
            _ => Buffer::from_vec(words),
        }
    }
}

// Leave small batches on Arrow's kernels.
pub(super) const MIN_PAIR_ROWS: usize = 1024;

pub(super) fn filter_columns(
    projected: &RecordBatch,
    mask: &BooleanArray,
) -> Result<RecordBatch, ArrowError> {
    let [left, right] = projected.columns() else {
        return filter_record_batch(projected, mask);
    };
    if mask.len() == projected.num_rows() && mask.len() >= MIN_PAIR_ROWS && supports_pair(projected)
    {
        return filter_pair(projected, mask, PairOutput::ShareFull);
    }
    // Avoid Arrow's shared index list even if the columns need separate kernels.
    if left.data_type().is_primitive() && right.data_type().is_primitive() {
        FilterBuilder::new(mask)
            .build()
            .filter_record_batch(projected)
    } else {
        filter_record_batch(projected, mask)
    }
}

pub(super) fn supports_pair(batch: &RecordBatch) -> bool {
    supports_pair_types(batch.schema_ref())
        && batch
            .columns()
            .iter()
            .all(|column| column.null_count() == 0)
}

pub(super) fn supports_pair_types(schema: &Schema) -> bool {
    schema.fields().len() == 2
        && schema.fields().iter().all(|field| {
            matches!(
                field.data_type(),
                DataType::Int64 | DataType::UInt64 | DataType::Float64
            )
        })
}

pub(super) fn filter_pair(
    batch: &RecordBatch,
    mask: &BooleanArray,
    output: PairOutput<'_>,
) -> Result<RecordBatch, ArrowError> {
    let valid_bits = mask.nulls().map(|nulls| nulls.inner().bit_chunks());
    let mut validity = valid_bits.as_ref().map(BitChunks::iter_padded);
    let words = mask.values().bit_chunks().iter_padded().map(|bits| {
        if let Some(valid) = &mut validity {
            bits & valid.next().expect("mask and validity have equal length")
        } else {
            bits
        }
    });
    filter_words(batch, mask.true_count(), words, output)
}

// Select precomputed bits instead of shifting by a different amount in
// every lane. A short final word uses only the low bits of the same table.
#[inline]
fn pack_word(values: &[u64], mask: u64, expected: u64) -> u64 {
    const BITS: [u64; 64] = {
        let mut bits = [0; 64];
        let mut i = 0;
        while i < 64 {
            bits[i] = 1 << i;
            i += 1;
        }
        bits
    };
    debug_assert!(values.len() <= BITS.len());
    values.iter().zip(&BITS).fold(0, |flags, (&value, &bit)| {
        flags | if value & mask == expected { bit } else { 0 }
    })
}

// Equal masked values prove equality of all 64 predicate bits. Otherwise
// pack the entire word to check which comparisons actually changed.
fn same_masked_values(first: &[u64; 64], next: &[u64; 64], mask: u64) -> bool {
    let changed = first
        .iter()
        .zip(next)
        .fold(0, |bits, (a, b)| bits | (a ^ b));
    changed & mask == 0
}

fn extend_strided(output: &mut Vec<u64>, values: &[u64], stride: usize) {
    fn copy<const STRIDE: usize>(output: &mut Vec<u64>, values: &[u64]) {
        let (groups, tail) = values.as_chunks::<STRIDE>();
        output.extend(groups.iter().map(|group| group[0]));
        if let Some(&value) = tail.first() {
            output.push(value);
        }
    }
    match stride {
        2 => copy::<2>(output, values),
        4 => copy::<4>(output, values),
        8 => copy::<8>(output, values),
        _ => output.extend(values.iter().step_by(stride).copied()),
    }
}

// The sampled start and stride are only layout hints. Each block still
// checks every row, including when the interior has a different pattern.
pub(super) fn sample_stride(values: &[u64], mask: u64, expected: u64) -> Option<(usize, usize)> {
    let (words, tail) = values.as_chunks::<64>();
    let first_word = words.first()?;
    let first = pack_word(first_word, mask, expected);
    let last = pack_word(tail, mask, expected);
    let stride = selection_stride(first, last, tail.len())?;
    same_masked_values(first_word, words.last()?, mask)
        .then_some((first.trailing_zeros() as usize, stride))
}

pub(super) fn prepare_strided_buffers(
    buffers: &FilterBuffers,
    values: &[u64],
    mask: u64,
    expected: u64,
    block_rows: usize,
) {
    let Some((start, stride)) = sample_stride(values, mask, expected) else {
        return;
    };
    buffers.prepare_pairs(
        values
            .chunks(block_rows)
            .map(|block| block.len().saturating_sub(start).div_ceil(stride)),
    );
}

pub(super) fn filter_masked_pair(
    batch: &RecordBatch,
    values: &[u64],
    mask: u64,
    expected: u64,
    output: PairOutput<'_>,
) -> Result<RecordBatch, ArrowError> {
    let (chunks, tail) = values.as_chunks::<64>();
    let first = pack_word(&chunks[0], mask, expected);
    let mut repeats = 1 + chunks[1..]
        .iter()
        .take_while(|next| same_masked_values(&chunks[0], next, mask))
        .count();
    let mut suffix = Vec::new();
    let mut count = 0;
    // Different masked values can still produce the same selection bits.
    // Keep a single copy until the first change in the selection itself.
    for chunk in &chunks[repeats..] {
        let bits = pack_word(chunk, mask, expected);
        if suffix.is_empty() {
            if bits == first {
                repeats += 1;
                continue;
            }
            suffix.reserve_exact(chunks.len() - repeats);
        }
        suffix.push(bits);
        count += bits.count_ones() as usize;
    }
    let last = pack_word(tail, mask, expected);
    let hits = first.count_ones();
    count += repeats * hits as usize + last.count_ones() as usize;
    if suffix.is_empty()
        && let Some(stride) = selection_stride(first, last, tail.len())
    {
        let start = first.trailing_zeros() as usize;
        let take = |column: &ArrayRef| {
            let buffer = value_buffer(column.as_ref());
            let values = buffer.typed_data::<u64>();
            let mut words = output.allocate(count);
            extend_strided(&mut words, &values[start..], stride);
            make_column(column.data_type(), output.publish(words))
        };
        return RecordBatch::try_new(
            batch.schema(),
            vec![take(batch.column(0))?, take(batch.column(1))?],
        );
    }
    let words = std::iter::repeat_n(first, repeats)
        .chain(suffix)
        .chain((!tail.is_empty()).then_some(last));
    filter_words(batch, count, words, output)
}

// A repeating period with one hit per period describes a strided
// selection only if the partial final word matches it too.
fn selection_stride(first: u64, last: u64, tail_len: usize) -> Option<usize> {
    let hits = first.count_ones();
    if !hits.is_power_of_two() || hits == 64 {
        return None;
    }
    let stride = 64 / hits;
    (first.rotate_right(stride) == first && last == first & ((1 << tail_len) - 1))
        .then_some(stride as usize)
}

fn filter_words(
    batch: &RecordBatch,
    count: usize,
    words: impl Iterator<Item = u64>,
    output: PairOutput<'_>,
) -> Result<RecordBatch, ArrowError> {
    if count == 0 {
        return Ok(RecordBatch::new_empty(batch.schema()));
    }
    if matches!(output, PairOutput::ShareFull) && count == batch.num_rows() {
        return Ok(batch.clone());
    }

    // Copy native 64-bit words without converting floating point or signed values.
    let left = batch.column(0);
    let right = batch.column(1);
    let left_values = value_buffer(left.as_ref());
    let right_values = value_buffer(right.as_ref());
    let a = left_values.typed_data::<u64>();
    let b = right_values.typed_data::<u64>();
    let mut out_a = output.allocate(count);
    let mut out_b = output.allocate(count);
    gather_words(words, a, b, &mut out_a, &mut out_b);
    RecordBatch::try_new(
        batch.schema(),
        vec![
            make_column(left.data_type(), output.publish(out_a))?,
            make_column(right.data_type(), output.publish(out_b))?,
        ],
    )
}

fn gather_words(
    words: impl Iterator<Item = u64>,
    a: &[u64],
    b: &[u64],
    out_a: &mut Vec<u64>,
    out_b: &mut Vec<u64>,
) {
    for (word, bits) in words.enumerate() {
        if bits == 0 {
            continue;
        }
        let base = word * 64;
        // A single run becomes two contiguous copies. For scattered matches,
        // decode each selected position once and append both values in order.
        let first = bits.trailing_zeros() as usize;
        let run = bits >> first;
        if run & run.wrapping_add(1) == 0 {
            let start = base + first;
            let end = start + run.trailing_ones() as usize;
            out_a.extend_from_slice(&a[start..end]);
            out_b.extend_from_slice(&b[start..end]);
        } else {
            gather_scattered(bits, &a[base..], &b[base..], out_a, out_b);
        }
    }
}

// Decode four positions once for both columns. Appending the two arrays
// checks output capacity per group instead of once per selected value.
#[inline]
fn gather_scattered(
    mut bits: u64,
    a: &[u64],
    b: &[u64],
    out_a: &mut Vec<u64>,
    out_b: &mut Vec<u64>,
) {
    for _ in 0..bits.count_ones() / 4 {
        let [first, second, third, fourth] = std::array::from_fn(|_| {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            i
        });
        // Array::map can call a separate iterator for every element in
        // portable release builds. Keep the four loads explicit.
        out_a.extend_from_slice(&[a[first], a[second], a[third], a[fourth]]);
        out_b.extend_from_slice(&[b[first], b[second], b[third], b[fourth]]);
    }
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        out_a.push(a[i]);
        out_b.push(b[i]);
        bits &= bits - 1;
    }
}

// Primitive arrays already expose their logical slice. Avoid building
// temporary ArrayData buffer lists on every input and output column.
fn value_buffer(column: &dyn Array) -> Buffer {
    let values = match column.data_type() {
        DataType::UInt64 => column
            .as_primitive_opt::<UInt64Type>()
            .map(|a| a.values().inner()),
        DataType::Int64 => column
            .as_primitive_opt::<Int64Type>()
            .map(|a| a.values().inner()),
        DataType::Float64 => column
            .as_primitive_opt::<Float64Type>()
            .map(|a| a.values().inner()),
        _ => None,
    };
    if let Some(buffer) = values {
        // ScalarBuffer can end with unused bytes after its last whole value.
        return buffer.slice_with_length(0, column.len() * 8);
    }
    // A custom Array implementation may expose the same physical layout.
    let data = column.to_data();
    data.buffers()[0].slice_with_length(data.offset() * 8, data.len() * 8)
}

fn make_column(data_type: &DataType, buffer: Buffer) -> Result<ArrayRef, ArrowError> {
    Ok(match data_type {
        DataType::UInt64 => Arc::new(UInt64Array::new(buffer.into(), None)),
        DataType::Int64 => Arc::new(Int64Array::new(buffer.into(), None)),
        DataType::Float64 => Arc::new(Float64Array::new(buffer.into(), None)),
        _ => {
            return Err(ArrowError::InvalidArgumentError(format!(
                "unsupported filter column {data_type}"
            )));
        }
    })
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};

    use super::*;

    #[test]
    fn pair_ignores_trailing_bytes_beyond_the_last_value() {
        let sequence = (0..1024_u64).collect::<Vec<_>>();
        let index: ArrayRef = Arc::new(UInt64Array::from(sequence.clone()));
        let prices = Buffer::from_vec((0..=1024).map(f64::from).collect::<Vec<_>>());
        for extra in 1..8 {
            let buffer = prices.slice_with_length(0, sequence.len() * 8 + extra);
            let price: ArrayRef = Arc::new(Float64Array::new(buffer.into(), None));
            let batch =
                RecordBatch::try_from_iter([("sequence", Arc::clone(&index)), ("price", price)])
                    .unwrap();
            let keep: BooleanArray = sequence.iter().map(|i| Some(i % 4 == 0)).collect();
            let expected = filter_record_batch(&batch, &keep).unwrap();
            assert_eq!(filter_columns(&batch, &keep).unwrap(), expected);
            assert_eq!(
                filter_masked_pair(&batch, &sequence, 3, 0, PairOutput::ShareFull).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn nullable_predicate_needs_only_two_output_buffers() {
        let rows = 65_536_u32;
        let count = rows as usize;
        let batch = RecordBatch::try_from_iter([
            (
                "sequence",
                Arc::new(UInt64Array::from_iter_values((0..rows).map(u64::from))) as ArrayRef,
            ),
            (
                "price",
                Arc::new(Float64Array::from_iter_values((0..rows).map(f64::from))) as ArrayRef,
            ),
        ])
        .unwrap();
        // Value and validity bits can have distinct offsets. Nulls whose
        // physical value is true must never contribute either output value.
        let values = BooleanBuffer::collect_bool(count + 3, |i| i % 2 != 0).slice(3, count);
        let valid = BooleanBuffer::collect_bool(count + 5, |i| i % 4 < 2).slice(5, count);
        let mask = BooleanArray::new(values, Some(NullBuffer::new(valid)));
        let mut result = None;
        let allocations = allocation_counter::measure(|| {
            result = Some(filter_columns(&batch, &mask).unwrap());
        });
        eprintln!("nullable pair allocations {allocations:?}");
        let result = result.unwrap();
        assert_eq!(result, filter_record_batch(&batch, &mask).unwrap());
        assert_eq!(result.num_rows(), count / 4);
        // All allocations made by joint selection should belong to the returned batch.
        assert_eq!(
            u64::try_from(allocations.count_current).unwrap(),
            allocations.count_total,
            "{allocations:?}"
        );
        // Allow column metadata, but no second bitmap or selected row array.
        let output_bytes = 2 * 8 * u64::from(rows) / 4;
        assert!(
            allocations.bytes_total < output_bytes + 4096,
            "{allocations:?}"
        );
    }

    #[test]
    fn selected_blocks_copy_only_visible_values_at_exact_capacity() {
        let column = Arc::new(UInt64Array::from_iter_values(0..40_000)) as ArrayRef;
        let source =
            RecordBatch::try_from_iter([("left", Arc::clone(&column)), ("right", column)]).unwrap();
        let block = source.slice(37, 35_001);
        for count in [32_769, block.num_rows()] {
            let mask = BooleanArray::new(
                BooleanBuffer::collect_bool(block.num_rows(), |i| i < count),
                None,
            );
            let output = filter_pair(&block, &mask, PairOutput::Block(None)).unwrap();
            assert_eq!(output, block.slice(0, count));
            for (out, original) in output.columns().iter().zip(block.columns()) {
                let buffer = value_buffer(out.as_ref());
                assert_eq!(buffer.capacity(), count * 8);
                assert_ne!(buffer.as_ptr(), value_buffer(original.as_ref()).as_ptr());
            }
        }
    }

    fn mixed_selection(row: usize) -> bool {
        match (row / 64) % 6 {
            0 => true,
            1 => false,
            2 => row % 64 >= 40,
            3 => (11..37).contains(&(row % 64)),
            4 => row % 64 == 63,
            _ => !row.is_multiple_of(3),
        }
    }

    #[test]
    fn pair_matches_arrow_on_slices_runs_scattered_rows_and_empty_results() {
        let signed = (0..1200_i64)
            .map(|i| {
                if i % 2 == 0 {
                    i64::MIN + i
                } else {
                    i64::MAX - i
                }
            })
            .collect::<Vec<_>>();
        let values = [
            f64::from_bits(0x7ff8_0000_0000_1234),
            -0.0,
            f64::NEG_INFINITY,
            5.5,
        ];
        let input = RecordBatch::try_from_iter([
            ("signed", Arc::new(Int64Array::from(signed)) as ArrayRef),
            (
                "price",
                Arc::new(Float64Array::from_iter_values(
                    values.into_iter().cycle().take(1200),
                )) as ArrayRef,
            ),
        ])
        .unwrap();
        let mixed = BooleanBuffer::collect_bool(1200, mixed_selection);
        for len in [1023, 1024, 1025, 1087, 1088] {
            let batch = input.slice(7, len);
            for bits in [
                mixed.slice(5, len),
                BooleanBuffer::new_set(len),
                BooleanBuffer::new_unset(len),
            ] {
                let mask = BooleanArray::new(bits, None);
                let filtered = filter_columns(&batch, &mask).unwrap();
                let expected = filter_record_batch(&batch, &mask).unwrap();
                assert_eq!(filtered, expected);
                assert_eq!(
                    filtered.column(1).to_data().buffer::<u64>(0)[..filtered.num_rows()],
                    expected.column(1).to_data().buffer::<u64>(0)[..expected.num_rows()]
                );
            }
        }
    }

    #[test]
    fn scattered_copy_handles_every_hit_count_and_partial_word() {
        let a = std::array::from_fn::<_, 64, _>(|i| u64::MAX - i as u64);
        let b = a.map(|v| v.rotate_left(32));
        for len in 1..=64 {
            let mut bits = 0_u64;
            for pos in (0..64).map(|i| (i * 29 + 63) % 64).filter(|&p| p < len) {
                bits |= 1_u64 << pos;
                let mut left = vec![17];
                let mut right = vec![18];
                gather_scattered(bits, &a[..len], &b[..len], &mut left, &mut right);
                let indices = (0..len).filter(|i| bits & (1_u64 << i) != 0);
                assert_eq!(left[0], 17);
                assert_eq!(right[0], 18);
                assert!(left[1..].iter().copied().eq(indices.clone().map(|i| a[i])));
                assert!(right[1..].iter().copied().eq(indices.map(|i| b[i])));
            }
        }
    }

    #[test]
    fn strided_reservation_is_only_a_hint_when_middle_rows_change() {
        let mut values = (0..131_073).collect::<Vec<u64>>();
        let pool = FilterBuffers::default();
        values[12_344] ^= 1;
        values[131_072] ^= 1;
        prepare_strided_buffers(&pool, &values, 3, 0, 131_136);
        assert_eq!(pool.idle_bytes(), 0);
        values.pop();
        values[131_071] = 0;
        prepare_strided_buffers(&pool, &values, 3, 0, 131_072);
        assert_eq!(pool.idle_bytes(), 0);
        values[131_071] = 131_071;
        prepare_strided_buffers(&pool, &values, 3, 0, 131_072);
        assert_eq!(pool.idle_bytes(), 32_768 * 16);

        let ids: ArrayRef = Arc::new(UInt64Array::from(values.clone()));
        let batch = RecordBatch::try_from_iter([("a", Arc::clone(&ids)), ("b", ids)]).unwrap();
        let keep: BooleanArray = values.iter().map(|v| Some(v % 4 == 0)).collect();
        let actual =
            filter_masked_pair(&batch, &values, 3, 0, PairOutput::Block(Some(&pool))).unwrap();
        assert_eq!(actual, filter_record_batch(&batch, &keep).unwrap());
        assert_eq!(pool.idle_bytes(), 32_768 * 16);
    }

    #[test]
    fn released_blocks_reuse_only_unshared_output_storage() {
        let values = (0..250_048).collect::<Vec<u64>>();
        let source = RecordBatch::try_from_iter([
            (
                "sequence",
                Arc::new(UInt64Array::from(values.clone())) as ArrayRef,
            ),
            (
                "price",
                Arc::new(Float64Array::from_iter_values((0..250_048).map(f64::from))) as ArrayRef,
            ),
        ])
        .unwrap();
        let buffers = FilterBuffers::default();
        let select = |expected| {
            filter_masked_pair(
                &source,
                &values,
                3,
                expected,
                PairOutput::Block(Some(&buffers)),
            )
            .unwrap()
        };
        let first = select(0);
        let held = first.column(0).slice(1, 3);
        drop(first);
        let second = select(1);
        assert_eq!(
            held.as_primitive::<UInt64Type>().values().as_ref(),
            &[4, 8, 12]
        );
        assert_eq!(second.num_rows(), 62_512);
        drop(second);
        let mut result = None;
        let allocated = allocation_counter::measure(|| result = Some(select(2)));
        let result = result.unwrap();
        assert_eq!(
            held.as_primitive::<UInt64Type>().values().as_ref(),
            &[4, 8, 12]
        );
        let expected = BooleanArray::new(
            BooleanBuffer::collect_bool(values.len(), |i| i % 4 == 2),
            None,
        );
        assert_eq!(result, filter_record_batch(&source, &expected).unwrap());
        eprintln!("warm output allocations {allocated:?}");
        assert!(allocated.bytes_total < 4096, "{allocated:?}");
    }

    #[test]
    fn packed_words_match_scalar_selection_at_every_bit() {
        let mask = (1 << 63) | 7;
        for row in 0..64 {
            for expected in [0, 5, (1 << 63) | 3] {
                let mut input = [expected ^ (1 << 63); 64];
                input[row] = expected | (1 << 48);
                assert_eq!(pack_word(&input, mask, expected), 1 << row);
            }
        }
        let input: [u64; 64] =
            std::array::from_fn(|i| (i as u64).wrapping_mul(0xdafe_2d47_8735_52cd));
        for mask in [0, 1, 7, 0xa1, 1 << 63, u64::MAX] {
            for value in input {
                let expected = value & mask;
                let mut bits = 0;
                for (i, &v) in input.iter().enumerate() {
                    assert_eq!(pack_word(&input[..i], mask, expected), bits);
                    bits |= u64::from(v & mask == expected) << i;
                }
                assert_eq!(pack_word(&input, mask, expected), bits);
            }
        }
    }

    #[test]
    fn masked_word_comparison_checks_every_row_and_only_selected_bits() {
        let first = std::array::from_fn(|i| i as u64);
        let mut next = first.map(|v| v | (1 << 48));
        let mask = (1 << 63) | 3;
        assert!(same_masked_values(&first, &next, mask));
        for row in 0..64 {
            for bit in [1, 2, 1 << 63] {
                next[row] ^= bit;
                assert!(!same_masked_values(&first, &next, mask));
                next[row] ^= bit;
            }
        }
    }

    #[test]
    fn changing_non_matches_can_precede_a_changed_selection() {
        let mut values = (0..1087_u64).collect::<Vec<_>>();
        values[65] = 2; // The masked values change, but the second bitmap word is identical.
        values[129] = 0; // Only the third word gains a match.
        let sequence = Arc::new(UInt64Array::from(values.clone())) as ArrayRef;
        let source = RecordBatch::try_from_iter([
            ("sequence", sequence),
            (
                "row",
                Arc::new(UInt64Array::from_iter_values(0..1087)) as ArrayRef,
            ),
        ])
        .unwrap();
        let mask = values
            .iter()
            .map(|v| Some(v % 4 == 0))
            .collect::<BooleanArray>();
        let actual = filter_masked_pair(&source, &values, 3, 0, PairOutput::ShareFull).unwrap();
        assert_eq!(actual, filter_record_batch(&source, &mask).unwrap());
    }

    #[test]
    fn strided_copy_keeps_each_partial_group_without_padding() {
        let input = (0..320_u64).map(|i| u64::MAX - i).collect::<Vec<_>>();
        for stride in [2, 4, 8, 16, 32, 64] {
            for offset in 0..stride {
                for tail in 0..64 {
                    let slice = &input[3 + offset..3 + 192 + tail];
                    let expected = slice.iter().step_by(stride).copied().collect::<Vec<_>>();
                    let mut output = Vec::with_capacity(expected.len());
                    extend_strided(&mut output, slice, stride);
                    assert_eq!(output, expected);
                    assert_eq!(output.capacity(), expected.len());
                }
            }
        }
    }
}
