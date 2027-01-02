//! Reuse exact-size Arrow allocations within one streaming job or batch plan.

use std::sync::{Arc, Weak};

use datafusion::arrow::{
    buffer::Buffer,
    datatypes::{ArrowNativeType, ToByteSlice},
};
use parking_lot::Mutex;
use tokio_util::bytes::Bytes;

// At most two columns per lane in one four-lane group.
const SLOTS: usize = 8;
const MAX_WORDS: usize = 65_536;
type FreeList<T> = Mutex<Vec<Vec<T>>>;

pub(crate) type FilterBuffers = OutputBuffers<u64, SLOTS>;
/// At most 128 MiB of empty capacity per plan, shared across concurrent runs.
pub(crate) type WindowBuffers = OutputBuffers<f64, 256>;

#[derive(Clone, Debug, Default)]
pub(crate) struct OutputBuffers<T, const LIMIT: usize>(Arc<FreeList<T>>);

impl FilterBuffers {
    pub(crate) const MAX_BYTES: usize = SLOTS * MAX_WORDS * size_of::<u64>();

    // Reserve uninitialized capacity on the submitting thread when earlier
    // outputs are still held. Never evict recycled buffers for an estimate.
    pub(crate) fn prepare_pairs(&self, counts: impl IntoIterator<Item = usize>) {
        let mut free = self.0.lock();
        if !free.is_empty() {
            return;
        }
        for count in counts.into_iter().take(SLOTS / 2).filter(|&n| eligible(n)) {
            free.push(Vec::with_capacity(count));
            free.push(Vec::with_capacity(count));
        }
    }
}

impl<T: ArrowNativeType, const LIMIT: usize> OutputBuffers<T, LIMIT> {
    pub(crate) fn take(&self, count: usize) -> Vec<T> {
        if eligible(count) {
            let mut free = self.0.lock();
            if let Some(index) = free.iter().position(|v| v.capacity() == count) {
                return free.swap_remove(index);
            }
        }
        Vec::with_capacity(count)
    }

    pub(crate) fn publish(&self, words: Vec<T>) -> Buffer {
        if !eligible(words.len()) || words.len() != words.capacity() {
            return Buffer::from_vec(words);
        }
        Buffer::from(Bytes::from_owner(Output::<T, LIMIT> {
            words,
            free: Arc::downgrade(&self.0),
        }))
    }
}

// Avoid a shared lock and owner metadata for small or sparse results.
fn eligible(words: usize) -> bool {
    (16_384..=MAX_WORDS).contains(&words)
}

// Only the last Arrow reference, including slices exported to Python, can
// drop the owner. A held output must never extend the lifetime of the pool.
struct Output<T, const LIMIT: usize> {
    words: Vec<T>,
    free: Weak<FreeList<T>>,
}

impl<T: ArrowNativeType, const LIMIT: usize> AsRef<[u8]> for Output<T, LIMIT> {
    fn as_ref(&self) -> &[u8] {
        self.words.as_slice().to_byte_slice()
    }
}

impl<T, const LIMIT: usize> Drop for Output<T, LIMIT> {
    fn drop(&mut self) {
        let Some(free) = self.free.upgrade() else {
            return;
        };
        self.words.clear();
        let mut slots = free.lock();
        if slots.len() == LIMIT {
            // Evict a stale size without deallocating under the lock.
            std::mem::swap(&mut slots[0], &mut self.words);
            slots.rotate_left(1);
        } else {
            slots.push(std::mem::take(&mut self.words));
        }
    }
}

#[cfg(test)]
impl<T, const LIMIT: usize> OutputBuffers<T, LIMIT> {
    pub(crate) fn idle_bytes(&self) -> usize {
        self.0
            .lock()
            .iter()
            .map(|v| v.capacity() * size_of::<T>())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_pairs_are_bounded_and_never_reclaim_a_live_column() {
        let pool = FilterBuffers::default();
        let count = MAX_WORDS / 2;
        pool.prepare_pairs([count, MAX_WORDS, 8, MAX_WORDS + 1]);
        assert_eq!(pool.idle_bytes(), 2 * (count + MAX_WORDS) * 8);
        let mut first = pool.take(count);
        first.resize(count, 1);
        let held = pool.publish(first);
        pool.prepare_pairs([MAX_WORDS; 8]);
        assert_eq!(pool.idle_bytes(), (count + 2 * MAX_WORDS) * 8);
        let second = pool.take(count);
        assert_ne!(second.as_ptr().cast::<u8>(), held.as_ptr());
        assert!(held.typed_data::<u64>().iter().all(|&word| word == 1));

        let empty = FilterBuffers::default();
        empty.prepare_pairs([MAX_WORDS; 8]);
        assert_eq!(empty.idle_bytes(), FilterBuffers::MAX_BYTES);
    }

    #[test]
    fn only_the_last_reader_can_return_a_vector_to_its_job() {
        let pool = FilterBuffers::default();
        let other = FilterBuffers::default();
        let full = pool.publish(vec![42; MAX_WORDS]);
        let pointer = full.as_ptr();
        let slice = full.slice_with_length(8, 8);
        drop(full);
        assert_eq!(pool.idle_bytes(), 0);
        assert_eq!(slice.typed_data::<u64>(), &[42]);

        std::thread::spawn(move || drop(slice)).join().unwrap();
        assert_eq!(pool.idle_bytes(), MAX_WORDS * 8);
        assert_eq!(other.idle_bytes(), 0);
        let smaller = pool.take(MAX_WORDS - 1);
        assert_eq!(smaller.capacity(), MAX_WORDS - 1);
        assert_eq!(pool.idle_bytes(), MAX_WORDS * 8);
        let recycled = pool.take(MAX_WORDS);
        assert_eq!(recycled.as_ptr().cast::<u8>(), pointer);
        assert!(recycled.is_empty());
        assert_eq!(pool.idle_bytes(), 0);
    }

    #[test]
    fn idle_storage_is_bounded_even_when_many_outputs_are_held() {
        let pool = FilterBuffers::default();
        drop(pool.publish(vec![0; 16_383]));
        drop(pool.publish(vec![0; MAX_WORDS + 1]));
        let mut excess = Vec::with_capacity(MAX_WORDS);
        excess.resize(MAX_WORDS - 1, 0);
        drop(pool.publish(excess));
        assert_eq!(pool.idle_bytes(), 0);

        let results = (0..SLOTS + 2)
            .map(|_| pool.publish(vec![0; MAX_WORDS]))
            .collect::<Vec<_>>();
        assert_eq!(pool.idle_bytes(), 0);
        drop(results);
        assert_eq!(pool.idle_bytes(), FilterBuffers::MAX_BYTES);
        drop(pool.publish(vec![0; MAX_WORDS - 1]));
        assert_eq!(pool.idle_bytes(), FilterBuffers::MAX_BYTES - 8);

        let held = pool.publish(vec![17; MAX_WORDS]);
        let weak = Arc::downgrade(&pool.0);
        drop(pool);
        assert!(weak.upgrade().is_none());
        assert_eq!(held.typed_data::<u64>()[MAX_WORDS - 1], 17);
    }
}
