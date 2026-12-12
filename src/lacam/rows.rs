//! Storage for many rows of the same width ([`Rows`]).

use alloc::vec::Vec;

/// About how many items a chunk holds. Small enough that an allocator serves a chunk from
/// memory it already has, instead of a fresh mapping from the system for each search.
const CHUNK_ITEMS: usize = 512;

/// Rows of items, numbered from 0 in the order they were added, in chunks of many rows.
///
/// One allocation per row would take long to free. One `Vec` for all would copy every row
/// each time it grows, in the middle of a search with a time budget. A chunk never moves.
#[derive(Debug)]
pub(super) struct Rows<T> {
    /// The number of items in a row.
    width: usize,
    /// A chunk holds 2 to the power of this many rows.
    shift: u32,
    /// The rows one after the other. Every chunk but the last is full.
    chunks: Vec<Vec<T>>,
    /// The number of rows.
    len: usize,
}

impl<T: Copy> Rows<T> {
    /// No rows, for rows of `width` items.
    pub(super) fn new(width: usize) -> Self {
        Self {
            width,
            shift: (CHUNK_ITEMS / width.max(1)).max(1).ilog2(),
            chunks: Vec::new(),
            len: 0,
        }
    }

    /// The number of rows.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Adds `row` and returns its number.
    pub(super) fn push(&mut self, row: &[T]) -> usize {
        debug_assert_eq!(row.len(), self.width, "every row has the same width");
        let id = self.len;
        self.len += 1;
        if id >> self.shift == self.chunks.len() {
            self.chunks
                .push(Vec::with_capacity(self.width << self.shift));
        }

        self.chunks[id >> self.shift].extend_from_slice(row);

        id
    }

    /// Row `id`.
    pub(super) fn get(&self, id: usize) -> &[T] {
        let start = self.start(id);

        &self.chunks[id >> self.shift][start..start + self.width]
    }

    /// Row `id`, to change it.
    pub(super) fn get_mut(&mut self, id: usize) -> &mut [T] {
        let start = self.start(id);

        &mut self.chunks[id >> self.shift][start..start + self.width]
    }

    /// Where row `id` starts in its chunk.
    fn start(&self, id: usize) -> usize {
        (id & ((1 << self.shift) - 1)) * self.width
    }
}

#[cfg(test)]
mod tests {
    //! Rows over several chunks.

    use super::*;

    use alloc::vec;

    /// Every row keeps its number and content across chunks, for rows without items, rows
    /// that do not divide a chunk and rows wider than a chunk.
    #[test]
    fn keeps_rows_across_chunks() {
        for width in [0, 1, 3, CHUNK_ITEMS + 1] {
            let mut rows = Rows::new(width);
            let count = 2 * CHUNK_ITEMS / width.max(1) + 3;
            for id in 0..count {
                assert_eq!(rows.push(&vec![id; width]), id);
            }

            assert_eq!(rows.len(), count);
            rows.get_mut(1).fill(7);
            for id in 0..count {
                let item = if id == 1 { 7 } else { id };
                assert_eq!(rows.get(id), vec![item; width]);
            }
        }
    }
}
