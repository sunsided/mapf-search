//! The configurations `LaCAM` has seen ([`Configs`]), with a hash index to find the node of
//! a configuration.

use alloc::vec;
use alloc::vec::Vec;

use super::NodeId;
use super::rows::Rows;
use crate::graph::Vertex;

/// The number of index slots at the start; a power of two.
const FIRST_SLOTS: usize = 64;

/// Distinct configurations, numbered from 0 in the order they were added.
#[derive(Debug)]
pub(super) struct Configs {
    /// The configurations, each indexed by agent.
    rows: Rows<Vertex>,
    /// Open-addressing hash table with linear probing: the hash and the id of each
    /// configuration. The length is a power of two and at least twice the number of
    /// configurations.
    slots: Vec<Option<(u64, NodeId)>>,
}

impl Configs {
    /// No configurations, for `agents` agents.
    pub(super) fn new(agents: usize) -> Self {
        Self {
            rows: Rows::new(agents),
            slots: vec![None; FIRST_SLOTS],
        }
    }

    /// The configuration `id`, indexed by agent.
    pub(super) fn get(&self, id: NodeId) -> &[Vertex] {
        self.rows.get(id)
    }

    /// The id of `config`, or `None` if it was not added.
    pub(super) fn find(&self, config: &[Vertex]) -> Option<NodeId> {
        let hash = hash(config);
        let mut slot = self.home(hash);
        while let Some((other, id)) = self.slots[slot] {
            if other == hash && self.get(id) == config {
                return Some(id);
            }

            slot = self.after(slot);
        }

        None
    }

    /// Adds `config`, which must not be there yet, and returns its id.
    pub(super) fn add(&mut self, config: &[Vertex]) -> NodeId {
        debug_assert!(self.find(config).is_none(), "the configuration is new");
        let id = self.rows.push(config);
        if self.rows.len() * 2 > self.slots.len() {
            self.grow();
        }

        self.insert(hash(config), id);

        id
    }

    /// Doubles the index.
    fn grow(&mut self) {
        let empty = vec![None; self.slots.len() * 2];
        let old = core::mem::replace(&mut self.slots, empty);
        for (hash, id) in old.into_iter().flatten() {
            self.insert(hash, id);
        }
    }

    /// Puts configuration `id` into the first free slot for `hash`. At least half of the
    /// slots are free, so there is one.
    fn insert(&mut self, hash: u64, id: NodeId) {
        let mut slot = self.home(hash);
        while self.slots[slot].is_some() {
            slot = self.after(slot);
        }

        self.slots[slot] = Some((hash, id));
    }

    /// The slot where the search for `hash` starts: its top bits, which the multiplication
    /// in [`hash`] mixes best.
    fn home(&self, hash: u64) -> usize {
        let slot = hash >> (u64::BITS - self.slots.len().trailing_zeros());

        usize::try_from(slot).expect("the slot is below the number of slots")
    }

    /// The slot after `slot`, around the end.
    fn after(&self, slot: usize) -> usize {
        (slot + 1) & (self.slots.len() - 1)
    }
}

/// The hash of a configuration: multiply and rotate per vertex, as in `rustc-hash`. Plain
/// vertex ids are no attack surface, so it needs no seed.
fn hash(config: &[Vertex]) -> u64 {
    config.iter().fold(0, |hash: u64, &vertex| {
        let vertex = u64::try_from(vertex).expect("usize fits in u64");

        (hash.rotate_left(5) ^ vertex).wrapping_mul(0x517C_C1B7_2722_0A95)
    })
}

#[cfg(test)]
mod tests {
    //! The index over many configurations.

    use super::*;

    /// Every configuration is found under its id after the index has grown many times, and
    /// one that was not added is not found.
    #[test]
    fn finds_every_configuration() {
        let mut configs = Configs::new(2);
        for id in 0..10_000 {
            let config = [id % 100, id / 100];
            assert_eq!(configs.find(&config), None);
            assert_eq!(configs.add(&config), id);
        }

        for id in 0..10_000 {
            let config = [id % 100, id / 100];
            assert_eq!(configs.get(id), config);
            assert_eq!(configs.find(&config), Some(id));
        }

        assert_eq!(configs.find(&[100, 0]), None);
    }
}
