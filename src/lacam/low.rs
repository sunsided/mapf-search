//! The low level of `LaCAM`: sets of fixed moves ([`Low`]) and the queues of them that the
//! high-level nodes hold ([`Queue`]), stored together ([`LowLevel`]).

use alloc::vec::Vec;

use super::rows::Rows;
use crate::graph::Vertex;
use crate::instance::AgentId;
use crate::pibt::generator::Fixed;

/// The index of a low-level node in [`LowLevel`]. Stays valid until the search ends.
pub(super) type LowId = usize;

/// The end of a queue.
const END: LowId = LowId::MAX;

/// A low-level node: the fixed moves of the first [`Low::depth`] agents of the order.
#[derive(Debug, Clone, Copy)]
struct Low {
    /// How many agents have a fixed move.
    depth: usize,
    /// Where the last of these agents moves. Not used at depth 0.
    vertex: Vertex,
    /// The low-level node with the moves fixed before the last one. Not used at depth 0.
    previous: LowId,
    /// The next node in the same queue, or [`END`].
    next: LowId,
}

/// The low-level nodes of one high-level node that are not expanded yet, oldest first.
#[derive(Debug)]
pub(super) struct Queue {
    /// The oldest one, or [`END`] if the queue is empty.
    first: LowId,
    /// The newest one. Not used if the queue is empty.
    last: LowId,
}

impl Queue {
    /// Returns `true` if every low-level node was expanded.
    pub(super) fn is_empty(&self) -> bool {
        self.first == END
    }
}

/// The low-level nodes of all high-level nodes, also the expanded ones.
#[derive(Debug)]
pub(super) struct LowLevel {
    /// Every low-level node, one per row, indexed by [`LowId`].
    nodes: Rows<Low>,
}

impl LowLevel {
    /// No low-level nodes.
    pub(super) fn new() -> Self {
        Self {
            nodes: Rows::new(1),
        }
    }

    /// The queue of a new high-level node: only the root, which fixes no move.
    pub(super) fn root(&mut self) -> Queue {
        let mut queue = Queue {
            first: END,
            last: END,
        };
        self.push(&mut queue, 0, 0, 0);

        queue
    }

    /// Queues the child of `parent` that also fixes the move of the next agent to `vertex`.
    pub(super) fn push_child(&mut self, queue: &mut Queue, parent: LowId, vertex: Vertex) {
        self.push(queue, self.depth(parent) + 1, vertex, parent);
    }

    /// Takes the oldest low-level node off `queue`.
    pub(super) fn pop(&self, queue: &mut Queue) -> Option<LowId> {
        if queue.is_empty() {
            return None;
        }

        let id = queue.first;
        queue.first = self.node(id).next;

        Some(id)
    }

    /// How many agents have a fixed move at node `id`.
    pub(super) fn depth(&self, id: LowId) -> usize {
        self.node(id).depth
    }

    /// The low-level node `id`.
    fn node(&self, id: LowId) -> &Low {
        &self.nodes.get(id)[0]
    }

    /// Fills `out` with the moves fixed at node `id` for the agents in `order`, the last one
    /// first.
    pub(super) fn fixed_moves(&self, id: LowId, order: &[AgentId], out: &mut Vec<Fixed>) {
        out.clear();
        let mut node = self.node(id);
        while let Some(last) = node.depth.checked_sub(1) {
            out.push((order[last], node.vertex));
            node = self.node(node.previous);
        }
    }

    /// Adds a low-level node at the end of `queue`.
    fn push(&mut self, queue: &mut Queue, depth: usize, vertex: Vertex, previous: LowId) {
        let id = self.nodes.push(&[Low {
            depth,
            vertex,
            previous,
            next: END,
        }]);
        if queue.is_empty() {
            queue.first = id;
        } else {
            self.nodes.get_mut(queue.last)[0].next = id;
        }

        queue.last = id;
    }
}

#[cfg(test)]
mod tests {
    //! Queues that share their storage.

    use super::*;

    /// The moves of the next low-level node of `queue`, for agents in the order 1, 0.
    fn pop(low: &LowLevel, queue: &mut Queue) -> Option<Vec<Fixed>> {
        let mut moves = Vec::new();
        low.fixed_moves(low.pop(queue)?, &[1, 0], &mut moves);

        Some(moves)
    }

    /// Two queues filled in turns give back their own nodes, oldest first, also after one of
    /// them ran empty.
    #[test]
    fn queues_stay_apart() {
        let mut low = LowLevel::new();
        let (mut a, mut b) = (low.root(), low.root());
        let root = low.pop(&mut a).expect("the root is queued");
        assert!(a.is_empty());

        low.push_child(&mut a, root, 5);
        low.push_child(&mut b, root, 6);
        low.push_child(&mut a, root, 7);
        let first = a.first;
        low.push_child(&mut a, first, 8);

        assert_eq!(pop(&low, &mut a), Some(Vec::from([(1, 5)])));
        assert_eq!(pop(&low, &mut a), Some(Vec::from([(1, 7)])));
        assert_eq!(pop(&low, &mut a), Some(Vec::from([(0, 8), (1, 5)])));
        assert_eq!(pop(&low, &mut a), None);
        assert_eq!(pop(&low, &mut b), Some(Vec::new()));
        assert_eq!(pop(&low, &mut b), Some(Vec::from([(1, 6)])));
    }
}
