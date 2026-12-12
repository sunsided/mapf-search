//! The refinements of `LaCAM*` over `LaCAM`: the sum of loss of a step, its lower bound,
//! the rewiring of costs and parents, and the pruning against the best plan.

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;

use super::{Edge, NodeId, RESTART_ONE_IN, Search};
use crate::graph::{Graph, Vertex};

impl<G: Graph> Search<'_, G> {
    /// The sum of loss of the step from `from` to `to`: the number of agents that do not
    /// start and end it at their goal.
    pub(super) fn loss(&self, from: &[Vertex], to: &[Vertex]) -> u64 {
        let paying = self
            .instance
            .agents()
            .iter()
            .zip(from.iter().zip(to))
            .filter(|&(agent, (&from, &to))| !(from == agent.goal && to == agent.goal))
            .count();

        u64::try_from(paying).expect("the agent count fits in u64")
    }

    /// A lower bound of the sum of loss from `config` to the goals: the sum of the agents'
    /// distances. An agent that cannot reach its goal from its vertex counts as
    /// `u32::MAX`, so that such a node never beats a plan.
    pub(super) fn lower_bound(&self, config: &[Vertex]) -> u64 {
        config
            .iter()
            .enumerate()
            .map(|(agent, &vertex)| {
                u64::from(self.distances.get(agent, vertex).unwrap_or(u32::MAX))
            })
            .sum()
    }

    /// Returns `true` if `LaCAM*` restarts from the start node (id 0) instead of expanding
    /// node `id`: once a plan is known, by a chance of one in [`RESTART_ONE_IN`]. Never at
    /// the start node itself.
    pub(super) fn restarts_now(&mut self, id: NodeId) -> bool {
        self.optimize && self.goal.is_some() && id != 0 && self.random.below(RESTART_ONE_IN) == 0
    }

    /// Returns `true` if node `id` can lead to a plan cheaper than the best one, or no plan
    /// is known yet.
    pub(super) fn may_improve(&self, id: NodeId) -> bool {
        let node = &self.nodes[id];

        self.goal
            .is_none_or(|goal| node.g + node.h < self.nodes[goal].g)
    }

    /// Returns `true` if a plan is known and node `id` cannot lead to a cheaper one.
    pub(super) fn cannot_improve(&self, id: NodeId) -> bool {
        self.goal.is_some() && !self.may_improve(id)
    }

    /// Links node `from` to `to`, a known node generated from it, and rewires the costs if
    /// the link is a cheaper way to `to`. Every other link already holds its cost, since
    /// adding a node and rewiring both relax the links they touch, so otherwise there is
    /// nothing to lower.
    pub(super) fn link(&mut self, from: NodeId, to: NodeId, stack: &mut Vec<NodeId>) {
        let loss = self.loss(&self.nodes[from].config, &self.nodes[to].config);
        if !self.nodes[from].neighbors.iter().any(|edge| edge.to == to) {
            self.nodes[from].neighbors.push(Edge { to, loss });
        }

        let cost = self.nodes[from].g + loss;
        if cost < self.nodes[to].g {
            self.rewire(from, stack);
        }
    }

    /// Lowers the costs reachable from node `from` over the known successor links, with
    /// Dijkstra from `from`: each node whose cost drops gets the new parent. A node whose
    /// cost drops is pushed on `stack` again if a plan is known and the node may improve it.
    fn rewire(&mut self, from: NodeId, stack: &mut Vec<NodeId>) {
        let mut heap = BinaryHeap::from([Reverse((self.nodes[from].g, from))]);
        while let Some(Reverse((g, id))) = heap.pop() {
            if g > self.nodes[id].g {
                continue;
            }

            for index in 0..self.nodes[id].neighbors.len() {
                let Edge { to: next, loss } = self.nodes[id].neighbors[index];
                let cost = g + loss;
                if cost >= self.nodes[next].g {
                    continue;
                }

                self.nodes[next].g = cost;
                self.nodes[next].parent = Some(id);
                heap.push(Reverse((cost, next)));
                if self.goal.is_some() && self.may_improve(next) {
                    stack.push(next);
                }
            }
        }
    }
}
