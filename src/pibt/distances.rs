//! Distances to each agent's goal, computed on demand ([`Distances`]): a backward
//! breadth-first search per agent that runs only until the vertex asked for is reached.
//! PIBT and `LaCAM` ask only about vertices near the agents, so on a large map most of each
//! table is never computed.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::{Cell, OnceCell, RefCell};

use crate::graph::{Graph, Predecessors, Successors, Vertex};
use crate::instance::{Agent, AgentId};

/// Marks a vertex whose distance is not known yet, or, once the search of its table is
/// exhausted, a vertex from which the goal is unreachable.
const UNKNOWN: u32 = u32::MAX;

/// The distances from every vertex to each agent's goal, filled in as they are asked for.
///
/// The tables grow behind a shared reference, so that readers such as the swap rule's
/// accessors keep `&self`: distances are [`Cell`]s, so a known one costs a plain load, and
/// only the queue of a search is behind a [`RefCell`]. No method holds that borrow across
/// a call to another, so it never fails.
#[derive(Debug)]
pub(crate) struct Distances {
    /// The in-neighbours of every vertex: the search runs along reversed edges.
    predecessors: Predecessors,
    /// One search per agent, indexed by agent.
    tables: Vec<Table>,
    /// The searches towards other vertices ([`Distances::between`]), indexed by vertex, each
    /// made when first asked for. Empty until then, since most searches need none.
    others: OnceCell<Vec<OnceCell<Table>>>,
}

/// The state of one agent's backward breadth-first search.
#[derive(Debug)]
struct Table {
    /// The distance of each vertex to the goal, indexed by vertex; [`UNKNOWN`] until the
    /// search reaches the vertex. A distance is final once set.
    distance: Vec<Cell<u32>>,
    /// The vertices reached but not expanded yet, in breadth-first order. Empty once the
    /// search has seen every vertex that reaches the goal.
    queue: RefCell<VecDeque<Vertex>>,
}

impl Table {
    /// The search towards `goal` on a graph of `vertices` vertices, not run yet.
    fn new(vertices: usize, goal: Vertex) -> Self {
        let distance = vec![Cell::new(UNKNOWN); vertices];
        distance[goal].set(0);

        Self {
            distance,
            queue: RefCell::new(VecDeque::from([goal])),
        }
    }
}

impl Distances {
    /// Empty tables for the goals of `agents` on `graph`. Costs `O(V + E)` for the
    /// in-neighbour index and `O(V)` memory per agent; the searches run later.
    pub(crate) fn new(graph: &Successors, agents: &[Agent]) -> Self {
        let predecessors = Predecessors::reverse(graph);
        let tables = agents
            .iter()
            .map(|agent| Table::new(graph.vertex_count(), agent.goal))
            .collect();

        Self {
            predecessors,
            tables,
            others: OnceCell::new(),
        }
    }

    /// The distance in edges from `vertex` to the goal of `agent`; `None` if the goal is
    /// unreachable from it. Runs the agent's search until `vertex` is reached or the search
    /// is exhausted.
    #[inline]
    pub(crate) fn get(&self, agent: AgentId, vertex: Vertex) -> Option<u32> {
        self.lookup(&self.tables[agent], vertex)
    }

    /// The distance in edges from `from` to `to`; `None` if `to` is unreachable. Keeps `O(V)`
    /// memory for each distinct `to`. Never inlined, to keep the callers that rarely need it
    /// small.
    #[inline(never)]
    pub(crate) fn between(&self, from: Vertex, to: Vertex) -> Option<u32> {
        let vertices = self.predecessors.vertex_count();
        let others = self
            .others
            .get_or_init(|| (0..vertices).map(|_| OnceCell::new()).collect());
        let table = others[to].get_or_init(|| Table::new(vertices, to));

        self.lookup(table, from)
    }

    /// The distance of `vertex` in `table`, searched for if not known yet.
    #[inline]
    fn lookup(&self, table: &Table, vertex: Vertex) -> Option<u32> {
        let known = table.distance[vertex].get();
        if known != UNKNOWN {
            return Some(known);
        }

        self.search(table, vertex)
    }

    /// Runs the search of `table` until it reaches `vertex`; `None` if it is exhausted
    /// first.
    #[cold]
    #[inline(never)]
    fn search(&self, table: &Table, vertex: Vertex) -> Option<u32> {
        let mut queue = table.queue.borrow_mut();
        while table.distance[vertex].get() == UNKNOWN {
            let next = queue.pop_front()?;
            self.expand(table, &mut queue, next);
        }

        Some(table.distance[vertex].get())
    }

    /// Each agent's distance from its start to its goal, indexed by agent; `None` if a goal
    /// is unreachable from its start.
    pub(crate) fn of_starts(&self, agents: &[Agent]) -> Option<Vec<u32>> {
        agents
            .iter()
            .enumerate()
            .map(|(id, agent)| self.get(id, agent.start))
            .collect()
    }

    /// Sets the distance of every unreached in-neighbour of `vertex` in `table` and queues
    /// it on `queue`, the table's queue.
    fn expand(&self, table: &Table, queue: &mut VecDeque<Vertex>, vertex: Vertex) {
        let next = table.distance[vertex].get() + 1;
        for &previous in self.predecessors.of(vertex) {
            if table.distance[previous].get() == UNKNOWN {
                table.distance[previous].set(next);
                queue.push_back(previous);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! The lazy tables against the eager ones.

    use super::*;

    use crate::graph::{AdjacencyList, Grid, distances_to};

    /// Every distance matches the eager search, asked in any order, on a grid with walls
    /// and on a directed graph with an unreachable part.
    #[test]
    fn matches_the_eager_tables() {
        let grid = Grid::parse(&["....", ".@@.", "...@", "@..."]);
        let directed = AdjacencyList::directed(5, &[(0, 1), (1, 2), (2, 0), (3, 2), (4, 3)]);

        check(
            &grid,
            &[Agent { start: 0, goal: 15 }, Agent { start: 3, goal: 0 }],
        );
        check(
            &directed,
            &[Agent { start: 4, goal: 0 }, Agent { start: 0, goal: 3 }],
        );
    }

    /// Asks every distance of `agents` on `graph`, from the last vertex to the first, and
    /// compares with [`distances_to`].
    fn check<G: Graph>(graph: &G, agents: &[Agent]) {
        let successors = Successors::new(graph);
        let lazy = Distances::new(&successors, agents);
        for (agent, goal) in agents.iter().map(|agent| agent.goal).enumerate() {
            let eager = distances_to(graph, goal);
            for vertex in (0..graph.vertex_count()).rev() {
                assert_eq!(
                    lazy.get(agent, vertex),
                    eager[vertex],
                    "agent {agent}, {vertex}"
                );
                assert_eq!(lazy.between(vertex, goal), eager[vertex]);
            }
        }
    }
}
