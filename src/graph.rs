//! The graph agents move on: the [`Graph`] trait over dense [`Vertex`] ids, explicit
//! [`AdjacencyList`]s and 4-connected [`Grid`]s.

mod grid;

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

pub use grid::Grid;

/// A vertex id. Graphs number their vertices densely as `0..vertex_count()`.
pub type Vertex = usize;

/// A finite directed graph over vertices `0..vertex_count()`.
///
/// Agents move along edges or wait in place; waits are implicit and must not be reported
/// as self-loops. For undirected graphs, report every edge in both directions.
pub trait Graph {
    /// The number of vertices. Vertex ids are `0..vertex_count()`.
    fn vertex_count(&self) -> usize;

    /// Calls `emit` once for every out-neighbour of `vertex`.
    ///
    /// `vertex` is always below [`Graph::vertex_count`].
    fn neighbors(&self, vertex: Vertex, emit: impl FnMut(Vertex));

    /// Returns `true` only if every edge has its reverse, so that the in-neighbours of a
    /// vertex are its out-neighbours. Solvers then skip building an in-neighbour index, and
    /// `LaCAM*` links its nodes both ways without checking the edges.
    ///
    /// The default is `false`, which is always safe. Return `true` only for a graph that is
    /// undirected by construction, such as [`Grid`]: a wrong `true` gives wrong distances.
    fn is_undirected(&self) -> bool {
        false
    }
}

/// The direction an agent faces on an [`OrientedGraph`], below
/// [`OrientedGraph::heading_count`].
pub type Heading = usize;

/// A [`Graph`] on which agents face a heading and only move forward, for solvers that model
/// turning in place as taking time ([`pibt_turns`](crate::pibt_turns())).
///
/// Each step an agent either moves to [`OrientedGraph::forward`] of its vertex and heading,
/// keeping the heading, or turns in place to one of [`OrientedGraph::turns`], or waits.
/// The out-neighbours of a vertex in [`Graph::neighbors`] must be exactly the vertices
/// some heading moves forward to, so that a vertex path alone still describes where an
/// agent is; a turn is a wait in it.
pub trait OrientedGraph: Graph {
    /// The number of headings. Headings are `0..heading_count()`, the same at every vertex.
    fn heading_count(&self) -> usize;

    /// The vertex an agent at `vertex` facing `heading` reaches by moving forward, or
    /// `None` if there is no edge that way.
    fn forward(&self, vertex: Vertex, heading: Heading) -> Option<Vertex>;

    /// Calls `emit` once for every heading one turn away from `heading`. Turning must be
    /// able to reach every heading from every other.
    fn turns(&self, heading: Heading, emit: impl FnMut(Heading));
}

/// A graph stored as one list of out-neighbours per vertex.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AdjacencyList {
    /// `adjacency[v]` lists the out-neighbours of `v`. Every entry is below
    /// `adjacency.len()`.
    adjacency: Vec<Vec<Vertex>>,
}

impl AdjacencyList {
    /// Creates a graph with `vertex_count` vertices and the given directed edges.
    ///
    /// # Panics
    ///
    /// Panics if an edge names a vertex at or above `vertex_count`.
    #[must_use]
    pub fn directed(vertex_count: usize, edges: &[(Vertex, Vertex)]) -> Self {
        let mut adjacency = vec![Vec::new(); vertex_count];
        for &(from, to) in edges {
            assert!(
                from < vertex_count && to < vertex_count,
                "edge ({from}, {to}) names a vertex outside 0..{vertex_count}"
            );
            adjacency[from].push(to);
        }

        Self { adjacency }
    }

    /// Creates a graph with `vertex_count` vertices where every edge goes both ways.
    ///
    /// # Panics
    ///
    /// Panics if an edge names a vertex at or above `vertex_count`.
    #[must_use]
    pub fn undirected(vertex_count: usize, edges: &[(Vertex, Vertex)]) -> Self {
        let both: Vec<_> = edges.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).collect();

        Self::directed(vertex_count, &both)
    }
}

/// A shared reference to a graph is the same graph, so sub-instances can borrow it.
impl<G: Graph + ?Sized> Graph for &G {
    fn vertex_count(&self) -> usize {
        (**self).vertex_count()
    }

    fn neighbors(&self, vertex: Vertex, emit: impl FnMut(Vertex)) {
        (**self).neighbors(vertex, emit);
    }

    fn is_undirected(&self) -> bool {
        (**self).is_undirected()
    }
}

impl Graph for AdjacencyList {
    fn vertex_count(&self) -> usize {
        self.adjacency.len()
    }

    fn neighbors(&self, vertex: Vertex, emit: impl FnMut(Vertex)) {
        self.adjacency[vertex].iter().copied().for_each(emit);
    }
}

/// Exact distances, in edges, from every vertex to `target`; `None` where `target` is
/// unreachable.
///
/// Breadth-first search backwards along reversed edges. Costs `O(V + E)` time and memory.
/// For many targets on one graph, build [`Predecessors`] once instead.
pub(crate) fn distances_to<G: Graph + ?Sized>(graph: &G, target: Vertex) -> Vec<Option<u32>> {
    Predecessors::new(graph).distances_to(target)
}

/// The out-neighbours of every vertex, in compressed form: one list of all of them,
/// grouped by vertex, and the start of each vertex's group. Each group keeps the order of
/// [`Graph::neighbors`].
///
/// A [`Graph`] itself, for solvers that walk the edges often: listing the neighbours of a
/// vertex costs one slice, without the work a graph such as [`Grid`] does per call.
#[derive(Debug)]
pub(crate) struct Successors {
    /// The start of each vertex's out-neighbours in [`Successors::targets`], indexed by
    /// vertex, and the total count at the end. Never empty, ascending.
    offsets: Vec<usize>,
    /// The out-neighbours of all vertices, those of vertex 0 first.
    targets: Vec<Vertex>,
    /// [`Graph::is_undirected`] of the graph the index was built from.
    undirected: bool,
}

impl Successors {
    /// The out-neighbours of every vertex of `graph`. Costs `O(V + E)` time and memory.
    pub(crate) fn new<G: Graph + ?Sized>(graph: &G) -> Self {
        let count = graph.vertex_count();
        let mut offsets = Vec::with_capacity(count + 1);
        let mut targets = Vec::new();
        offsets.push(0);
        for from in 0..count {
            graph.neighbors(from, |to| targets.push(to));
            offsets.push(targets.len());
        }

        Self {
            offsets,
            targets,
            undirected: graph.is_undirected(),
        }
    }

    /// The out-neighbours of `vertex`, in the order of [`Graph::neighbors`].
    pub(crate) fn of(&self, vertex: Vertex) -> &[Vertex] {
        &self.targets[self.offsets[vertex]..self.offsets[vertex + 1]]
    }

    /// Returns `true` if every edge has its reverse. Costs `O(E * d)` for the largest
    /// out-degree `d`.
    pub(crate) fn is_symmetric(&self) -> bool {
        (0..self.vertex_count())
            .all(|from| self.of(from).iter().all(|&to| self.of(to).contains(&from)))
    }
}

impl Graph for Successors {
    fn vertex_count(&self) -> usize {
        self.offsets.len() - 1
    }

    fn neighbors(&self, vertex: Vertex, mut emit: impl FnMut(Vertex)) {
        for &next in self.of(vertex) {
            emit(next);
        }
    }

    fn is_undirected(&self) -> bool {
        self.undirected
    }
}

/// The in-neighbours of every vertex, in compressed form: one list of all of them, grouped
/// by vertex, and the start of each vertex's group. Two allocations for the whole graph.
#[derive(Debug)]
pub(crate) struct Predecessors {
    /// The start of each vertex's in-neighbours in [`Predecessors::sources`], indexed by
    /// vertex, and the total count at the end. Never empty, ascending.
    offsets: Vec<usize>,
    /// The in-neighbours of all vertices, those of vertex 0 first.
    sources: Vec<Vertex>,
}

impl Predecessors {
    /// The in-neighbours of every vertex of `graph`, each list ascending. Costs `O(V + E)`
    /// time and memory.
    ///
    /// Lists every edge of `graph` twice. To reverse a [`Successors`] index, use
    /// [`Predecessors::reverse`].
    pub(crate) fn new<G: Graph + ?Sized>(graph: &G) -> Self {
        let count = graph.vertex_count();
        let mut offsets = vec![0; count + 1];
        for from in 0..count {
            graph.neighbors(from, |to| offsets[to + 1] += 1);
        }

        for vertex in 0..count {
            offsets[vertex + 1] += offsets[vertex];
        }

        let mut next = offsets.clone();
        let mut sources = vec![0; offsets[count]];
        for from in 0..count {
            graph.neighbors(from, |to| {
                sources[next[to]] = from;
                next[to] += 1;
            });
        }

        Self { offsets, sources }
    }

    /// The in-neighbours of every vertex of the graph `graph` indexes, as [`Self::new`]
    /// gives them. On an undirected graph ([`Graph::is_undirected`]) they are the
    /// out-neighbours: a copy and one short sort per vertex replace the scattered writes of
    /// the transpose.
    pub(crate) fn reverse(graph: &Successors) -> Self {
        if !graph.is_undirected() {
            return Self::new(graph);
        }

        let offsets = graph.offsets.clone();
        let mut sources = graph.targets.clone();
        for window in offsets.windows(2) {
            sources[window[0]..window[1]].sort_unstable();
        }

        Self { offsets, sources }
    }

    /// The number of vertices.
    pub(crate) fn vertex_count(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The in-neighbours of `vertex`.
    pub(crate) fn of(&self, vertex: Vertex) -> &[Vertex] {
        &self.sources[self.offsets[vertex]..self.offsets[vertex + 1]]
    }

    /// Exact distances, in edges, from every vertex to `target`; `None` where `target` is
    /// unreachable. Breadth-first search backwards; costs `O(V + E)` time.
    pub(crate) fn distances_to(&self, target: Vertex) -> Vec<Option<u32>> {
        let mut distance = vec![None; self.vertex_count()];
        let mut queue = VecDeque::from([target]);
        distance[target] = Some(0);

        while let Some(vertex) = queue.pop_front() {
            let next = distance[vertex].map(|d: u32| d + 1);
            for &previous in self.of(vertex) {
                if distance[previous].is_none() {
                    distance[previous] = next;
                    queue.push_back(previous);
                }
            }
        }

        distance
    }
}

#[cfg(test)]
mod tests {
    //! The compact edge indices.

    use super::*;

    /// The symmetry test that lets `LaCAM*` link nodes both ways: true for a grid and an
    /// undirected list, false once one edge lacks its reverse.
    #[test]
    fn symmetry_needs_every_reverse_edge() {
        let edges = [(0, 1), (1, 2), (2, 0)];

        assert!(Successors::new(&Grid::parse(&["..", ".@"])).is_symmetric());
        assert!(Successors::new(&AdjacencyList::undirected(3, &edges)).is_symmetric());
        assert!(!Successors::new(&AdjacencyList::directed(3, &edges)).is_symmetric());
    }

    /// On a grid, which reports itself undirected, the in-neighbour index made by copying
    /// the out-neighbours is the same as the one made by transposing them.
    #[test]
    fn reversing_an_undirected_graph_matches_the_transpose() {
        let grid = Grid::parse(&["....", ".@@.", "...@"]);
        let successors = Successors::new(&grid);
        let copied = Predecessors::reverse(&successors);
        let transposed = Predecessors::new(&grid);

        assert!(grid.is_undirected() && successors.is_undirected());
        assert!(!AdjacencyList::undirected(2, &[(0, 1)]).is_undirected());
        assert_eq!(copied.offsets, transposed.offsets);
        assert_eq!(copied.sources, transposed.sources);
    }

    /// An undirected graph whose out-neighbour lists are in no particular order.
    struct Unsorted(AdjacencyList);

    impl Graph for Unsorted {
        fn vertex_count(&self) -> usize {
            self.0.vertex_count()
        }

        fn neighbors(&self, vertex: Vertex, emit: impl FnMut(Vertex)) {
            self.0.neighbors(vertex, emit);
        }

        fn is_undirected(&self) -> bool {
            true
        }
    }

    /// The copy matches the transpose also when the lists are not sorted: each vertex keeps
    /// its own list, which on an undirected graph holds its in-neighbours.
    #[test]
    fn reversing_unsorted_lists_matches_the_transpose() {
        let edges = [(1, 0), (3, 0), (2, 0), (2, 1), (3, 1)];
        let graph = Unsorted(AdjacencyList::undirected(4, &edges));
        let copied = Predecessors::reverse(&Successors::new(&graph));
        let transposed = Predecessors::new(&graph);

        assert_eq!(copied.offsets, transposed.offsets);
        assert_eq!(copied.sources, transposed.sources);
    }
}
