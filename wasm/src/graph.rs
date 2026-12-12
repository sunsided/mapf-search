//! The graphs JavaScript can pass: [`GraphInput`], its JSON form, and [`AnyGraph`], the
//! checked graph that the solvers run on.

use mapf_search::{AdjacencyList, Graph, Grid, Heading, OrientedGraph, Vertex};
use serde::{Deserialize, Serialize};

/// The JSON form of a graph. Not checked yet.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
pub enum GraphInput {
    /// A 4-connected grid.
    Grid {
        /// The rows from top to bottom: `.` is free, `@` is blocked.
        rows: Vec<String>,
    },
    /// Explicit edges.
    #[serde(rename_all = "camelCase")]
    Edges {
        /// The number of vertices.
        vertex_count: usize,
        /// The edges `[from, to]`.
        edges: Vec<(Vertex, Vertex)>,
        /// `false` if every edge goes both ways.
        directed: bool,
    },
    /// A graph on which agents face a heading and only move forward.
    Oriented {
        /// `forward[vertex][heading]` is the vertex one step ahead, if there is one.
        forward: Vec<Vec<Option<Vertex>>>,
        /// `turns[heading]` lists the headings one turn away.
        turns: Vec<Vec<Heading>>,
    },
}

/// A checked graph of any kind.
///
/// One type for all kinds keeps the binary small: every solver is compiled once.
#[derive(Debug, Clone)]
pub enum AnyGraph {
    /// From [`GraphInput::Grid`].
    Grid(Grid),
    /// From [`GraphInput::Edges`].
    Edges(AdjacencyList),
    /// From [`GraphInput::Oriented`].
    Oriented(Oriented),
}

/// The tables of a [`GraphInput::Oriented`]. Every entry is in range.
#[derive(Debug, Clone)]
pub struct Oriented {
    /// The vertex ahead, indexed by vertex, then heading.
    forward: Vec<Vec<Option<Vertex>>>,
    /// The headings one turn away, indexed by heading.
    turns: Vec<Vec<Heading>>,
}

impl TryFrom<GraphInput> for AnyGraph {
    type Error = String;

    fn try_from(input: GraphInput) -> Result<Self, String> {
        match input {
            GraphInput::Grid { rows } => grid(&rows).map(Self::Grid),
            GraphInput::Edges {
                vertex_count,
                edges,
                directed,
            } => adjacency(vertex_count, &edges, directed).map(Self::Edges),
            GraphInput::Oriented { forward, turns } => oriented(forward, turns).map(Self::Oriented),
        }
    }
}

/// The JSON form of `grid`.
#[must_use]
pub fn grid_output(grid: &Grid) -> GraphInput {
    let row = |y| {
        (0..grid.width())
            .map(|x| {
                if grid.is_blocked(grid.vertex(x, y)) {
                    '@'
                } else {
                    '.'
                }
            })
            .collect()
    };

    GraphInput::Grid {
        rows: (0..grid.height()).map(row).collect(),
    }
}

/// Checks `rows` and parses them.
fn grid(rows: &[String]) -> Result<Grid, String> {
    let width = rows.first().map_or(0, String::len);
    if width == 0 {
        return Err("a grid needs at least one cell".into());
    }

    for (y, row) in rows.iter().enumerate() {
        if let Some(cell) = row.chars().find(|cell| !matches!(cell, '.' | '@')) {
            return Err(format!(
                "grid row {y} has the unknown cell {cell:?}; use '.' and '@'"
            ));
        }

        if row.len() != width {
            return Err(format!(
                "grid row {y} has {} cells, expected {width}",
                row.len()
            ));
        }
    }

    let rows: Vec<&str> = rows.iter().map(String::as_str).collect();

    Ok(Grid::parse(&rows))
}

/// Checks `edges` and builds their graph.
fn adjacency(
    count: usize,
    edges: &[(Vertex, Vertex)],
    directed: bool,
) -> Result<AdjacencyList, String> {
    for &(from, to) in edges {
        check_edge(from, to, count)?;
    }

    Ok(if directed {
        AdjacencyList::directed(count, edges)
    } else {
        AdjacencyList::undirected(count, edges)
    })
}

/// Fails if the edge leaves the graph or is a self-loop: waits are implicit.
fn check_edge(from: Vertex, to: Vertex, count: usize) -> Result<(), String> {
    if from >= count || to >= count {
        return Err(format!(
            "edge [{from}, {to}] names a vertex outside 0..{count}"
        ));
    }

    if from == to {
        return Err(format!(
            "edge [{from}, {to}] is a self-loop; agents can always wait without one"
        ));
    }

    Ok(())
}

/// Checks the tables of an oriented graph.
fn oriented(
    forward: Vec<Vec<Option<Vertex>>>,
    turns: Vec<Vec<Heading>>,
) -> Result<Oriented, String> {
    let headings = turns.len();
    if headings == 0 {
        return Err("turns needs at least one heading".to_owned());
    }

    for (vertex, row) in forward.iter().enumerate() {
        if row.len() != headings {
            return Err(format!(
                "forward[{vertex}] has {} headings, turns has {headings}",
                row.len()
            ));
        }

        for &next in row.iter().flatten() {
            check_edge(vertex, next, forward.len())?;
        }
    }

    if let Some(&heading) = turns.iter().flatten().find(|&&to| to >= headings) {
        return Err(format!(
            "turns names heading {heading} outside 0..{headings}"
        ));
    }

    if let Some(from) = (0..headings).find(|&from| !reaches_all(&turns, from)) {
        return Err(format!(
            "turning from heading {from} cannot reach every heading"
        ));
    }

    Ok(Oriented { forward, turns })
}

/// Returns `true` if turning from heading `from` can reach every heading.
fn reaches_all(turns: &[Vec<Heading>], from: Heading) -> bool {
    let mut seen = vec![false; turns.len()];
    let mut open = vec![from];
    seen[from] = true;
    while let Some(heading) = open.pop() {
        for &next in &turns[heading] {
            if !seen[next] {
                seen[next] = true;
                open.push(next);
            }
        }
    }

    seen.into_iter().all(|seen| seen)
}

impl Graph for AnyGraph {
    fn vertex_count(&self) -> usize {
        match self {
            Self::Grid(grid) => grid.vertex_count(),
            Self::Edges(list) => list.vertex_count(),
            Self::Oriented(oriented) => oriented.forward.len(),
        }
    }

    fn neighbors(&self, vertex: Vertex, mut emit: impl FnMut(Vertex)) {
        match self {
            Self::Grid(grid) => grid.neighbors(vertex, emit),
            Self::Edges(list) => list.neighbors(vertex, emit),
            Self::Oriented(oriented) => {
                let row = &oriented.forward[vertex];
                for (heading, next) in row.iter().enumerate() {
                    if let Some(next) = *next
                        && !row[..heading].contains(&Some(next))
                    {
                        emit(next);
                    }
                }
            }
        }
    }

    fn is_undirected(&self) -> bool {
        match self {
            Self::Grid(grid) => grid.is_undirected(),
            Self::Edges(list) => list.is_undirected(),
            Self::Oriented(_) => false,
        }
    }
}

/// [`AnyGraph::Edges`] has no headings; the binding of `pibt_turns` rejects it before.
impl OrientedGraph for AnyGraph {
    fn heading_count(&self) -> usize {
        match self {
            Self::Grid(grid) => grid.heading_count(),
            Self::Edges(_) => 0,
            Self::Oriented(oriented) => oriented.turns.len(),
        }
    }

    fn forward(&self, vertex: Vertex, heading: Heading) -> Option<Vertex> {
        match self {
            Self::Grid(grid) => grid.forward(vertex, heading),
            Self::Edges(_) => None,
            Self::Oriented(oriented) => oriented.forward[vertex][heading],
        }
    }

    fn turns(&self, heading: Heading, emit: impl FnMut(Heading)) {
        match self {
            Self::Grid(grid) => grid.turns(heading, emit),
            Self::Edges(_) => {}
            Self::Oriented(oriented) => oriented.turns[heading].iter().copied().for_each(emit),
        }
    }
}
