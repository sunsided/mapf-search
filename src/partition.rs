//! The partition of the agents into groups that are planned jointly ([`Partition`]), and the
//! joint loop that tells when to merge two groups ([`Partition::is_joint_loop`]). CBS*
//! ([`cbs_star`](crate::cbs_star())) and MO-CBS share both.
//!
//! A conflict-based search can split the same conflict forever, each time a few steps later.
//! It does so on instances without a plan, and where a wait costs nothing in one of several
//! objectives. In an infinite branch, conflicts occur at unbounded times, because every
//! split adds a constraint that the branch does not have yet. The places for a conflict and
//! the joint configurations of its agents are finite. So such a branch splits a conflict at
//! the same place again, and the agents repeat a configuration in between: a joint loop.
//! The costs play no part in this argument.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::ops::Range;

use crate::conflict::Conflict;
use crate::graph::Vertex;
use crate::instance::AgentId;
use crate::path::{Time, position_at};

/// Agents that are planned together.
struct Group<P> {
    /// The agents, sorted. Never empty.
    members: Vec<AgentId>,
    /// What the search knows about the group without constraints; `None` if nothing yet.
    plan: Option<P>,
}

/// The partition of the agents into groups, each with what the search keeps for it, `P`.
pub(crate) struct Partition<P> {
    /// The groups.
    groups: Vec<Group<P>>,
    /// The index of each agent's group.
    group_of: Vec<usize>,
}

impl<P> Partition<P> {
    /// Each of `agents` agents alone.
    pub(crate) fn singletons(agents: usize) -> Self {
        Self {
            groups: (0..agents)
                .map(|agent| Group {
                    members: Vec::from([agent]),
                    plan: None,
                })
                .collect(),
            group_of: (0..agents).collect(),
        }
    }

    /// The agents planned together with `agent`, itself included, sorted.
    pub(crate) fn group(&self, agent: AgentId) -> &[AgentId] {
        &self.groups[self.group_of[agent]].members
    }

    /// Returns `true` if `agent` is planned alone.
    pub(crate) fn is_single(&self, agent: AgentId) -> bool {
        self.group(agent).len() == 1
    }

    /// The groups of `agents`, each once, by index.
    pub(crate) fn groups_of(&self, agents: &[AgentId]) -> BTreeSet<usize> {
        agents.iter().map(|&agent| self.group_of[agent]).collect()
    }

    /// The agents of the group with `index`, sorted.
    pub(crate) fn members(&self, index: usize) -> &[AgentId] {
        &self.groups[index].members
    }

    /// The agents of every group with its plan, `None` where it has none yet.
    pub(crate) fn plans(&self) -> impl Iterator<Item = (&[AgentId], Option<&P>)> {
        self.groups
            .iter()
            .map(|group| (group.members.as_slice(), group.plan.as_ref()))
    }

    /// The number of groups.
    #[cfg(feature = "multi-objective")]
    pub(crate) fn len(&self) -> usize {
        self.groups.len()
    }

    /// The plan of the group with `index`, if it has one.
    #[cfg(feature = "multi-objective")]
    pub(crate) fn plan(&self, index: usize) -> Option<&P> {
        self.groups[index].plan.as_ref()
    }

    /// Keeps `plan` for the group with `index`.
    #[cfg(feature = "multi-objective")]
    pub(crate) fn set_plan(&mut self, index: usize, plan: P) {
        self.groups[index].plan = Some(plan);
    }

    /// The agents of the groups of `a` and `b` together, sorted.
    pub(crate) fn union(&self, a: AgentId, b: AgentId) -> Vec<AgentId> {
        let mut members = [self.group(a), self.group(b)].concat();
        members.sort_unstable();

        members
    }

    /// Replaces the groups that `members` consists of with one group and its `plan`.
    pub(crate) fn merge(&mut self, members: Vec<AgentId>, plan: P) {
        self.groups
            .retain(|group| !members.contains(&group.members[0]));
        self.groups.push(Group {
            members,
            plan: Some(plan),
        });

        for (index, group) in self.groups.iter().enumerate() {
            for &agent in &group.members {
                self.group_of[agent] = index;
            }
        }
    }

    /// Returns `true` if a split of `conflict` between `paths` (indexed by agent) only delays
    /// it: one of `splits`, the conflicts split on the way to the node, is the same conflict at
    /// an earlier time, and the two groups repeat a joint configuration from that time on.
    pub(crate) fn is_joint_loop<Q: AsRef<[Vertex]>>(
        &self,
        splits: &[Conflict],
        paths: &[Q],
        conflict: &Conflict,
    ) -> bool {
        let first = splits
            .iter()
            .filter(|split| is_same_place(split, conflict))
            .map(Conflict::time)
            .min();
        let Some(first) = first.filter(|&first| first < conflict.time()) else {
            return false;
        };

        // The agents of a swap are still apart at its time, those that meet at a vertex are not.
        let end = match conflict {
            Conflict::Vertex { time, .. } => *time,
            Conflict::Edge { time, .. } => time.saturating_add(1),
        };
        let (a, b) = conflict.agents();
        let agents = self.union(a, b);

        repeats_configuration(paths, &agents, first..end)
    }
}

/// Returns `true` if `a` and `b` are the same conflict up to its time: the same agents at
/// the same vertex, or in the same swap.
fn is_same_place(a: &Conflict, b: &Conflict) -> bool {
    match (*a, *b) {
        (
            Conflict::Vertex { agents, vertex, .. },
            Conflict::Vertex {
                agents: other_agents,
                vertex: other_vertex,
                ..
            },
        ) => (agents, vertex) == (other_agents, other_vertex),
        (
            Conflict::Edge {
                agents, from, to, ..
            },
            Conflict::Edge {
                agents: other_agents,
                from: other_from,
                to: other_to,
                ..
            },
        ) => (agents, from, to) == (other_agents, other_from, other_to),
        _ => false,
    }
}

/// Returns `true` if `agents` are at the same vertices at two different times in `times`,
/// on their `paths` (indexed by agent).
fn repeats_configuration<Q: AsRef<[Vertex]>>(
    paths: &[Q],
    agents: &[AgentId],
    mut times: Range<Time>,
) -> bool {
    let mut seen: BTreeSet<Vec<Vertex>> = BTreeSet::new();

    times.any(|time| {
        let configuration = agents
            .iter()
            .map(|&agent| position_at(paths[agent].as_ref(), time))
            .collect();

        !seen.insert(configuration)
    })
}

#[cfg(test)]
mod tests {
    //! Unit tests for the partition and the loop test.

    use super::*;
    use alloc::vec;

    /// A merge replaces both groups, and an agent's group holds all of its members.
    #[test]
    fn merges_whole_groups() {
        let mut partition = Partition::<()>::singletons(4);
        partition.merge(partition.union(3, 1), ());
        partition.merge(partition.union(1, 0), ());

        assert_eq!(partition.group(3), [0, 1, 3]);
        assert!(partition.is_single(2));
        assert_eq!(
            partition
                .groups_of(&[3, 2, 0])
                .into_iter()
                .map(|g| partition.members(g))
                .collect::<Vec<_>>(),
            [&[2][..], &[0, 1, 3]]
        );
        assert_eq!(
            partition.plans().filter(|(_, plan)| plan.is_some()).count(),
            1
        );
    }

    /// Only the same agents at the same place in the same direction are the same conflict.
    #[test]
    fn places_ignore_only_the_time() {
        let swap = |from, to, time| Conflict::Edge {
            agents: (0, 1),
            from,
            to,
            time,
        };
        let meet = |agents, time| Conflict::Vertex {
            agents,
            vertex: 1,
            time,
        };

        assert!(is_same_place(&swap(1, 2, 0), &swap(1, 2, 5)));
        assert!(!is_same_place(&swap(1, 2, 0), &swap(2, 1, 0)));
        assert!(is_same_place(&meet((0, 1), 3), &meet((0, 1), 4)));
        assert!(!is_same_place(&meet((0, 1), 3), &meet((0, 2), 3)));
        assert!(!is_same_place(&meet((0, 1), 0), &swap(1, 2, 0)));
    }

    /// A configuration repeats only if every agent is back at the same time.
    #[test]
    fn configurations_repeat_jointly() {
        let paths = [vec![0, 1, 0, 1], vec![5, 5, 6, 5]];

        assert!(repeats_configuration(&paths, &[0], 0..3));
        assert!(!repeats_configuration(&paths, &[0, 1], 0..3));
        assert!(repeats_configuration(&paths, &[0, 1], 0..4));
    }
}
