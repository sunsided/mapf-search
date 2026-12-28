# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.1](https://github.com/sunsided/mapf-search/compare/v0.8.0...v0.8.1) - 2026-12-28

### Changed

- Point the homepage to planningandsearch.rs

## [0.8.0](https://github.com/sunsided/mapf-search/compare/v0.7.0...v0.8.0) - 2026-12-28

### Added

- Add Goal-Branching LaCAM

### Changed

- Do not copy temporary goals for each successor

## [0.7.0](https://github.com/sunsided/mapf-search/compare/v0.6.6...v0.7.0) - 2026-12-28

### Added

- Add CBS*, which terminates on every instance ([#68](https://github.com/sunsided/mapf-search/pull/68))
- Add CBS*, which terminates on every instance

### Changed

- Test that a merged group merges with a third agent
- End MO-CBS on every instance, also with free waits
- Assert that CBS* merges only different groups

## [0.6.6](https://github.com/sunsided/mapf-search/compare/v0.6.5...v0.6.6) - 2026-12-16

### Changed

- Upgrade dependencies

## [0.6.5](https://github.com/sunsided/mapf-search/compare/v0.6.4...v0.6.5) - 2026-12-13

### Changed

- Split MO-CBS target conflicts so free waits end the search

## [0.6.4](https://github.com/sunsided/mapf-search/compare/v0.6.3...v0.6.4) - 2026-12-12

### Fixed

- Fix the build of the npm package in the release workflow

## [0.6.3](https://github.com/sunsided/mapf-search/compare/v0.6.2...v0.6.3) - 2026-12-12

### Changed

- Publish the JavaScript bindings to npm and GitHub Packages
- Reject oriented graphs without headings in the bindings
- Check the JavaScript bindings in CI and the tasks

## [0.6.2](https://github.com/sunsided/mapf-search/compare/v0.6.1...v0.6.2) - 2026-12-12

### Changed

- Document LaCAM's flat storage and the new cross-check numbers
- Store LaCAM's nodes in shared chunks to end on time
- Ask the budget before a LaCAM* restart
- Restart LaCAM* from the start node, seeded
- Test reversing an undirected graph with unsorted lists
- Document Graph::is_undirected and the per-map cross-check
- Let a graph declare itself undirected and skip the transpose
- Test the symmetry check that gates LaCAM*'s two-way links
- Document the lazy distances, two-way links and new cross-check
- Branch on each of the Grid's four directions instead of collecting them
- Link LaCAM* nodes both ways and cut its per-node allocations
- Walk PIBT's edges through a compact out-neighbour index
- Compute PIBT's distances lazily and stop allocating per decision

## [0.6.1](https://github.com/sunsided/mapf-search/compare/v0.6.0...v0.6.1) - 2026-12-12

### Changed

- Break PIBT's distance ties by hindrance, as LaCAM3 does
- Build the in-neighbour index once per batch of distance tables

## [0.6.0](https://github.com/sunsided/mapf-search/compare/v0.5.0...v0.6.0) - 2026-12-12

### Added

- Add LaCAM* and an anytime Outcome::Feasible
- Add the PIBT+/LaCAM swap rule to PIBT's generator

### Changed

- Clarify the cost wording of the mapf-rs cross-check
- Document the LaCAM cross-check against mapf-rs
- Rewire LaCAM* only on a cheaper link; cross-check Feasible plans

## [0.5.0](https://github.com/sunsided/mapf-search/compare/v0.4.0...v0.5.0) - 2026-12-12

### Added

- Add LaCAM over PIBT's configuration generator
- Add pbs_lazy, PBS with lazy child generation

### Changed

- Ignore zizmor's ref-version-mismatch on the rust-toolchain pins

### Dependencies

- Bump the typos pre-commit hook to v1.53.0 ([#38](https://github.com/sunsided/mapf-search/pull/38))
- Bump the typos pre-commit hook to v1.53.0

## [0.4.0](https://github.com/sunsided/mapf-search/compare/v0.3.0...v0.4.0) - 2026-11-28

### Added

- Add CBS with independence detection, in parallel behind a feature
- Add rendezvous coordination for agents that meet to communicate
- Add ADPP, asynchronous decentralized prioritized planning
- Add cooperative A* and WHCA* over a reservation table

### Changed

- Keep BREAKING CHANGE lines from forcing 1.0 while on 0.x
- Give the parallel independence check a budget most instances finish in
- Switch ECBS to heuristic-search's FocalList and upgrade dependencies ([#26](https://github.com/sunsided/mapf-search/pull/26))
- Document CBS with independence detection and the parallel feature
- Require heuristic-search 0.4 and multiobjective-search 0.1.2
- Require heuristic-search 0.3
- Spell out the field order of ADPP's in-flight messages
- Pin the WHCA* round order in a unit test
- Move PBS's path reservations into a shared module
- Switch the ECBS high level to heuristic-search's FocalList

## [0.3.0](https://github.com/sunsided/mapf-search/compare/v0.2.0...v0.3.0) - 2026-11-22

### Added

- Add PIBT*_T for agents that need time to turn
- Add FOCBS for agents without goals

### Changed

- Link the crate to its page on the planning and search site
- Name the reversed roles of the PIBT*_T swap test
- Treat a FOCBS run without unassigned agents as plain CBS at the budget

### Fixed

- Fix PIBT*_T and ICTS failures and rescan only changed agents in CBS ([#19](https://github.com/sunsided/mapf-search/pull/19))
- Fix PIBT*_T and ICTS failures and rescan only changed agents in CBS

## [0.2.0](https://github.com/sunsided/mapf-search/compare/v0.1.0...v0.2.0) - 2026-11-22

### Added

- Add PIBT, priority inheritance with backtracking
- Add MAPF-LNS2, large neighborhood search repair
- Add EPEA*, enhanced partial expansion A* in the joint space
- Add CBS-TA, conflict-based search with task assignment

### Changed

- Plan LNS2 agents with SIPPS instead of space-time A*
- Describe the actual retry bounds of the LNS2 neighborhoods
- Rank the empty assignment for makespan without agents
- List CBS-TA among the hosted algorithms in the design overview

### Fixed

- Fix EPEA* rises above 2 on directed graphs

## [0.1.0](https://github.com/sunsided/mapf-search/releases/tag/v0.1.0) - 2026-11-22

### Added

- Add the GitHub Actions lint workflow
- Add dormant release automation with release-plz
- Add CONTRIBUTING.md
- Add git hooks and Copilot review instructions
- Add README badges, a usage example and absolute links
- Add cargo-fuzz targets for the Moving AI parsers and the solvers
- Add REUSE licensing metadata
- Add cargo-deny, Dependabot and typos configuration
- Add the Codecov configuration
- Add the Taskfile and CI workflows
- Add feasibility check, ICBS improvements, low-level budget and per-agent costs to MO-CBS
- Add MO-CBS for multi-objective MAPF behind the multi-objective feature
- Add operator decomposition to M* and solve makespan by deadlines
- Add the DG and WDG heuristics to CBS
- Add disjoint splitting and positive constraints to CBS
- Add recursive M* and select it with MStarConfig
- Add a dependency-free solver benchmark
- Add basic M*
- Add ICTS with pairwise pruning
- Add PBS and permanent vertex blocks
- Add ECBS with a local focal list
- Add MDDs and improved CBS: prioritized conflicts, bypass, CG
- Add makespan-optimal CBS
- Add instance types, conflict detection, space-time A* and CBS
- Add design document

### Changed

- Set the version to 0.1.0 for the first release
- Report dependencies and workflow findings to GitHub code security
- Update criterion requirement
- Depend on the released multiobjective-search and drop the sibling checkout
- Depend on heuristic-search 0.2
- Depend on the released heuristic-search 0.1
- Describe the released scope and audience in the README
- Raise the MSRV to 1.86 and check every feature on it
- Extract map row reading and fuzz grid building into helpers
- Let Dependabot update the sibling checkout action
- Adopt the full lint table, clippy.toml and rustfmt.toml
- Render mermaid diagrams in the rustdoc output
- Test that random maps survive a render and parse round trip
- Check map rows before allocating the grid
- Check the MSRV with default features only
- Depend on search-core from crates.io
- Require search-core 0.3
- Use search-core's Lexicographic for the conflict-avoidance low level
- Count MO-CBS expansions after their children and refresh the docs
- Document the MO-CBS improvements, budget hook and per-agent costs
- Test MO-CBS's Update directly and default MoCbsConfig to tree-by-tree
- Document MO-CBS and compare it with the paper
- Make ODrM* the default of mstar
- Bound makespan ICTS in the cross-check and record the test runs
- Record test runs, benchmark measurements and open points in the design
- Cover WDG with disjoint splitting and document the new CBS options
- List ODrM* under the planned scope in the crate docs
- Use heuristic-search's FocalList in ECBS's low level
- Break CBS low-level ties with a conflict avoidance table
- Count conflicts after finishing in ECBS's low level
- Take an Objective in ECBS, PBS, ICTS and M*
- Bound budgets as Budget<Stats> after heuristic-search adopted search-core
- Benchmark with criterion, like heuristic-search
- Test the CBS improvements on single nodes
- Document the new solvers in the README and design
- Cross-check all solvers on larger random grids
- Parse Moving AI maps and scenarios
- Adapt to heuristic-search's by-value heuristics
- Re-export the budget types and bound discarded test cases
- Test CBS against a joint-space oracle
- Reserve the crate name with a 0.0.0 placeholder

### Fixed

- Fix ambiguous rustdoc links to ecbs, icts and mstar
