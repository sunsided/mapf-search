// The parts of the package that are not solvers, and how it treats wrong arguments.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as mapf from "@sunsided/mapf-search";

const corridor = { type: "grid", rows: ["..."] };
const swap = { graph: corridor, agents: [{ start: 0, goal: 2 }, { start: 2, goal: 0 }] };
const walk = { graph: corridor, agents: [{ start: 0, goal: 2 }] };

test("a time limit stops a search that has no end", () => {
  const start = performance.now();
  const result = mapf.pibt(swap, { timeoutMs: 50 });
  const elapsed = performance.now() - start;
  assert.equal(result.status, "limitReached");
  assert.equal(result.solution, undefined);
  assert.ok(elapsed >= 45 && elapsed < 1000, `${elapsed} ms`);
});

test("edges and oriented graphs work like the same grid", () => {
  const edges = { type: "edges", vertexCount: 3, edges: [[0, 1], [1, 2]], directed: false };
  const oriented = {
    type: "oriented",
    forward: [[1, null], [2, 0], [null, 1]],
    turns: [[1], [0]],
  };
  for (const graph of [edges, oriented]) {
    const { solution } = mapf.cbs({ ...walk, graph });
    assert.deepEqual(solution.paths, [[0, 1, 2]]);
  }

  const turned = mapf.pibtTurns({ ...walk, graph: oriented }, { headings: [1], maxExpansions: 9 });
  assert.deepEqual(turned.solution.paths, [[0, 0, 1, 2]]);
  assert.deepEqual(turned.headings, [[1, 0, 0, 0]]);
});

test("directed edges go one way", () => {
  const graph = { type: "edges", vertexCount: 3, edges: [[2, 1], [1, 0]], directed: true };
  assert.equal(mapf.cbs({ ...walk, graph }).status, "unsolvable");
});

test("constraints", () => {
  const set = new mapf.ConstraintSet();
  set.insert({ type: "vertex", agent: 0, vertex: 1, time: 1 });
  assert.deepEqual(mapf.spaceTimeAstar(corridor, walk.agents[0], set), [0, 0, 1, 2]);
  assert.equal(set.allows(0, 1, 0), false);
  assert.equal(set.allowsVertex(1, 2), true);
  assert.equal(set.latestStep(), 1);
  assert.equal(set.blockedUntil(1), 1);
  assert.equal(set.blockedUntil(2), undefined);
  set.blockFrom(2, 1);
  assert.equal(set.blockedUntil(2), Infinity);
  assert.equal(mapf.spaceTimeAstar(corridor, walk.agents[0], set), undefined);

  const positive = { type: "positiveEdge", agent: 0, from: 0, to: 1, time: 3 };
  assert.deepEqual(mapf.impliedConstraints(positive, 1), [
    { type: "vertex", agent: 1, vertex: 0, time: 3 },
    { type: "vertex", agent: 1, vertex: 1, time: 4 },
    { type: "edge", agent: 1, from: 1, to: 0, time: 3 },
  ]);
  assert.equal(mapf.ConstraintSet.forAgent(1, [positive]).allowsVertex(0, 3), false);
  assert.equal(mapf.violatesConstraint([0, 1, 2], positive), true);
  assert.equal(mapf.violatesConstraint([0, 0, 0, 0, 1], positive), false);
});

test("conflicts and costs", () => {
  const paths = [[0, 1, 2], [2, 1, 0]];
  const conflict = { type: "vertex", agents: [0, 1], vertex: 1, time: 1 };
  assert.deepEqual(mapf.firstConflict(paths), conflict);
  assert.deepEqual(mapf.conflicts(paths), [conflict]);
  assert.deepEqual(mapf.firstConflict([[0, 1], [1, 0]]), {
    type: "edge",
    agents: [0, 1],
    from: 0,
    to: 1,
    time: 0,
  });
  assert.equal(mapf.firstConflict([[0], [1]]), undefined);
  assert.equal(mapf.pathCost([0, 1, 1]), 1);
  assert.equal(mapf.sumOfCosts([[0, 1, 2], [3, 4]]), 3);
  assert.equal(mapf.makespan([[0, 1, 2], [3, 4]]), 2);
  assert.equal(mapf.positionAt([0, 1, 2], 99), 2);
});

test("Moving AI files", () => {
  const grid = mapf.parseMap("type octile\nheight 2\nwidth 3\nmap\n..T\n...\n");
  assert.deepEqual(grid, { type: "grid", rows: ["..@", "..."] });
  const entries = mapf.parseScenario("version 1\n0\ta.map\t3\t2\t0\t0\t2\t1\t2.5\n");
  assert.deepEqual(entries, [
    {
      bucket: 0,
      map: "a.map",
      mapWidth: 3,
      mapHeight: 2,
      start: [0, 0],
      goal: [2, 1],
      optimalLength: 2.5,
    },
  ]);
  assert.deepEqual(mapf.scenarioInstance(grid, entries, 1), {
    graph: grid,
    agents: [{ start: 0, goal: 5 }],
  });
  assert.throws(() => mapf.parseMap("nonsense"), /line 1/);
  assert.throws(() => mapf.scenarioInstance(grid, entries, 2), /only 1 entries/);
});

test("wrong arguments throw an Error that names the problem", () => {
  const edges = (edges) => ({ type: "edges", vertexCount: 2, edges, directed: true });
  const oriented = (turns) => ({ type: "oriented", forward: [[null, null]], turns });
  const wrong = [
    [() => mapf.cbs(), /invalid instance/],
    [() => mapf.cbs({ ...walk, extra: 1 }), /unknown field `extra`/],
    [() => mapf.cbs({ ...walk, graph: { type: "grid", rows: [] } }), /at least one cell/],
    [() => mapf.cbs({ ...walk, graph: { type: "grid", rows: ["..", "."] } }), /row 1 has 1 cells/],
    [() => mapf.cbs({ ...walk, graph: { type: "grid", rows: [".#"] } }), /unknown cell '#'/],
    [() => mapf.cbs({ ...walk, graph: edges([[0, 2]]) }), /outside 0\.\.2/],
    [() => mapf.cbs({ ...walk, graph: edges([[1, 1]]) }), /self-loop/],
    [() => mapf.cbs({ ...walk, graph: oriented([]) }), /at least one heading/],
    [() => mapf.cbs({ ...walk, graph: oriented([[], []]) }), /cannot reach every heading/],
    [() => mapf.cbs({ ...walk, graph: oriented([[7], [0]]) }), /heading 7 outside/],
    [() => mapf.cbs({ ...walk, graph: oriented([[0]]) }), /forward\[0\] has 2 headings/],
    [() => mapf.cbs({ ...walk, agents: [{ start: 0, goal: 9 }] }), /outside the graph/],
    [() => mapf.cbs({ ...walk, agents: [{ start: -1, goal: 0 }] }), /invalid instance/],
    [() => mapf.cbs(walk, { maxExpansion: 1 }), /unknown field `maxExpansion`/],
    [() => mapf.cbs(walk, { maxExpansions: 1.5 }), /maxExpansions/],
    [() => mapf.cbs(walk, { timeoutMs: NaN }), /timeoutMs/],
    [() => mapf.cbs(walk, { timeoutMs: -1 }), /negative/],
    [() => mapf.cbs(walk, { objective: "time" }), /unknown variant `time`/],
    [() => mapf.cbsId(walk, { timeoutMs: 5 }), /use maxExpansions/],
    [() => mapf.focbs({ graph: corridor, assigned: [], unassigned: [] }, { objective: "makespan" }), /sumOfCosts/],
    [() => mapf.ecbs(walk), /weight/],
    [() => mapf.ecbs(walk, { weight: 0.5 }), /between 1 and 1000/],
    [() => mapf.whcaStar(walk, { window: 2, step: 3 }), /step/],
    [() => mapf.adpp(walk, { maxDelay: 0 }), /maxDelay/],
    [() => mapf.lns2(walk, { neighborhoodSize: 0 }), /neighborhoodSize/],
    [() => mapf.rendezvous(walk, { comm: corridor, interval: 0 }), /interval/],
    [() => mapf.rendezvous(walk, { comm: edges([]), interval: 1 }), /2 vertices/],
    [() => mapf.pibtTurns(walk, { headings: [] }), /0 entries for 1 agents/],
    [() => mapf.pibtTurns(walk, { headings: [4] }), /heading 4 outside/],
    [() => mapf.pibtTurns({ ...walk, graph: { ...edges([]), vertexCount: 3 } }, { headings: [0] }), /grid or oriented/],
    [() => mapf.moCbs(walk, 3), /must be a function/],
    [() => mapf.moCbs(walk, () => 3), /expected an array/],
    [() => mapf.moCbs(walk, () => [0.5]), /not an integer/],
    [() => mapf.moCbs(walk, () => []), /objectives/],
    [() => mapf.moCbs(walk, (from, to) => (from === to ? [1] : [1, 2])), /expected 1 objectives, got 2/],
    [() => mapf.moCbs(walk, () => [1, 1, 1, 1, 1]), /at most 4/],
    [() => mapf.moCbs(walk, () => { throw new Error("mine"); }), /^Error: mine$/],
    [() => mapf.conflicts([[]]), /agent 0 is empty/],
    [() => mapf.positionAt([], 0), /empty/],
    [() => mapf.spaceTimeAstar(corridor, { start: 0, goal: 3 }, new mapf.ConstraintSet()), /outside/],
  ];
  for (const [call, message] of wrong) {
    assert.throws(call, (error) => error instanceof Error && message.test(String(error)), String(call));
  }

  assert.equal(mapf.cbs(walk).status, "solved", "the module still works");
});

test("no agents need no plan", () => {
  const empty = { graph: corridor, agents: [] };
  for (const name of ["cbs", "cbsStar", "lacam", "lacamStar", "gbLacam", "pibt", "lns2", "mstar", "epea", "icts", "pbs", "pbsLazy", "caStar", "whcaStar", "adpp", "cbsId"]) {
    assert.equal(mapf[name](empty, { maxExpansions: 100 }).status, "solved", name);
  }
});
