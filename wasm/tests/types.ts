// Checked by `tsc`, never run: the declarations accept the intended use and nothing else.
import {
  ConstraintSet,
  ecbs,
  firstConflict,
  lacamStar,
  moCbs,
  parseScenario,
  pibtTurns,
  spaceTimeAstar,
  type Instance,
  type Path,
} from "@sunsided/mapf-search";

const instance: Instance = {
  graph: { type: "grid", rows: ["..."] },
  agents: [{ start: 0, goal: 2 }],
};

const result = lacamStar(instance, { seed: 1, timeoutMs: 100 });
const maybe: Path[] | undefined = result.solution?.paths;
if (result.status === "solved" || result.status === "feasible") {
  const cost: number = result.solution.sumOfCosts;
  void cost;
}

const path: Path | undefined = spaceTimeAstar(
  instance.graph,
  { start: 0, goal: 2 },
  new ConstraintSet(),
);
const front: number[][] = moCbs(instance, (from, to) => [from === to ? 1 : 2, 0]).front.map(
  (plan) => plan.cost,
);
void [maybe, path, front];

// What these functions return, as `api.test.js` sees it at run time.
const conflict: ReturnType<typeof firstConflict> = {
  type: "edge",
  agents: [0, 1],
  from: 0,
  to: 1,
  time: 0,
};
const entries: ReturnType<typeof parseScenario> = [
  {
    bucket: 0,
    map: "a.map",
    mapWidth: 3,
    mapHeight: 2,
    start: [0, 0],
    goal: [2, 1],
    optimalLength: 2.5,
  },
];
void [conflict, entries];

// @ts-expect-error: the weight is required.
ecbs(instance, {});
// @ts-expect-error: a typo in an option.
lacamStar(instance, { timeoutMS: 100 });
// @ts-expect-error: a graph of type "edges" has no headings.
pibtTurns({ ...instance, graph: { type: "edges", vertexCount: 3, edges: [], directed: true } }, { headings: [0] });
// @ts-expect-error: a plan is only there after a check.
result.solution.paths;
