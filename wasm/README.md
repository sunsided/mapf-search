# @sunsided/mapf-search

Multi-agent pathfinding for JavaScript: find paths for many agents that do not collide. All
solvers of the Rust crate [`mapf-search`](https://crates.io/crates/mapf-search), compiled to
WebAssembly, with TypeScript declarations.

```js
import { lacamStar } from "@sunsided/mapf-search";

const result = lacamStar(
  {
    graph: {
      type: "grid",
      rows: [
        "....",
        ".@@.",
        "....",
      ],
    },
    // Vertex ids count the cells row by row: y * width + x.
    agents: [
      { start: 0, goal: 11 },
      { start: 11, goal: 0 },
    ],
  },
  { timeoutMs: 100 },
);

if (result.status === "solved" || result.status === "feasible") {
  console.log(result.solution.paths); // one list of vertices per agent, one per time step
}
```

## Installation

```sh
npm install @sunsided/mapf-search
```

The same versions are on GitHub Packages. That registry needs a
[token](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-npm-registry)
with the scope `read:packages`, even for public packages, and this in `.npmrc`:

```ini
@sunsided:registry=https://npm.pkg.github.com
```

The package has the version of the crate it was built from.

It works in browsers, Web Workers and Node 20 or newer, and with bundlers such as Vite,
webpack and esbuild without any setup. The module is embedded in the JavaScript: about 590 kB
with gzip.

## Solvers

| Function | Algorithm | Result |
| --- | --- | --- |
| `cbs`, `cbsId` | Conflict-based search with its improvements, independence detection | optimal |
| `cbsStar` | CBS that also proves instances without a plan unsolvable | optimal |
| `icts`, `epea`, `mstar` | Increasing cost tree search, EPEA\*, M\* | optimal |
| `cbsTa` | CBS that also assigns the goals | optimal |
| `focbs` | CBS for agents with and without a goal | optimal |
| `moCbs`, `moCbsPerAgent` | Multi-objective CBS, 1 to 4 objectives | Pareto front |
| `ecbs` | Enhanced CBS | at most `weight` times the optimum |
| `lacamStar` | LaCAM\*: a plan fast, then better ones until the limit | optimal sum of loss if it finishes |
| `gbLacam` | Goal-Branching LaCAM: `lacamStar` for very crowded maps with bottlenecks | optimal sum of loss if it finishes |
| `lacam` | LaCAM | complete, no quality guarantee |
| `pbs`, `pbsLazy`, `lns2` | Priority-based search, MAPF-LNS2 | no guarantee |
| `pibt`, `pibtTurns` | PIBT, and PIBT for robots that need time to turn | no guarantee |
| `caStar`, `whcaStar`, `adpp` | Prioritized planning: cooperative, windowed, decentralized | no guarantee |
| `rendezvous` | Agents that must be connected at regular times | no guarantee |

Not sure which one? Use `lacamStar` with a `timeoutMs` for many agents, and `cbs` for the best
plan of a few.

There is also `spaceTimeAstar` with a `ConstraintSet` for one agent, `conflicts`,
`firstConflict` and the cost functions for plans, and `parseMap`, `parseScenario` and
`scenarioInstance` for the [Moving AI benchmarks](https://movingai.com/benchmarks/mapf.html).

## Limits

A solver blocks its thread until it returns, and some run forever on an instance without a
plan. So:

- Pass `timeoutMs` or `maxExpansions`. With the same `maxExpansions` and `seed`, the result is
  always the same; with `timeoutMs` it depends on the machine.
- On a web page, call the solver in a Web Worker:

```js
// worker.js
import { lacamStar } from "@sunsided/mapf-search";

onmessage = ({ data }) => postMessage(lacamStar(data, { timeoutMs: 500 }));
```

```js
// main.js
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.onmessage = ({ data }) => console.log(data.status);
worker.postMessage(instance);
```

A page with a Content Security Policy must allow `'wasm-unsafe-eval'` in `script-src`.

## Graphs

- `{ type: "grid", rows }`: a 4-connected grid.
- `{ type: "edges", vertexCount, edges, directed }`: any graph.
- `{ type: "oriented", forward, turns }`: a graph on which agents face a heading, for
  `pibtTurns`. Grids work there too.

Wrong arguments, also misspelled options, throw an `Error` that names the problem.

## Differences to the Rust crate

- There is no `cbs_id_par`, since it needs threads. `cbsId` returns a plan of the same cost.
- `cbsId` has no `timeoutMs`, only `maxExpansions`.
- `moCbs` takes at most 4 objectives.

## License

MIT OR Apache-2.0
