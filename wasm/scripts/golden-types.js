// Writes target/golden.ts from target/golden.json: every case as a typed call and a typed
// result, so that `tsc` fails when index.d.ts does not describe what the solvers take and
// return.
import { readFileSync, writeFileSync } from "node:fs";

const target = new URL("../target/", import.meta.url);
const cases = JSON.parse(readFileSync(new URL("golden.json", target)));

// JSON holds only the names of the cost functions.
const argument = (value) => (typeof value === "string" ? "() => [1]" : JSON.stringify(value));
const lines = cases.map(
  ({ name, arguments: args, expected }) =>
    `{ const result: ReturnType<typeof mapf.${name}> = ${JSON.stringify(expected)}; void result; ` +
    `mapf.${name}(${args.map(argument).join(", ")}); }`,
);

writeFileSync(
  new URL("golden.ts", target),
  `import * as mapf from "@sunsided/mapf-search";\n${lines.join("\n")}\n`,
);
