/* Static regression test for the SCORING RAMPS: every anchor table handed to ramp() / m_()
   must be written with ASCENDING x. ramp() walks its table forward and clamps outside the
   ends —

     x <= pts[0][0]      →  pts[0][1]
     x >= pts[last][0]   →  pts[last][1]

   which is only a meaningful promise in one direction. A table written DESCENDING does not
   throw, prints nothing wrong, and does not look wrong in review: its FIRST pair holds the
   LARGEST x, so almost every measurement satisfies `x <= pts[0][0]` and clamps to the first
   row's score, while the far end clamps to the last. The whole middle of the scale collapses
   into two numbers, and the direction is inverted where it survives at all.

   What this caught in v0.9.19: the push-up DEPTH fallback — the depth of a body-length
   descent scored on [[0.30,100],[0.24,92],[0.16,72],[0.10,42],[0.05,18]]. Measured on the
   shipped clamp, a chest to the floor (0.35) scored 18 and barely bending the arms (0.05)
   scored 100. Depth is 30% of the push-up composite, and the fallback is what runs when the
   elbow is unreadable — so the app rewarded the exact fault it exists to catch, on the
   clips that most needed the fallback honest. (The elbow-angle path was always fine: it
   reads [[70,100],[85,94],[95,78],[105,52],[120,28]], ascending in joint angle.)

   Run:  node tests/ramps.test.mjs   (exits non-zero on any failure)

   A SOURCE scan, not a lifted-function test: the tables are literals scattered across five
   analyzers, and the invariant is about how they are WRITTEN. ramp() itself is lifted, so
   the argument below runs against the shipped clamp rather than a belief about it. */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, "..", "app.js"), "utf8");
let fails = 0;
const check = (name, ok, extra = "") => {
  console.log(`${ok ? "PASS " : "FAIL "} ${name}${extra ? "  " + extra : ""}`);
  if (!ok) fails++;
};

function grab(sig) {
  const start = src.indexOf(sig);
  if (start < 0) throw new Error("not found: " + sig);
  let i = src.indexOf("{", start), depth = 0;
  for (; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}") { depth--; if (!depth) return src.slice(start, i + 1); }
  }
  throw new Error("unbalanced: " + sig);
}
const ramp = new Function('"use strict";' + grab("function ramp(x, pts)") + "\nreturn ramp;")();

/* Every single-line literal table: ramp(x, [[a,b],…]) and m_(arr, [[a,b],…]). */
const found = [];
for (const m of src.matchAll(/(?:\bramp|\bm_)\s*\([^,\n]+,\s*(\[[^\n]*?\]\s*\])\s*\)/g)) {
  const line = src.slice(0, m.index).split(/\r?\n/).length;
  let pts = null;
  try { pts = JSON.parse(m[1].replace(/\s+/g, "")); } catch { /* reported below */ }
  found.push({ line, text: m[1].trim(), pts });
}

check("every anchor table found parses as [x, score] pairs",
  found.every(f => Array.isArray(f.pts) && f.pts.length >= 2 &&
    f.pts.every(p => Array.isArray(p) && p.length === 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]))),
  found.filter(f => !Array.isArray(f.pts)).map(f => "line " + f.line).join(", ") || "all parse");
check("the scan really covers the app (v0.9.19 ships 26 tables)",
  found.length >= 24, found.length + " tables found");

for (const f of found.filter(f => Array.isArray(f.pts))) {
  const xs = f.pts.map(p => p[0]);
  check(`line ${f.line}: anchors ascend`, !xs.some((x, i) => i && x <= xs[i - 1]),
    xs.some((x, i) => i && x <= xs[i - 1]) ? JSON.stringify(f.pts) : "");
}

/* Why the order is not cosmetic — run on the shipped clamp with the table this test was
   written for. */
{
  const good = [[0.05, 18], [0.10, 42], [0.16, 72], [0.24, 92], [0.30, 100]];
  const bad = [...good].reverse();
  check("a descending table is not an upside-down scale — the clamps swallow its middle",
    ramp(0.05, bad) === ramp(0.16, bad) && ramp(0.16, bad) === ramp(0.29, bad),
    JSON.stringify({ at_0_05: ramp(0.05, bad), at_0_16: ramp(0.16, bad), at_0_29: ramp(0.29, bad) }));
  check("and what survives is inverted: a full descent scores the table's worst, a shallow one its best",
    ramp(0.35, bad) === 18 && ramp(0.05, bad) === 100,
    JSON.stringify({ deep: ramp(0.35, bad), shallow: ramp(0.05, bad) }));
  check("written ascending, deeper is better, and the clamps only speak outside the ends",
    ramp(0.35, good) === 100 && ramp(0.16, good) === 72 && ramp(0.05, good) === 18 &&
    ramp(0.4, good) === 100 && ramp(0, good) === 18,
    JSON.stringify({ deep: ramp(0.35, good), mid: ramp(0.16, good), shallow: ramp(0.05, good) }));
  check("the push-up depth fallback in app.js is the ascending form",
    src.includes("[[0.05, 18], [0.10, 42], [0.16, 72], [0.24, 92], [0.30, 100]]"),
    src.includes("[[0.05, 18], [0.10, 42], [0.16, 72], [0.24, 92], [0.30, 100]]")
      ? "" : "the descending fallback is back");
}

console.log(fails ? `\n${fails} ramp check(s) FAILED` : `\nall ${found.length} ramp tables read ascending`);
process.exit(fails ? 1 : 0);
