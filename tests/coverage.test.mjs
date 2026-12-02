/* Spec for the user-visible disclosure: when the pose pass stopped early, the metrics list
   must carry an "Analysis window" row saying which part the numbers describe — and a normal,
   complete run must NOT carry it (a warning nobody needs trains users to ignore warnings). */
import { readFileSync } from "node:fs";
const src = readFileSync("app.js", "utf8");

function grab(sig) {
  const start = src.indexOf(sig);
  if (start < 0) throw new Error("not found: " + sig);
  let p = src.indexOf("(", start), pd = 0, i = p;
  for (; i < src.length; i++) {
    if (src[i] === "(") pd++;
    else if (src[i] === ")") { pd--; if (!pd) { i++; break; } }
  }
  let d = 0; i = src.indexOf("{", i);
  for (; i < src.length; i++) { if (src[i] === "{") d++; else if (src[i] === "}") { d--; if (!d) return src.slice(start, i + 1); } }
  throw new Error("unbalanced: " + sig);
}

const body = [grab("function passCoverage"), grab("const trimMetrics = () =>")].join("\n\n");
const rig = si => new Function("samplesInfo", "segLabel", '"use strict";\n' + body +
  "\nreturn { trimMetrics, passCoverage };")(si);

let failed = 0;
const check = (n, c, got) => { console.log(`${c ? "PASS" : "FAIL"}  ${n}${c ? "" : "   got: " + JSON.stringify(got)}`); if (!c) failed++; };

const cut = { scanned: 34, frames: 34, passFrom: 0.1, passTo: 1.6, passTarget: 44, budgetHit: true };
const full = { scanned: 400, frames: 400, passFrom: 0, passTo: 30, passTarget: 30, budgetHit: false };

const rowsCut = rig(cut).trimMetrics();
const row = rowsCut.find(r => /Analysis window/.test(r[0]));
check("truncated run: an Analysis window row is present", !!row, rowsCut.map(r => r[0]));
check("truncated run: the row gives the numbers, not a shrug",
  !!row && /1\.5\d s/.test(row[1]) && /44\.0 s/.test(row[1]), row && row[1]);
check("truncated run: the row says plainly which part the report describes",
  !!row && /DESCRIBES THAT PART ONLY/.test(row[2]), row && row[2].slice(0, 200));
check("truncated run: the row offers the lever the user actually has",
  !!row && /15 fps/.test(row[2]) && /Sample rate/.test(row[2]), row && row[2].slice(-160));

const rowsFull = rig(full).trimMetrics();
check("complete run: no such row (a warning nobody needs is noise)",
  !rowsFull.some(r => /Analysis window/.test(r[0])), rowsFull.map(r => r[0]));

/* and the trim row still behaves on a normal trimmed run */
const trimmed = { scanned: 400, frames: 210, passFrom: 0, passTo: 30, passTarget: 30, budgetHit: false,
                  trim: { from: 3.2, to: 18.4, trimmed: 11.6, how: "the reps", rate: 12 } };
const rowsT = rig(trimmed).trimMetrics();
check("auto-trimmed run: it discloses the window it kept, and calls nothing a shortfall",
  rowsT.some(r => /Clip window/.test(r[0])) && !rowsT.some(r => /Analysis window/.test(r[0])),
  rowsT.map(r => r[0] + " = " + r[1]));

console.log(failed ? `\n${failed} FAILED` : "\nall coverage-disclosure checks passed");
process.exit(failed ? 1 : 0);
