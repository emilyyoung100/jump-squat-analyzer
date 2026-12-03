/* Regression tests for the flight-time model (v0.9.2 — workbook Task 1).

   The manuscript's complaint about the published apps was that two modes computed jump
   height differently and nobody could tell which one a number came from. These tests
   hold the shipped code to the acceptance check: ONE formula, ONE constant, every call
   site agreeing, and the clearance question answered as an identity that can be checked
   rather than as a correction that quietly adds itself to the score.

   Run:  node tests/height.test.mjs   (exits non-zero on any failure) */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, "..", "app.js"), "utf8");

const grab = sig => {
  const start = src.indexOf(sig);
  if (start < 0) throw new Error("not found: " + sig);
  let i = src.indexOf("{", start), depth = 0;
  for (; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}") { depth--; if (!depth) return src.slice(start, i + 1); }
  }
  throw new Error("unbalanced: " + sig);
};
const oneLiner = re => { const m = src.match(re); if (!m) throw new Error("not found: " + re); return m[0]; };

let fails = 0, ran = 0;
const check = (name, ok, extra = "") => {
  ran++;
  console.log(`${ok ? "PASS " : "FAIL "} ${name}${extra ? "  " + extra : ""}`);
  if (!ok) fails++;
};

const { GRAV, flightThrM, flightHeightM, clearanceBiasM, jumpCmFromAir } = new Function('"use strict";' + [
  oneLiner(/^const GRAV = .*$/m),
  oneLiner(/^const flightThrM = .*$/m),
  grab("function flightHeightM("),
  grab("function clearanceBiasM("),
  oneLiner(/^const jumpCmFromAir = .*$/m),
  "return { GRAV, flightThrM, flightHeightM, clearanceBiasM, jumpCmFromAir };"
].join("\n"))();

/* ---- 1 · one constant, one formula ---- */
/* Comments talk about the old copies on purpose, so the counting is done on code only. */
const codeOnly = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[^:])\/\/.*$/gm, "$1");
const gravInCode = (codeOnly.match(/9\.81/g) || []).length;
check("gravity is stated once in the whole app", gravInCode === 1, `found ${gravInCode} in code, ${(src.match(/9\.81/g) || []).length} including comments`);
check("and it is the standard 9.81 m/s²", GRAV === 9.81);
check("h = g·t²/8 is written exactly once, inside the shared function",
  (codeOnly.match(/GRAV \* tFlightSec \* tFlightSec \/ 8/g) || []).length === 1);
check("no mode keeps its own copy any more",
  !/9\.81\s*[*\/]/.test(codeOnly) && (codeOnly.match(/g \* tFlight \* tFlight \/ 8/g) || []).length === 0);
check("the flight threshold is a function, called by both tabs that time a flight",
  (codeOnly.match(/flightThrM\(cfg\.heightCm\)/g) || []).length === 2);
check("every flight height goes through the shared function",
  (src.match(/flightHeightM\(/g) || []).length >= 6, `${(src.match(/flightHeightM\(/g) || []).length} call sites`);
/* ---- 2 · the model itself ---- */
const near = (a, b, tol) => Math.abs(a - b) <= tol;
check("a 500 ms flight is 30.7 cm", near(flightHeightM(0.5) * 100, 30.66, 0.05), `${(flightHeightM(0.5) * 100).toFixed(2)} cm`);
check("a 300 ms flight is 11.0 cm", near(flightHeightM(0.3) * 100, 11.04, 0.05));
check("a 700 ms flight is 60.0 cm", near(flightHeightM(0.7) * 100, 60.04, 0.05));
check("height grows as the square of the flight time", near(flightHeightM(0.6) / flightHeightM(0.3), 4, 1e-9));
check("no flight returns null — 'not measured' never becomes a zero-height jump",
  flightHeightM(null) === null && flightHeightM(0) === null && flightHeightM(NaN) === null && flightHeightM(-1) === null);
check("the graph template's height agrees with the analyzer's height",
  [250, 300, 420, 500, 700].every(ms => near(jumpCmFromAir(ms), flightHeightM(ms / 1000) * 100, 1e-9)),
  `500 ms → ${jumpCmFromAir(500).toFixed(2)} cm vs ${(flightHeightM(0.5) * 100).toFixed(2)} cm`);

/* ---- 3 · the clearance line, as the method's own identity ---- */
check("the clearance line scales with the athlete and never drops below 5 cm",
  flightThrM(100) === 0.05 && flightThrM(60) === 0.05 && flightThrM(120) === 0.054
  && near(flightThrM(170), 0.0765, 1e-9) && near(flightThrM(200), 0.09, 1e-9)
  && flightThrM(100) < flightThrM(170) && flightThrM(170) < flightThrM(200),
  `170 cm → ${(flightThrM(170) * 100).toFixed(1)} cm`);

/* corrected − uncorrected, computed the long way round: re-run the SAME model on a
   flight that is longer by 2Δ (Δ at each end of the window) and subtract. That must
   equal what the app prints, or the printed number is not what it claims to be. */
const agree = [];
for (const t of [0.22, 0.3, 0.42, 0.55, 0.7]) {
  for (const clr of [0.05, 0.065, 0.0765, 0.09]) {
    const v0 = GRAV * t / 2, d = clr / v0;
    const longWay = flightHeightM(t + 2 * d) - flightHeightM(t);
    agree.push([t, clr, longWay, clearanceBiasM(clr, t)]);
  }
}
check("the printed bias IS h(t + 2Δ) − h(t), for every realistic flight and clearance",
  agree.every(([, , longWay, printed]) => near(longWay, printed, 1e-12)),
  agree.slice(0, 2).map(a => `${a[0]}s/${a[1]}m: ${a[2].toFixed(4)} vs ${a[3].toFixed(4)}`).join("  "));
check("corrected − uncorrected ≈ the clearance (the workbook's acceptance check)",
  agree.every(([, clr, , printed]) => printed > clr * 0.99 && printed < clr * 1.5),
  `ratios ${Math.min(...agree.map(a => a[3] / a[1])).toFixed(2)}–${Math.max(...agree.map(a => a[3] / a[1])).toFixed(2)}×`);
/* The excess over one clearance is not slack, it is the closed form of the same model:
   printed = clr·(1 + 2·clr/(g·t²)). Stating it turns "roughly a clearance" into a number. */
check("the excess over one clearance has the exact form clr·(1 + 2·clr/(g·t²))",
  agree.every(([t, clr, , printed]) => near(printed, clr * (1 + 2 * clr / (GRAV * t * t)), 1e-12)));
check("so the printed bias is always at least one clearance and never wildly more",
  agree.every(([, clr, , printed]) => printed >= clr - 1e-12));
check("a longer flight is less affected by the same clearance line",
  clearanceBiasM(0.0765, 0.6) < clearanceBiasM(0.0765, 0.3));
check("a higher clearance line costs more, not less",
  clearanceBiasM(0.09, 0.4) > clearanceBiasM(0.05, 0.4));
check("no flight means no bias figure, rather than a confident zero",
  clearanceBiasM(0.0765, 0) === null && clearanceBiasM(0, 0.4) === null && clearanceBiasM(0.0765, null) === null);

/* ---- 4 · the disclosure, and the discipline that comes with it ---- */
const row = src.slice(src.indexOf('["Takeoff clearance line"'), src.indexOf('["Countermovement depth"'));
check("the clearance question is answered in the report, next to the height", row.length > 200);
check("it says plainly which way the error runs, and refuses to state it as exact",
  /height is LOW by up to \$\{/.test(row));
check("it gives the time the clock loses, which is the part the athlete can check",
  /ms is uncounted at each end/.test(row));
check("it states the model it used and refuses to apply it",
  /v₀ = g·t\/2, Δ ≈ clearance\/v₀/.test(row) && /Reported, deliberately not applied/.test(row));
check("it names the model's own direction of error — upper bound, real gap smaller",
  /Upper bound: a swinging foot crosses the line faster/.test(row));
check("it warns when the correction would exceed the height it is correcting",
  /larger than the height itself/.test(row) && /clearanceBiasM\(thr, tFlight\) > hFromFlight/.test(row));
check("the correction never touches the graded number — it appears only inside the two disclosure rows",
  (() => {
    const defEnd = src.indexOf("}", src.indexOf("function clearanceBiasM("));
    const jumpRow = [src.indexOf('["Takeoff clearance line"'), src.indexOf('["Countermovement depth"')];
    const burpRow = [src.lastIndexOf('["Takeoff clearance line"'), src.indexOf('["Jump height (hips actually rose)"')];
    const inRow = (i, [a, b]) => a >= 0 && b > a && a < i && i < b;
    const uses = [...src.matchAll(/clearanceBiasM\(/g)].map(m => m.index).filter(i => i > defEnd);
    return uses.length >= 4 && uses.every(i => inRow(i, jumpRow) || inRow(i, burpRow));
  })(), `${[...src.matchAll(/clearanceBiasM\(/g)].length - 1} uses`);
check("both tabs that report a flight height disclose the same bias",
  (src.match(/\["Takeoff clearance line"/g) || []).length === 2 && /identical model to the Jump tab/.test(src));
check("the scored height is the plain flight-time height", /jumpH = flightHeightM\(tFlight\) \?\? 0;/.test(src));
check("the row also speaks when nothing was measured, instead of quoting a bias for nothing",
  /nothing to correct/.test(row));
check("the burpee tab reuses the shared threshold and the shared height function",
  (() => {
    const b = src.slice(src.indexOf("function analyzeBurpee("), src.indexOf("function analyzePushUp("));
    return /flightThrM\(cfg\.heightCm\)/.test(b) && /flightHeightM\(/.test(b);
  })());

console.log(fails ? `\n${fails}/${ran} FAILED` : `\n${ran}/${ran} flight-model checks passed`);
process.exit(fails ? 1 : 0);
