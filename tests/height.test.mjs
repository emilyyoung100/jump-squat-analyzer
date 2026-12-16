/* Regression tests for the flight-time model (v0.9.4 — workbook Task 1 + the clearance correction, applied).

   The manuscript's complaint about the published apps was that two modes computed jump
   height differently and nobody could tell which one a number came from. These tests hold
   the shipped code to the acceptance check: ONE formula, ONE constant, every call site
   agreeing. Since v0.9.4 the clearance question is answered by APPLYING the closed-form
   correction T = √(t_d² + 8c/g) — whose exact height cost is one clearance — with the
   uncorrected figure printed beside it, athlete-confirmed flights opted out, and the
   rules stamp separating the two eras of history.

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

const { GRAV, flightThrM, flightHeightM, correctedFlightSec, clearanceBiasM, jumpCmFromAir } = new Function('"use strict";' + [
  oneLiner(/^const GRAV = .*$/m),
  oneLiner(/^const flightThrM = .*$/m),
  grab("function flightHeightM("),
  grab("function correctedFlightSec("),
  grab("function clearanceBiasM("),
  oneLiner(/^const jumpCmFromAir = .*$/m),
  "return { GRAV, flightThrM, flightHeightM, correctedFlightSec, clearanceBiasM, jumpCmFromAir };"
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
  !/9\.81\s*[*\/]/.test(codeOnly) && (codeOnly.match(/g \* t\w* \* t\w* \/ 8/g) || []).length === 0);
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

/* ---- 3 · the clearance line, corrected in closed form ---- */
check("the clearance line scales with the athlete and never drops below 5 cm",
  flightThrM(100) === 0.05 && flightThrM(60) === 0.05 && flightThrM(120) === 0.054
  && near(flightThrM(170), 0.0765, 1e-9) && near(flightThrM(200), 0.09, 1e-9)
  && flightThrM(100) < flightThrM(170) && flightThrM(170) < flightThrM(200),
  `170 cm → ${(flightThrM(170) * 100).toFixed(1)} cm`);

/* The identity the whole correction rests on: feeding the DETECTED flight through
   T = √(t_d² + 8c/g) recovers a height exactly ONE clearance above it — with no
   jump-height term and no frame-rate term anywhere in the result. */
const pairs = [];
for (const t of [0.22, 0.3, 0.42, 0.55, 0.7]) {
  for (const clr of [0.05, 0.065, 0.0765, 0.09]) {
    pairs.push([t, clr, flightHeightM(correctedFlightSec(t, clr)) - flightHeightM(t), clearanceBiasM(clr, t)]);
  }
}
check("corrected − uncorrected is EXACTLY the clearance, for every realistic flight and clearance",
  pairs.every(([, , diff, clr]) => near(diff, clr, 1e-12)),
  pairs.slice(0, 2).map(a => `${a[0]}s/${a[1]}m: +${(a[2] * 100).toFixed(2)} cm`).join("  "));
check("and that matches the figure the app prints as the correction",
  pairs.every(([, , diff, printed]) => near(diff, printed, 1e-12)));
check("the correction is the same height regardless of flight length — no frame-rate, no jump-size term",
  near(flightHeightM(correctedFlightSec(0.22, 0.06)) - flightHeightM(0.22), 0.06, 1e-12)
  && near(flightHeightM(correctedFlightSec(0.7, 0.06)) - flightHeightM(0.7), 0.06, 1e-12));
check("the corrected flight is longer, and the time it adds shrinks as the flight grows",
  correctedFlightSec(0.3, 0.0765) > 0.3
  && (correctedFlightSec(0.3, 0.0765) - 0.3) > (correctedFlightSec(0.7, 0.0765) - 0.7));
check("no flight means no corrected flight and no bias figure — rather than a confident zero",
  correctedFlightSec(0, 0.0765) === null && correctedFlightSec(null, 0.0765) === null && correctedFlightSec(-1, 0.05) === null
  && clearanceBiasM(0.0765, 0) === null && clearanceBiasM(0, 0.4) === null && clearanceBiasM(0.0765, null) === null);
check("no clearance line means no change — the correction cannot invent flight time",
  correctedFlightSec(0.4, 0) === 0.4 && correctedFlightSec(0.4, -1) === 0.4 && correctedFlightSec(0.4, null) === 0.4);

/* ---- 4 · applied, disclosed, and opted out where a human already read the frames ---- */
const row = src.slice(src.indexOf('["Takeoff clearance line"'), src.indexOf('["Countermovement depth"'));
check("the clearance question is answered in the report, next to the height", row.length > 200);
check("it says the correction is applied and prints the uncorrected height beside it",
  /APPLIED \(uncorrected height would be \$\{/.test(row));
check("it gives the time the clock loses at each end, which is the part the athlete can check",
  /puts back about \$\{Math\.round/.test(row));
check("it shows the closed form in the report itself", /T = √\(t² \+ 8c\/g\)/.test(row));
check("it states the model's assumptions and its residue's direction: over-correction, hip-rise guard",
  /forefoot landing/.test(row) && /OVER-correction/.test(row) && /Height A\/B check is the guard/.test(row));
check("it warns when the clearance exceeds the detected height itself",
  /clearance exceeds the detected height itself/.test(row) && /thr > hDet/.test(row));
check("an athlete-confirmed flight opts out — a human read the contacts, no line to correct for",
  /correction NOT applied — contact frames were marked by the athlete/.test(row)
  && /hFromFlight = hDet;\s*\/\/ a human marked the contact frames/.test(src));
check("the scored flight is the corrected one on the automatic path, the raw one when confirmed",
  /tFlightTrue = manualConfirm \? tFlight : \(correctedFlightSec\(tFlight, thr\) \?\? tFlight\)/.test(src)
  && /jumpH = flightHeightM\(tFlightTrue\) \?\? 0;/.test(src));
check("takeoff velocity rides the same corrected flight the height came from",
  /g \* tFlightTrue \/ 2/.test(src));
check("the flight breakdown rows use the same correction as the score — breakdown and score can never disagree",
  /const hF = flightHeightM\(correctedFlightSec\(tf, thr\)\) \?\? 0;/.test(src));
check("both tabs that report a flight height apply and disclose the same correction",
  (src.match(/\["Takeoff clearance line"/g) || []).length === 2 && /identical closed-form model to the Jump tab/.test(src));
check("the burpee tab reuses the shared threshold and corrects every rep and the fallback height",
  (() => {
    const b = src.slice(src.indexOf("function analyzeBurpee("), src.indexOf("function analyzePushUp("));
    return /flightThrM\(cfg\.heightCm\)/.test(b) && /correctedFlightSec\(tFlight, thrA\)/.test(b)
      && /correctedFlightSec\(tf, thrA\)/.test(b) && /correctedFlightSec\(flightMed, thrA\)/.test(b);
  })());
check("the row also speaks when nothing was measured, instead of quoting a correction for nothing",
  /nothing to correct/.test(row));

console.log(fails ? `\n${fails}/${ran} FAILED` : `\n${ran}/${ran} flight-model checks passed`);
process.exit(fails ? 1 : 0);
