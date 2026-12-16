/* Regression tests for the flight-time model (v0.9.20 — workbook Task 1, plus the
   clearance correction APPLIED on the Jump tab and deliberately REPORTED-ONLY on Burpee).

   The manuscript's complaint about the published apps was that two modes computed jump
   height differently and nobody could tell which one a number came from. Section 1 holds
   the shipped code to that acceptance check: ONE formula, ONE constant, every call site
   agreeing. Sections 3-4 hold the clearance question to the next step: the closed form
   T = √(t_d² + 8c/g), whose exact height cost is one clearance, applied where its
   downstream calibrations were checked (Jump), withheld where they were not (Burpee), and
   PRINTED in both places so a reader can always tell which ruler made the number.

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
  for (const clr of [0.05, 0.065, 0.0765, 0.09]) pairs.push([t, clr, flightHeightM(correctedFlightSec(t, clr)) - flightHeightM(t), clr]);
}
check("corrected − uncorrected is EXACTLY the clearance, for every realistic flight and clearance",
  pairs.every(([, , diff, clr]) => near(diff, clr, 1e-12)),
  pairs.slice(0, 2).map(a => `${a[0]}s/${a[1]}m: +${(a[2] * 100).toFixed(2)} cm`).join("  "));
check("and the figure the app prints as the correction is that same clearance",
  pairs.every(([, clr, diff]) => near(diff, clearanceBiasM(clr, 0.4), 1e-12)));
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

/* ---- 4 · APPLIED on the Jump tab, with the uncorrected figure printed beside it ---- */
const jumpRow = src.slice(src.indexOf('["Takeoff clearance line"'), src.indexOf('["Countermovement depth"'));
check("the clearance question is answered in the report, next to the height", jumpRow.length > 200);
check("it says the correction is applied and prints the uncorrected height beside it",
  /APPLIED \(uncorrected height would be \$\{/.test(jumpRow));
check("it gives the time the clock loses at each end, which is the part the athlete can check",
  /puts back about \$\{Math\.round/.test(jumpRow));
check("it shows the closed form in the report itself", /T = √\(t² \+ 8c\/g\)/.test(jumpRow));
check("it states the model's assumptions and its residue's direction: over-correction, hip-rise guard",
  /forefoot landing/.test(jumpRow) && /OVER-correction/.test(jumpRow) && /Height A\/B check is the guard/.test(jumpRow));
check("it warns when the clearance exceeds the detected height itself",
  /clearance exceeds the detected height itself/.test(jumpRow) && /thr > hDet/.test(jumpRow));
check("an athlete-confirmed flight opts out — a human read the contacts, no line to correct for",
  /correction NOT applied — contact frames were marked by the athlete/.test(jumpRow)
  && /hFromFlight = hDet;\s*\/\/ a human marked the contact frames/.test(src));
check("the scored flight is the corrected one on the automatic path, the raw one when confirmed",
  /tFlightTrue = manualConfirm \? tFlight : \(correctedFlightSec\(tFlight, thr\) \?\? tFlight\)/.test(src)
  && /jumpH = flightHeightM\(tFlightTrue\) \?\? 0;/.test(src));
check("takeoff velocity rides the same corrected flight the height came from",
  /g \* tFlightTrue \/ 2/.test(src));
check("the flight breakdown rows use the same correction as the score — breakdown and score can never disagree",
  /const hF = flightHeightM\(correctedFlightSec\(tf, thr\)\)/.test(src));
check("the A/B agreement guard compares the corrected height to the hip rise, not the deliberately-low one",
  /hFromFlight > hipRise \* 0\.45 && hFromFlight < hipRise \* 2\.2/.test(src)
  && /hFromFlight = flightHeightM\(correctedFlightSec\(tFlight, thr\)\)/.test(src));
check("the row also speaks when nothing was measured, instead of quoting a correction for nothing",
  /nothing to correct/.test(jumpRow));

/* ---- 5 · and DELIBERATELY NOT applied on Burpee, with the reason named ---- */
const burpRow = src.slice(src.lastIndexOf('["Takeoff clearance line"'), src.indexOf('["Jump height (hips actually rose)"'));
const burpCode = src.slice(src.indexOf("function analyzeBurpee("), src.indexOf("function analyzePushUp("));
check("both tabs answer the clearance question — no mode stays silent about a bias it computes",
  (src.match(/\["Takeoff clearance line"/g) || []).length === 2);
check("the Burpee row says plainly that the correction is NOT applied there",
  /NOT applied here — the heights above read low by that much/.test(burpRow));
check("and it names the two calibrations that forced the deferral, not a vague hedge",
  /agreement gate/.test(burpRow) && /inch ramp\s+anchors|inch ramp anchors/.test(burpRow) && /v0\.9\.17/.test(burpRow));
check("it also says the two tabs are therefore different rulers, so nobody pools them",
  /Jump height and a Burpee flight-time height are different rulers/.test(burpRow)
  && /rules stamp/.test(burpRow));
check("the Burpee analyzer really does NOT correct its per-rep, median, or stray-flight heights",
  /const h = flightHeightM\(tFlight\);/.test(burpCode)
  && !/correctedFlightSec\(tFlight, thrA\)/.test(burpCode) && !/correctedFlightSec\(tf, thrA\)/.test(burpCode));
check("the stray-flight call site is marked, so the deferred half cannot quietly skip it",
  /NOTE for whoever lands the deferred burpee correction/.test(burpCode));
check("the Burpee tab still shares the ONE threshold and the ONE height function",
  /flightThrM\(cfg\.heightCm\)/.test(burpCode) && /flightHeightM\(/.test(burpCode));
check("applying a scoring-relevant correction moved the rules stamp, so old histories do not mix",
  /const RULES_VERSION = "rules-0\.9\.6"/.test(src) && /const APP_VERSION = "0\.9\.2[12]/.test(src));

console.log(fails ? `\n${fails}/${ran} FAILED` : `\n${ran}/${ran} flight-model checks passed`);
process.exit(fails ? 1 : 0);
