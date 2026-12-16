/* Regression tests for takeoff/landing event reporting (athlete-reviewed findings).
   Run:  node tests/jump.test.mjs   (exits non-zero on any failure)

   Field review caught three invisible-to-squat-suite bugs: the landing was
   guessed from a velocity trough instead of the first foot-down frame, knee
   "absorption" read the LAST AIRBORNE tuck (the opposite of what absorbs ground
   force), and a clip that ends mid-air scored a fabricated landing anyway.
   These tests pin the fixed contract: the report names the takeoff and landing
   FRAMES it used, absorption is the knee flexion in the 0.35 s AFTER touchdown,
   and every event that is not on camera comes back an honest null. */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, "..", "app.js"), "utf8");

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

const LM = {
  NOSE: 0, L_EAR: 7, R_EAR: 8, L_SHO: 11, R_SHO: 12, L_ELB: 13, R_ELB: 14, L_WRI: 15, R_WRI: 16,
  L_HIP: 23, R_HIP: 24, L_KNE: 25, R_KNE: 26, L_ANK: 27, R_ANK: 28,
  L_HEE: 29, R_HEE: 30, L_FOO: 31, R_FOO: 32
};

const CONSTANTS = /^(?:const|let)\s+(mid|dist|med|avg|FOOT_PTS|LB_PER_KG|CM_PER_IN|KG_PER_LB|GRAV|flightThrM)\b/;
const FNS = ["function ang(a, b, c)", "function smooth(a, w = 5)", "function footLowY(pts)",
             "function flightHeightM(tFlightSec)", "function correctedFlightSec(tDetSec, clearanceM)", "function clearanceBiasM(thrM, tFlightSec)",
             "function subFrameEdge(samples, trace, a, b, level)",
             "function bodyScale(samples, heightCm)", "function ramp(x, pts)",
             "function formDrift(vals, opts)", "function loadExpectedAdjust(cfg)",
             "function analyzeJump(samples, cfg)", "function jumpFeedback(s, m)",
             "function jumpPerspective(cm, cfg, bench, levelExp)"];
const body = [
  ...src.split("\n").filter(l => CONSTANTS.test(l)),
  grab("const SPORT_BENCH = {"),
  ...FNS.map(grab),
  "return { analyzeJump };"
].join("\n");
const { analyzeJump } = new Function("LM", "trimMetrics", "showIn", "showCm",
  "clamp01", "cmToIn", "showLb", "samplesInfo", "MODEL_NAME", "srcVideo", '"use strict";' + body)
  (LM, () => [], cm => (cm / 2.54).toFixed(1) + " in", cm => cm.toFixed(1) + " cm",
   x => Math.max(0, Math.min(1, x)), cm => cm / 2.54, kg => (kg * 2.205).toFixed(0) + " lb", null, "test-model",
   { videoWidth: 640, videoHeight: 480 });

const P = (x, y) => ({ x, y, v: 1 });
function squatPose(hipY, bend) {
  const p = Array.from({ length: 33 }, () => P(0, 0));
  const shoY = hipY - 120, ankY = 280;
  p[LM.NOSE] = P(100, shoY - 30);
  p[LM.L_SHO] = P(98, shoY); p[LM.R_SHO] = P(102, shoY);
  p[LM.L_ELB] = P(98, shoY + 40); p[LM.R_ELB] = P(102, shoY + 40);
  p[LM.L_WRI] = P(98, shoY + 78); p[LM.R_WRI] = P(102, shoY + 78);
  p[LM.L_HIP] = P(98, hipY); p[LM.R_HIP] = P(102, hipY);
  p[LM.L_KNE] = P(98 + 24 * bend, (hipY + ankY) / 2); p[LM.R_KNE] = P(102 + 24 * bend, (hipY + ankY) / 2);
  p[LM.L_ANK] = P(98, ankY); p[LM.R_ANK] = P(102, ankY);
  p[LM.L_HEE] = P(94, ankY + 6); p[LM.R_HEE] = P(106, ankY + 6);
  p[LM.L_FOO] = P(112, ankY + 4); p[LM.R_FOO] = P(118, ankY + 4);
  return p;
}

/* ---- clips -------------------------------------------------------------
   Standing 0–2.0 s, whole-body ballistic flight 2.0–2.7 s (EVERY landmark rises,
   so the feet genuinely clear the flight line — 60 px ≈ 44 cm of rise), then
   grounded landing frames to 3.3 s. Landing poses are built from the intended
   KNEE ANGLE: two 40 px leg segments (matching standing hip→ankle), ankles
   pinned at the standing floor line so the feet read grounded, knee forward as
   in a real landing squat. */
const LEG = 40;
function landPose(kneeDeg) {
  const p = Array.from({ length: 33 }, () => P(0, 0));
  const A = kneeDeg * Math.PI / 180;
  const d = 2 * LEG * Math.sin(A / 2);
  const ank = { x: 98, y: 280 };
  const hip = { x: ank.x - 6, y: ank.y - Math.sqrt(d * d - 36) };
  const mid = { x: (hip.x + ank.x) / 2, y: (hip.y + ank.y) / 2 };
  const cw = Math.hypot(ank.x - hip.x, ank.y - hip.y);
  const perp = { x: (ank.y - hip.y) / cw, y: -(ank.x - hip.x) / cw };
  const sag = LEG * Math.cos(A / 2);
  const knee = { x: mid.x + perp.x * sag, y: mid.y + perp.y * sag };
  const shoY = hip.y - 118;
  p[LM.NOSE] = P(hip.x + 4, shoY - 30);
  p[LM.L_SHO] = P(hip.x - 2, shoY); p[LM.R_SHO] = P(hip.x + 2, shoY);
  p[LM.L_EAR] = P(hip.x + 2, shoY - 18); p[LM.R_EAR] = P(hip.x + 6, shoY - 18);
  p[LM.L_ELB] = P(hip.x + 8, shoY + 38); p[LM.R_ELB] = P(hip.x + 12, shoY + 38);
  p[LM.L_WRI] = P(hip.x + 14, shoY + 74); p[LM.R_WRI] = P(hip.x + 18, shoY + 74);
  p[LM.L_HIP] = P(hip.x, hip.y); p[LM.R_HIP] = P(hip.x + 4, hip.y);
  p[LM.L_KNE] = P(knee.x, knee.y); p[LM.R_KNE] = P(knee.x + 4, knee.y);
  p[LM.L_ANK] = P(ank.x, ank.y); p[LM.R_ANK] = P(ank.x + 4, ank.y);
  p[LM.L_HEE] = P(ank.x - 4, ank.y + 6); p[LM.R_HEE] = P(ank.x + 8, ank.y + 6);
  p[LM.L_FOO] = P(ank.x + 14, ank.y + 4); p[LM.R_FOO] = P(ank.x + 20, ank.y + 4);
  return p;
}
function makeClip(kneeDeg, { land = true } = {}) {
  const f = [];
  for (let t = 0; t < 2.0; t += 1 / 30) f.push({ t, pts: squatPose(200, 0) });
  const endT = land ? 2.7 : 2.55;                       // no-land clip: ENDS mid-flight, feet still well above the line
  for (let t = 2.0; t < endT; t += 1 / 30) {
    const lift = Math.sin(Math.PI * (t - 2.0) / 0.7) * 60;
    f.push({ t, pts: squatPose(200, 0).map(pt => ({ ...pt, y: pt.y - lift })) });
  }
  if (land) for (let t = 2.7; t < 3.3; t += 1 / 30) f.push({ t, pts: landPose(kneeDeg) });
  return f;
}

let fails = 0;
const check = (name, cond, got) => {
  console.log((cond ? "PASS  " : "FAIL  ") + name + (cond ? "" : `   got: ${got}`));
  if (!cond) fails++;
};
const CFG = p => ({ heightCm: 175, view: "side", timeScale: 1, bodyweightKg: 60, loadKg: 0, sport: "general", level: "recreational", ...p });
const rowVal = (rep, re) => { const m = rep.metrics.find(r => re.test(r[0])); return m && m[1]; };

/* 1. The report names the takeoff and landing FRAMES it used, and they are the
   frames where the feet actually leave / return to the flight line.
   Clip truth: airborne frames 62–79 (arc crosses the line between frames), so
   the reported takeoff frame is 62 and the landing frame 80, ±2 frames of
   scale slop. Landing-to-takeoff order and the sub-frame gap are pinned too. */
{
  const rep = analyzeJump(makeClip(125), CFG({}));
  const to = parseInt(rowVal(rep, /^Takeoff frame/i)), ld = parseInt(rowVal(rep, /^Landing frame/i));
  check("takeoff frame row exists and parses to a frame number", Number.isFinite(to), rowVal(rep, /^Takeoff frame/i));
  check("landing frame row exists and parses to a frame number", Number.isFinite(ld), rowVal(rep, /^Landing frame/i));
  check(`takeoff frame is the first airborne frame (${to} vs truth 62)`, to >= 60 && to <= 64, to);
  check(`landing frame is the first grounded frame after flight (${ld} vs truth 80)`, ld >= 78 && ld <= 82, ld);
  check("takeoff comes before landing", to < ld, `${to} → ${ld}`);
  check("height was actually scored from a validated flight",
    String(rowVal(rep, /^Jump height/i)) !== "Unavailable — review takeoff & landing" && rep.score !== null,
    `${rowVal(rep, /^Jump height/i)} / score ${rep.score}`);
  const gap = rep.ev.landT - rep.ev.takeoffT;
  check("sub-frame flight gap matches the clip's ~0.6 s arc", gap > 0.5 && gap < 0.7, gap.toFixed(3));
}

/* 2. Knee absorption is the flexion AFTER touchdown — not the airborne tuck.
   The landing rules are approach-jump cues (field use: volleyball spikes), so
   the feedback checks run with that sport; the metric row is universal. */
{
  const stiff = analyzeJump(makeClip(165), CFG({ sport: "basketball" }));
  const sDeg = parseFloat(rowVal(stiff, /absorption/i));
  check("stiff landing: absorption row reads the post-contact knee (>150°)",
    Number.isFinite(sDeg) && sDeg > 150, rowVal(stiff, /absorption/i));
  check("stiff landing: warned as stiff-legged",
    stiff.feedback.some(f => f.area === "Landing" && f.level === "warn" && /stiff/i.test(f.tip)),
    JSON.stringify(stiff.feedback.filter(f => f.area === "Landing").map(f => f.level + ":" + f.tip.slice(0, 40))));

  const crumple = analyzeJump(makeClip(70), CFG({ sport: "basketball" }));
  const cDeg = parseFloat(rowVal(crumple, /absorption/i));
  check("collapse landing: absorption row reads the folded knee (<100°)",
    Number.isFinite(cDeg) && cDeg < 100, rowVal(crumple, /absorption/i));
  check("collapse landing: named as a collapse warning (not the old silent ok)",
    crumple.feedback.some(f => f.area === "Landing" && f.level === "warn" && /collaps/i.test(f.tip)),
    JSON.stringify(crumple.feedback.filter(f => f.area === "Landing").map(f => f.level + ":" + f.tip.slice(0, 40))));

  const soft = analyzeJump(makeClip(125), CFG({ sport: "basketball" }));
  const softL = soft.feedback.filter(f => f.area === "Landing");
  check("soft landing (~125°): graded positive, no warning",
    softL.some(f => f.level === "good") && !softL.some(f => f.level === "warn"),
    JSON.stringify(softL.map(f => f.level + ":" + f.tip.slice(0, 40))));
}

/* 3. A clip that ends before touchdown fabricates NOTHING: no landing frame,
   no absorption number, no graded landing — the report says it is not on
   camera in every place the answer would have lived. */
{
  const rep = analyzeJump(makeClip(125, { land: false }), CFG({ sport: "basketball" }));
  const ldRow = rowVal(rep, /^Landing frame/i);
  check("no touchdown on camera: landing frame row is an honest null",
    typeof ldRow === "string" && /not on camera/i.test(ldRow), ldRow);
  const absRow = rowVal(rep, /absorption/i);
  check("no touchdown on camera: absorption row is an honest null",
    typeof absRow === "string" && /not visible/i.test(absRow), absRow);
  check("no touchdown on camera: landing feedback says so instead of grading the last mid-air frame",
    rep.feedback.some(f => f.area === "Landing" && /not on camera/i.test(f.tip)),
    JSON.stringify(rep.feedback.filter(f => f.area === "Landing").map(f => f.tip.slice(0, 50))));
  check("no touchdown on camera: no landing praise or blame anywhere",
    !rep.feedback.some(f => f.area === "Landing" && (f.level === "good" || f.level === "warn")),
    JSON.stringify(rep.feedback.filter(f => f.area === "Landing").map(f => f.level)));
}

/* 4. The metric row itself survives on a plain jump-squat (no approach sport):
   absorption is universal measurement, the coaching cue is the approach one. */
{
  const rep = analyzeJump(makeClip(125), CFG({}));
  check("absorption row is present for non-approach jump squats too",
    Number.isFinite(parseFloat(rowVal(rep, /absorption/i))), rowVal(rep, /absorption/i));
}

console.log(fails ? `\n${fails} CHECK(S) FAILED` : "\nall jump checks passed");
process.exit(fails ? 1 : 0);
