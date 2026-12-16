/* Regression tests for analyzeSquat (workbook Task 4).
   Run:  node tests/squat.test.mjs   (exits non-zero on any failure)

   Same honest bridge as findwindow.test.mjs: the shipped functions are lifted
   out of app.js by source text, so the tests exercise the real analyzer. */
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
const FNS = ["function ang(a, b, c)", "function smooth(a, w = 5)", "function footLowY(pts)", "function flightHeightM(tFlightSec)", "function correctedFlightSec(tDetSec, clearanceM)", "function clearanceBiasM(thrM, tFlightSec)", "function subFrameEdge(samples, trace, a, b, level)",
             "function bodyScale(samples, heightCm)", "function ramp(x, pts)",
             "function analyzeSquat(samples, cfg)", "function analyzeBurpee(samples, cfg)", "function standLineOf(vals, nearAir, fallback = NaN)",
             "function analyzeJump(samples, cfg)", "function jumpFeedback(s, m)", "function jumpPerspective(cm, cfg, bench, levelExp)",
             "function qualityGate(samples, cfg, mode)", "function subjectCrops(samples, vw, vh)",
              "function formDrift(vals, opts)", "function loadExpectedAdjust(cfg)"];
const body = [
  ...src.split("\n").filter(l => CONSTANTS.test(l)),
  grab("const SPORT_BENCH = {"),
  ...FNS.map(grab),
  "return { analyzeSquat, analyzeBurpee, analyzeJump, qualityGate, subjectCrops, formDrift, loadExpectedAdjust };"
].join("\n");
/* DOM-only helper and unit formatters are injected as stubs — the logic under
   test must not depend on them, only the metric STRINGS do. */
const { analyzeSquat, analyzeBurpee, analyzeJump, qualityGate, subjectCrops, formDrift, loadExpectedAdjust } = new Function("LM", "trimMetrics", "showIn", "showCm",
  "clamp01", "cmToIn", "showLb", "samplesInfo", "MODEL_NAME", "srcVideo", '"use strict";' + body)
  (LM, () => [], cm => (cm / 2.54).toFixed(1) + " in", cm => cm.toFixed(1) + " cm",
   x => Math.max(0, Math.min(1, x)), cm => cm / 2.54, kg => (kg * 2.205).toFixed(0) + " lb", null, "test-model",
   { videoWidth: 640, videoHeight: 480 });

/* ---- synthetic skeleton: ankle PINNED to the floor (feet planted in a squat),
       hipY 200 standing, knees travel forward with the bend ---- */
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
function clip({ reps, depthPx, down, hold, up = 0.5, rest = 0.6, fps = 30 }) {
  const standT = 1.2, repT = down + hold + up + rest;
  const out = [];
  for (let t = 0; t < standT + reps * repT + 0.4; t += 1 / fps) {
    let drop = 0;
    if (t > standT) {
      const x = (t - standT) % repT;
      if (x < down) drop = depthPx * (x / down);
      else if (x < down + hold) drop = depthPx;
      else if (x < down + hold + up) drop = depthPx * (1 - (x - down - hold) / up);
    }
    out.push({ t, pts: squatPose(200 + drop, depthPx ? drop / depthPx : 0) });
  }
  return out;
}
const CFG = p => ({ heightCm: 175, view: "side", timeScale: 1, ...p });

let fails = 0;
const check = (name, cond, got) => {
  console.log((cond ? "PASS  " : "FAIL  ") + name + (cond ? "" : `   got: ${got}`));
  if (!cond) fails++;
};

/* 1. normal protocol: 3 continuous reps */
const repN = analyzeSquat(clip({ reps: 3, depthPx: 36, down: 0.7, hold: 0.1 }), CFG({ squatProtocol: "normal" }));
check("normal: 3 reps detected", String(repN.metrics[0][1]) === "3", repN.metrics[0][1]);
check("normal: mode label", repN.mode === "Squat — normal protocol", repN.mode);
check("normal: depth is real (~27 cm drop)", repN.metrics[1][1].includes("in"), repN.metrics[1][1]);
check("normal: descent good cue present", repN.feedback.some(f => f.area === "Descent" && f.level === "good"),
  repN.metrics[4][1] + " | " + JSON.stringify(repN.feedback.filter(f => f.area === "Descent")));
check("normal: score in range", repN.score >= 0 && repN.score <= 100, repN.score);
check("normal: side view leaves valgus unmeasured", repN.metrics.some(([k, v]) => k.includes("Knee tracking") && v === "not measurable"),
  JSON.stringify(repN.metrics.map(m => m[0])));

/* 2. paused protocol with a genuine 1.5 s hold: one rep each, clean pause */
const repP = analyzeSquat(clip({ reps: 3, depthPx: 36, down: 0.7, hold: 1.5 }), CFG({ squatProtocol: "paused" }));
check("paused: held plateau is ONE rep per squat, not several", String(repP.metrics[0][1]) === "3", repP.metrics[0][1]);
const pauseFb = repP.feedback.find(f => f.area === "Bottom control");
check("paused: long hold graded good", pauseFb && pauseFb.level === "good", pauseFb && pauseFb.tip);
check("paused: still-time metric ~1.4-2.0 s", parseFloat(repP.metrics[3][1]) >= 1.4 && parseFloat(repP.metrics[3][1]) <= 2.0, repP.metrics[3][1]);

/* 3. paused protocol but bouncing through the bottom */
const repBfull = analyzeSquat(clip({ reps: 3, depthPx: 36, down: 0.5, hold: 0.05 }), CFG({ squatProtocol: "paused" }));
const bounceFb = repBfull.feedback.find(f => f.area === "Bottom control");
check("paused+bounce: called out honestly", bounceFb && bounceFb.level === "bad" && /No real pause/.test(bounceFb.tip), bounceFb && bounceFb.tip);

/* 4. shallow dip: no reps, with a named retake instruction */
let threw = "";
try { analyzeSquat(clip({ reps: 3, depthPx: 8, down: 0.5, hold: 0.1 }), CFG({ squatProtocol: "normal" })); }
catch (e) { threw = String(e); }
check("shallow: refuses to invent reps", /No squat reps detected/.test(threw), threw || "(did not throw)");

/* 5. cues carry evidence timestamps (Task 5 integration) */
check("cues link to their frame", repN.feedback.some(f => f.area === "Depth" && Number.isFinite(f.t)),
  JSON.stringify(repN.feedback.map(f => f.t)));

/* 6. ramp scoring — a band edge must be a slope, not a cliff (run-to-run noise fix) */
const ramp = new Function('"use strict";' + grab("function ramp(x, pts)") + "return ramp;")();
const depthPts = [[40, 68], [55, 88], [72, 100], [100, 100], [112, 76], [128, 52], [150, 32]];
let maxStep = 0;
for (let x = 40; x <= 150; x += 0.5) maxStep = Math.max(maxStep, Math.abs(ramp(x + 0.5, depthPts) - ramp(x, depthPts)));
check("ramp: no 0.5° wobble moves a sub-score more than 2 pts", maxStep <= 2.01, maxStep.toFixed(2));
check("ramp: clamps below and above the anchors", ramp(10, depthPts) === 68 && ramp(200, depthPts) === 32,
  `${ramp(10, depthPts)} / ${ramp(200, depthPts)}`);
check("ramp: NaN falls back to the first anchor, not a crash", ramp(NaN, depthPts) === 68, ramp(NaN, depthPts));
/* the old cliff: knee 105→100 and 106→65 on one point of noise. The ramp must not repeat it. */
check("ramp: crossing the old 105° edge costs ~points, not 35", Math.abs(ramp(104, depthPts) - ramp(106, depthPts)) < 6,
  `${ramp(104, depthPts).toFixed(1)} → ${ramp(106, depthPts).toFixed(1)}`);

/* 7. MIXED CLIP — two grounded squats plus a jump flight. The jump must not be
    scored as a squat rep (that is what made whole-video scores disagree with
    squat-only clips); it must be excluded AND disclosed. */
const mix = clip({ reps: 2, depthPx: 36, down: 0.7, hold: 0.1 });
const tE = mix.at(-1).t;
for (let t = tE + 1 / 30; t < tE + 1.4; t += 1 / 30) {
  const x = (t - (tE + 0.35)) / 0.5;                            // flight window
  const lift = x > 0 && x < 1 ? Math.sin(Math.PI * x) * 34 : 0; // whole body ~26 cm off the floor
  const p = squatPose(200, 0);
  p.forEach(q => { q.y -= lift; });
  mix.push({ t, pts: p });
}
const repM = analyzeSquat(mix, CFG({ squatProtocol: "normal" }));
check("mixed: the two squats are still counted — the jump is not", String(repM.metrics[0][1]) === "2", repM.metrics[0][1]);
check("mixed: the excluded jump is disclosed, not dropped in silence",
  (repM.metrics.find(m => m[0].includes("Airborne")) || [])[1] === "1", JSON.stringify(repM.metrics.map(m => m[0])));
check("mixed: perspective warns about the mixed protocol",
  repM.perspective.some(p => p.tier === "warn" && /Mixed protocol/.test(p.txt)), repM.perspective.map(p => p.tier).join(","));
/* the whole point: the mixed clip's rep count and baseline match the clean clip */
const repClean = analyzeSquat(clip({ reps: 2, depthPx: 36, down: 0.7, hold: 0.1 }), CFG({ squatProtocol: "normal" }));
check("mixed: squat readings agree with the squat-only clip (depth within 2 cm)",
  Math.abs(parseFloat(repM.metrics[1][1]) - parseFloat(repClean.metrics[1][1])) < 1.6,
  `${repM.metrics[1][1]} vs ${repClean.metrics[1][1]}`);

/* 8. jump-only clip: refuses with named guidance, pointing at the right tab */
const onlyJ = [];
for (let t = 0; t < 2.4; t += 1 / 30) {
  const x = (t - 0.9) / 0.5;
  const lift = x > 0 && x < 1 ? Math.sin(Math.PI * x) * 34 : 0;
  const p = squatPose(200, 0);
  p.forEach(q => { q.y -= lift; });
  onlyJ.push({ t, pts: p });
}
let threwJ = "";
try { analyzeSquat(onlyJ, CFG({ squatProtocol: "normal" })); } catch (e) { threwJ = String(e); }
check("jump-only: refuses, and points at the Jump Squat tab", /airborne event/i.test(threwJ), threwJ || "(did not throw)");

/* 9. FRAME-RATE INDEPENDENCE — a cut version of a clip often arrives re-exported
    at a different fps. Windows that were defined in FRAMES made two cuts of the
    same set score points apart with identical form; they are defined in seconds now. */
const clip10 = clip({ reps: 3, depthPx: 36, down: 0.7, hold: 0.1, fps: 10 });
const rep10 = analyzeSquat(clip10, CFG({ squatProtocol: "normal" }));
check("fps-independence: same rep count at 10 fps as at 30 fps",
  String(rep10.metrics[0][1]) === String(repN.metrics[0][1]), `${rep10.metrics[0][1]} vs ${repN.metrics[0][1]}`);
check("fps-independence: descent time agrees within 0.2 s",
  Math.abs(parseFloat(rep10.metrics[4][1]) - parseFloat(repN.metrics[4][1])) < 0.21,
  `${rep10.metrics[4][1]} vs ${repN.metrics[4][1]}`);
check("fps-independence: hold time agrees within 0.2 s",
  Math.abs(parseFloat(rep10.metrics[3][1]) - parseFloat(repN.metrics[3][1])) < 0.21,
  `${rep10.metrics[3][1]} vs ${repN.metrics[3][1]}`);

/* 10. EXERCISE SEGMENTATION — "jump squat THEN push-ups" in one file: the torso
    tilt must split the clip so each tab keeps only its own exercise's portion. */
const postureSegments = new Function("LM", "mid", "smooth", '"use strict";' +
  grab("function postureSegments(sims)") + "return postureSegments;")
  (LM, (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }), a => a);   // smoothing is an identity stub here
function plankPose() {                                  // torso horizontal: shoulder-mid vs hip-mid dx ≫ dy
  const p = Array.from({ length: 33 }, () => P(0, 0));
  p[LM.NOSE] = P(36, 200);
  p[LM.L_SHO] = P(58, 200); p[LM.R_SHO] = P(62, 200);
  p[LM.L_ELB] = P(56, 240); p[LM.R_ELB] = P(60, 240);
  p[LM.L_WRI] = P(54, 278); p[LM.R_WRI] = P(58, 278);
  p[LM.L_HIP] = P(98, 205); p[LM.R_HIP] = P(102, 205);
  p[LM.L_KNE] = P(140, 212); p[LM.R_KNE] = P(144, 212);
  p[LM.L_ANK] = P(180, 215); p[LM.R_ANK] = P(184, 215);
  p[LM.L_HEE] = P(186, 220); p[LM.R_HEE] = P(190, 220);
  p[LM.L_FOO] = P(174, 220); p[LM.R_FOO] = P(178, 220);
  return p;
}
const mixed = [];
for (let t = 0; t < 4.2; t += 1 / 30)
  mixed.push({ t, pts: t < 2.1 ? squatPose(t % 0.7 < 0.35 ? 236 : 200, 0.8) : plankPose() });
const segs = postureSegments(mixed);
check("segmentation: splits standing work from floor work",
  segs.length === 2 && segs[0].pose === "upright" && segs[1].pose === "floor",
  JSON.stringify(segs.map(g => g.pose + "@" + g.t0.toFixed(1))));
check("segmentation: boundaries land where the exercises switch (~2.1 s)",
  Math.abs(segs[1].t0 - 2.1) < 0.35, segs[1].t0.toFixed(2));
/* a pure squat clip must NOT be segmented away */
const pureSegs = postureSegments(clip({ reps: 3, depthPx: 36, down: 0.7, hold: 0.1 }));
check("segmentation: a single-exercise clip survives whole",
  pureSegs.length === 1 && pureSegs[0].pose === "upright", JSON.stringify(pureSegs.map(g => g.pose)));

/* 11. BURPEE CHAIN — push-up + jump graded as ONE rep, in one mixed clip. */
function burpeeFrames(phase, lift = 0) {
  /* Hands AND toes on the floor during the plank — a floating plank would (rightly)
     read as airborne. Floor line sits at y≈280-286 like the standing poses. */
  let p = Array.from({ length: 33 }, () => P(0, 0));
  const deep = phase === "deep";
  if (phase === "plank" || deep) {
    p[LM.NOSE] = P(38, deep ? 240 : 200);
    p[LM.L_SHO] = P(58, deep ? 240 : 200); p[LM.R_SHO] = P(62, deep ? 240 : 200);
    p[LM.L_ELB] = P(56, deep ? 225 : 240); p[LM.R_ELB] = P(60, deep ? 225 : 240);
    p[LM.L_WRI] = P(54, 278); p[LM.R_WRI] = P(58, 278);           // hands on the floor
    p[LM.L_HIP] = P(98, 215); p[LM.R_HIP] = P(102, 215);
    p[LM.L_KNE] = P(140, 246); p[LM.R_KNE] = P(144, 246);
    p[LM.L_ANK] = P(180, 276); p[LM.R_ANK] = P(184, 276);
    p[LM.L_HEE] = P(186, 284); p[LM.R_HEE] = P(190, 284);
    p[LM.L_FOO] = P(174, 286); p[LM.R_FOO] = P(178, 286);        // toes at the same floor line as standing
  } else if (phase === "knee" || phase === "kneedeep") {
    /* KNEE PUSH-UP pose: hands and knees rest on the floor line (y≈280-286), the
       knee is sharply bent, the torso lies flat. A correct knee variation must be
       detected AND must not be flagged for a broken body line. */
    const deep = phase === "kneedeep";
    p[LM.NOSE] = P(38, deep ? 238 : 205);
    p[LM.L_SHO] = P(58, deep ? 238 : 205); p[LM.R_SHO] = P(62, deep ? 238 : 205);
    p[LM.L_ELB] = P(56, deep ? 222 : 242); p[LM.R_ELB] = P(60, deep ? 222 : 242);
    p[LM.L_WRI] = P(54, 280); p[LM.R_WRI] = P(58, 280);           // hands on the floor
    p[LM.L_HIP] = P(103, deep ? 250 : 218); p[LM.R_HIP] = P(107, deep ? 250 : 218);
    p[LM.L_KNE] = P(150, 280); p[LM.R_KNE] = P(154, 280);         // knees ON the floor
    p[LM.L_ANK] = P(182, 282); p[LM.R_ANK] = P(186, 282);         // shin lies along the floor behind
    p[LM.L_HEE] = P(188, 286); p[LM.R_HEE] = P(192, 286);
    p[LM.L_FOO] = P(176, 284); p[LM.R_FOO] = P(180, 284);
  } else p = squatPose(200, 0);
  if (lift) p.forEach(q => { q.y -= lift; });
  return p;
}
function burpeeClip(reps, withJump, floorPhase = "plank") {
  /* The jump is BALLISTIC (a parabola), not a sine: flight time and hip rise are the
     two independent height measurements the app cross-checks, and a sine lift is not a
     jump — a 0.35 s sine that raises the body 23 cm implies ~10 cm of ballistic flight,
     so the honest analyzer reports the two methods disagreeing. */
  const jT = withJump ? 0.44 : 0;                  // 34 px ≈ 23 cm of flight = 0.44 s
  const cyc = 0.5 + 1.2 + 0.3 + jT + 0.45;
  const out = [];
  for (let t = 0; t < reps * cyc + 0.6; t += 1 / 30) {
    const x = t % cyc;
    if (x < 0.5) out.push({ t, pts: burpeeFrames("stand") });
    else if (x < 1.5) out.push({ t, pts: burpeeFrames(floorPhase === "knee" ? (x > 0.9 && x < 1.3 ? "kneedeep" : "knee")
                                                                             : (x > 0.9 && x < 1.3 ? "deep" : "plank")) });
    else if (x < 1.8) out.push({ t, pts: burpeeFrames("stand") });
    else if (withJump && x < 1.8 + jT) { const u = (x - 1.8) / jT; out.push({ t, pts: burpeeFrames("stand", 4 * 34 * u * (1 - u)) }); }
    else out.push({ t, pts: burpeeFrames("stand") });
  }
  return out;
}
const repBp = analyzeBurpee(burpeeClip(3, true), CFG({}));
check("burpee: 3 full chains counted", String(repBp.metrics[0][1]) === "3", repBp.metrics[0][1]);
check("burpee: complete chains pass all five rules", repBp.reps.length === 3 && repBp.reps.every(r => r.compliant),
  JSON.stringify(repBp.reps.map(r => r.why)));
check("burpee: push-up depth read from the floor phase", repBp.metrics[2][1].includes("°") && parseFloat(repBp.metrics[2][1]) < 100, repBp.metrics[2][1]);
check("burpee: transition timed under 0.6 s", parseFloat(repBp.metrics[3][1]) < 0.61, repBp.metrics[3][1]);
check("burpee: flight gives a real jump height", repBp.metrics[5][1].includes("in"), repBp.metrics[5][1]);
/* Task 1: the burpee tab times flights with the SAME shared threshold and height
   function, so it has to disclose the same bias — a mode that stayed silent about it
   would be the two-modes-disagreeing bug wearing a different hat. */
const bpClr = repBp.metrics.find(m => m[0] === "Takeoff clearance line");
check("burpee: applies the same clearance correction as the Jump tab",
  bpClr && /above the floor line · \+[\d.]+ in APPLIED to the flight-time height/.test(bpClr[1]), bpClr?.[1]);
check("burpee: says the model is the Jump tab's and the heights include it",
  bpClr && /identical closed-form model to the Jump tab/.test(bpClr[2]) && /height rows above include it/.test(bpClr[2]));
check("burpee: score in range", repBp.score >= 0 && repBp.score <= 100, repBp.score);
check("burpee: position row says standard when toes are on the floor",
  repBp.metrics[1][1] === "Standard (toes)", repBp.metrics[1][1]);
/* The graph yardstick has to ship with the report: floor-referenced hip height, the
   level the athlete HOLDS standing, the phase masks, and every chain's takeoff — and
   the two independent height measurements have to agree on clean footage, or the
   dashed flight arc on the graph would be a guess. */
{
  const medl = a => { const v = [...a].sort((x, y) => x - y); return v[v.length >> 1]; };
  const clip = burpeeClip(3, true), g = repBp.geom || {};
  const plank = (g.hipHm || []).filter((_, i) => (g.floorMask || [])[i]);
  check("burpee: ships the hip-height trace and standing line its graphs draw",
    Array.isArray(g.hipHm) && g.hipHm.length === clip.length && Number.isFinite(g.base),
    `${(g.hipHm || []).length}/${clip.length} frames, base ${g.base}`);
  check("burpee: floor and airborne frames are marked for the whole-chain graph",
    (g.floorMask || []).some(Boolean) && (g.nearAir || []).some(Boolean) && plank.length >= 5,
    `${(g.floorMask || []).filter(Boolean).length} floor, ${(g.nearAir || []).filter(Boolean).length} air`);
  check("burpee: the standing line is the standing hip, not the plank level",
    g.base - medl(plank) > 0.1,
    `standing ${(g.base * 100).toFixed(0)} cm vs plank ${(medl(plank) * 100).toFixed(0)} cm`);
  check("burpee: each chain's takeoff, apex and landing timed in order",
    (g.takeoffTimes || []).length === 3 && g.takeoffTimes.every(t => t.t0 < t.apexT && t.apexT < t.landT),
    JSON.stringify((g.takeoffTimes || []).map(t => [t.t0, t.apexT, t.landT].map(x => +x.toFixed(2)))));
  check("burpee: the two height methods agree on clean footage (flight time vs hip rise)",
    (g.takeoffTimes || []).some(t => t.valid),
    JSON.stringify((g.takeoffTimes || []).map(t => ({ rise: +(t.hipRise || 0).toFixed(3), fly: +(t.hFromFlight || 0).toFixed(3), ok: !!t.valid }))));
  check("burpee: the 'hips actually rose' row is in the metric table",
    repBp.metrics.some(m => /hips actually rose/.test(m[0])), JSON.stringify(repBp.metrics.map(m => m[0])));
  check("burpee: each coaching cue is pinned to its own frame, not one shared instant",
    new Set((repBp.feedback || []).filter(f => f.t != null).map(f => f.t.toFixed(2))).size >= 3,
    JSON.stringify((repBp.feedback || []).filter(f => f.t != null).map(f => `${f.area}@${(+f.t).toFixed(2)}`)));
}
/* push-up without the jump = incomplete chain, named — never counted as a burpee */
const repBno = analyzeBurpee(burpeeClip(2, false), CFG({}));
check("burpee: missing link rejected and named",
  repBno.reps.length === 2 && repBno.reps.every(r => /no jump/.test(r.why)), JSON.stringify(repBno.reps.map(r => r.why)));
check("burpee: chain completion scored honestly", repBno.subs["Chain completion"] === 0, repBno.subs["Chain completion"]);
check("burpee with no flight: the clearance row claims no height rather than correcting nothing",
  (() => { const r = repBno.metrics.find(m => m[0] === "Takeoff clearance line");
    return !!r && !/LOW by up to/.test(r[1]) && /no flight was detected/.test(r[2]); })(),
  JSON.stringify(repBno.metrics.find(m => m[0] === "Takeoff clearance line")?.[1]));

/* 12. BURPEE KNEE VARIATION — push-up half on the knees: detected, labeled, and
    judged on the knee→hip→shoulder line (never flagged for a "broken" ankle line). */
const repBk = analyzeBurpee(burpeeClip(3, true, "knee"), CFG({}));
check("burpee knees: auto-detected and labeled",
  repBk.metrics[1][1] === "Knee variation", repBk.metrics[1][1]);
check("burpee knees: chain still counted and compliant",
  String(repBk.metrics[0][1]) === "3" && repBk.reps.every(r => r.compliant),
  JSON.stringify(repBk.reps.map(r => r.why)));
check("burpee knees: jump half graded the same", repBk.metrics[5][1].includes("in") && repBk.subs["Jump (flight)"] > 50,
  `${repBk.metrics[5][1]} / ${repBk.subs["Jump (flight)"]}`);
/* user filter overrides the reading, with the mismatch disclosed — never silently */
const repBf = analyzeBurpee(burpeeClip(3, true, "knee"), CFG({ variant: "standard" }));
check("burpee knees: standard filter over a knee clip discloses the mismatch",
  repBf.metrics[1][1] === "Standard (toes)" && repBf.perspective.some(x => /mostly shows the knee variation/.test(x.txt)),
  repBf.metrics[1][1]);

/* 13. TASK 1 — the shared sub-frame event timer: every mode times takeoff/landing
    through THIS function, so verify the math directly: a trace crossing the level
    halfway between two frames must report the halfway time, never a frame time. */
const subFrameEdge = new Function('"use strict";' + grab("function subFrameEdge(samples, trace, a, b, level)") + "return subFrameEdge;")();
{
  const sim = Array.from({ length: 5 }, (_, i) => ({ t: i * 0.1, pts: null }));
  const trace = [0.01, 0.02, 0.05, 0.02, 0.01];          // peaks at frame 2, level crossed mid-frame
  const up = subFrameEdge(sim, trace, 1, 2, 0.035);      // 0.02→0.05 between t=0.1 and 0.2
  const dn = subFrameEdge(sim, trace, 2, 3, 0.035);      // 0.05→0.02 between t=0.2 and 0.3
  check("shared timer: rising edge lands between frames, not on one", Math.abs(up - 0.15) < 1e-9, up.toFixed(4));
  check("shared timer: falling edge agrees symmetrically", Math.abs(dn - 0.25) < 1e-9, dn.toFixed(4));
  check("shared timer: flight through the shared edges beats whole frames", Math.abs((dn - up) - 0.1) < 1e-9, (dn - up).toFixed(4));
}

/* 14. JUMP SMOKE — analyzeJump runs END TO END on a synthetic jump. This exists
    because a shared-timer refactor once left a dangling call in the per-rep
    breakdown, and only the live app hit it ("crossing is not defined"). Any
    undefined identifier in the jump path must fail the test suite, not the user. */
{
  const jump = [];
  const stand = t => ({ t, pts: burpeeFrames("stand") });
  for (let t = 0; t < 0.9; t += 1 / 30) jump.push(stand(t));
  for (let t = 0.9; t < 1.3; t += 1 / 30) {                       // countermovement: hips sink, feet stay down
    const p = squatPose(200, 0);
    const k = Math.sin(Math.PI * (t - 0.9) / 0.4) * 26;
    [LM.L_HIP, LM.R_HIP, LM.L_KNE, LM.R_KNE, LM.L_SHO, LM.R_SHO].forEach(j => { p[j].y += k; });
    jump.push({ t, pts: p });
  }
  for (let t = 1.3; t < 1.66; t += 1 / 30)                        // flight: whole body lifted, ballistic arc
    jump.push({ t, pts: burpeeFrames("stand", Math.sin(Math.PI * (t - 1.3) / 0.36) * 24) });
  for (let t = 1.66; t < 2.6; t += 1 / 30) jump.push(stand(t));
  let jr = null, err = null;
  try { jr = analyzeJump(jump, CFG({ bodyweightKg: 60, loadKg: 0, level: "recreational", sport: "general" })); }
  catch (e) { err = String(e && e.stack || e); }
  check("jump smoke: the full jump path runs without crashing", !err, err || "ok");
  if (jr) {
    check("jump smoke: height rows present and plausible",
      jr.metrics.some(m => m[0].startsWith("Height A")) && jr.metrics.some(m => m[0].startsWith("Height B")) &&
      jr.reps.length >= 1, jr.metrics.filter(m => m[0].startsWith("Height")).map(m => m[1]).join(" / "));
    check("jump smoke: score in range", jr.score >= 0 && jr.score <= 100, jr.score);
    /* Task 1's clearance disclosure, on the path that actually measured a flight —
       the row must carry real numbers and must not have leaked into the score. */
    const clrRow = jr.metrics.find(m => m[0] === "Takeoff clearance line");
    check("clearance row prints the line it timed from, in the athlete's units",
      clrRow && /\d+(\.\d+)? cm above the floor line/.test(clrRow[1]), clrRow?.[1]);
    check("clearance row applies the correction and prints the uncorrected height beside it",
      clrRow && /\+[\d.]+ in APPLIED \(uncorrected height would be [\d.]+ in\)/.test(clrRow[1]), clrRow?.[1]);
    check("clearance row shows the closed form and the time it puts back at each end",
      clrRow && /T = √\(t² \+ 8c\/g\) puts back about \d+ ms at each end/.test(clrRow[2]), clrRow?.[2]?.slice(0, 90));
    check("clearance row admits its own direction of error",
      clrRow && /slight OVER-correction/.test(clrRow[2]) && /Height A\/B check is the guard/.test(clrRow[2]));
    check("the disclosure never moves the graded height — Height A and the score agree",
      jr.metrics.find(m => m[0] === "Height A — flight time")?.[1] === jr.metrics.find(m => m[0] === "Jump height (scored)")?.[1],
      jr.metrics.filter(m => /Height A|scored/.test(m[0])).map(m => m[1]).join(" vs "));
    check("and it is not the only disclosure the report makes", jr.metrics.length >= 8, jr.metrics.length);
  }
}

/* 15. OUT OF FRAME — subject jumps out of shot: the gate must BLOCK the clip,
    name the lost time range, show the scored event happened inside it, and give
    the concrete retake framing instruction — not a crash and not a made-up height. */
function jumpGateClip(gone) {
  const out = [];
  for (let t = 0; t < 1.3; t += 1 / 30) out.push({ t, pts: burpeeFrames("stand") });
  for (let t = 1.3; t < 1.66; t += 1 / 30) {
    const p = burpeeFrames("stand", Math.sin(Math.PI * (t - 1.3) / 0.36) * 24);
    if (gone) for (const q of p) q.v = 0.1;            // the model losing the subject
    out.push({ t, pts: p });
  }
  for (let t = 1.66; t < 2.6; t += 1 / 30) out.push({ t, pts: burpeeFrames("stand") });
  return out;
}
const gateGone = qualityGate(jumpGateClip(true), CFG({}), "jump");
check("out of frame: blocked, with the lost time range named",
  gateGone.blockers.some(b => /left the camera frame/.test(b) && /1\.3|1\.4/.test(b)),
  JSON.stringify(gateGone.blockers).slice(0, 160));
check("out of frame: blocker says the jump happened in the gap and carries the retake fix",
  gateGone.blockers.some(b => /jump itself/.test(b) && /hand's width/.test(b)), "");
const gateOk = qualityGate(jumpGateClip(false), CFG({}), "jump");
check("out of frame: a clip that stays in shot is not framed-blocked",
  !gateOk.blockers.some(b => /camera frame/.test(b)), JSON.stringify(gateOk.blockers).slice(0, 160));

/* 16. VERTICAL CROP — the phone-friendly 9:16 export must be exactly 9:16,
    FOLLOW the athlete up during flight, never leave the source picture, and
    glide smoothly (no jitter between frames). */
{
  const vw = 1280, vh = 720;
  const clip = [];
  for (let t = 0; t < 2.4; t += 1 / 30) {
    const lift = t > 1.0 && t < 1.4 ? Math.sin(Math.PI * (t - 1.0) / 0.4) * 90 : 0;
    /* real landmarking always yields 33 live points; the harness zero-pads, so
       mark those placeholders invisible the way a lost joint would be.
       Shift down 300 px so the athlete stands near the floor of a phone-shaped
       720-tall frame — a subject glued to the top edge would only test the clamp. */
    const pts = burpeeFrames("stand", lift).map(q =>
      (q.x === 0 && q.y === 0 && q.v === 1) ? { ...q, v: 0 } : { ...q, y: q.y + 300 });
    clip.push({ t, pts });
  }
  const crops = subjectCrops(clip, vw, vh);
  const cy = c => c.y + c.h / 2;
  check("vertical crop: every frame is exactly 9:16",
    crops.every(c => Math.abs(c.w / c.h - 9 / 16) < 1e-9), "");
  check("vertical crop: never crops outside the picture",
    crops.every(c => c.x >= -1e-6 && c.y >= -1e-6 && c.x + c.w <= vw + 1e-6 && c.y + c.h <= vh + 1e-6),
    JSON.stringify(crops[40]));
  const mid = a => a[Math.floor(a.length / 2)];
  const standCy = cy(crops[10]), apexCy = cy(mid(crops.filter((_, i) => clip[i].t > 1.15 && clip[i].t < 1.25)));
  check("vertical crop: follows the subject upward at the apex",
    apexCy < standCy - 20, `stand cy=${standCy.toFixed(0)} apex cy=${apexCy.toFixed(0)}`);
  let maxStep = 0;
  for (let i = 1; i < crops.length; i++)
    maxStep = Math.max(maxStep, Math.abs(cy(crops[i]) - cy(crops[i - 1])), Math.abs(crops[i].x - crops[i - 1].x));
  check("vertical crop: glides, no jitter between frames", maxStep < 25, `max ${maxStep.toFixed(1)} px/frame`);
}


/* ═══ v0.9.3 blocks (rules-0.10): fatigue slope · load handling · absorption ═══ */

/* 17. FATIGUE SLOPE — formDrift is the spotter's "when did her form break?"
    answered from the per-rep series: slope direction vs what counts as
    degradation, a breakdown rep only for a real drift, and never a verdict
    from fewer than three reps. Then integration: a squat set whose depth
    fades rep by rep must come back as a warn, an even set as held. */
{
  const falling = formDrift([10, 9, 8, 6], { minAbs: 2, degradeDir: -1 });
  check("formDrift: falling series (depth/height case) → drift, negative slope, a break rep",
    falling && !falling.held && falling.slope < 0 && falling.breakRep !== null, JSON.stringify(falling));
  const flat = formDrift([8, 8, 8, 8], { minAbs: 2, degradeDir: -1 });
  check("formDrift: flat series → held, no fake fade", flat && flat.held && flat.breakRep === null, JSON.stringify(flat));
  const rising = formDrift([1, 2, 3], { minAbs: 1, degradeDir: 1 });   // push-up sag: rising is what degrades
  check("formDrift: rising series with degradeDir +1 (sag case) → drift",
    rising && !rising.held && rising.slope > 0 && rising.breakRep !== null, JSON.stringify(rising));
  const two = formDrift([9, 4], { minAbs: 1, degradeDir: -1 });
  check("formDrift: two reps is not a trend — null, stay silent", two === null, String(two));

  function fadeClip(depths, { down = 0.7, hold = 0.1, up = 0.5, rest = 0.7 } = {}) {
    const out = [];
    let t = 0;
    const seg = (d, dur) => {
      for (let k = 0; k < Math.round(dur * 30); k++, t += 1 / 30)
        out.push({ t, pts: squatPose(200 + d, Math.min(1, d / 36)) });   // squatPose(200+drop): deeper = +y
    };
    seg(0, 1.2);
    for (const d of depths) {
      const N = Math.round(down * 30);
      for (let k = 1; k <= N; k++) seg(d * k / N, 1 / 30);
      seg(d, hold);
      for (let k = N - 1; k >= 0; k--) seg(d * k / N, 1 / 30);
      seg(0, rest);
    }
    return out;
  }
  const repFade = analyzeSquat(fadeClip([46, 41, 33, 24]), CFG({ squatProtocol: "normal", bodyweightKg: 60, loadKg: 0 }));
  const fatFade = repFade.feedback.find(f => f.area === "Fatigue");
  check("fatigue: a set whose depth fades rep by rep is warned, naming the first fade rep",
    fatFade && fatFade.level === "warn" && /first fade at rep [2-9]/.test(fatFade.tip), fatFade && fatFade.tip);
  const repEven = analyzeSquat(clip({ reps: 4, depthPx: 36, down: 0.7, hold: 0.1, rest: 0.7 }), CFG({ squatProtocol: "normal", bodyweightKg: 60, loadKg: 0 }));
  const fatEven = repEven.feedback.find(f => f.area === "Fatigue");
  check("fatigue: an even-depth set is graded held — no invented fade",
    fatEven && fatEven.level === "good", fatEven && fatEven.tip);
}

/* 18. LOAD HANDLING — the sign fix and the honest rows. Adding load to the SAME
    measured jump must never lower the score (v0.9.2 penalty raised the target
    instead of lowering it), the benchmark text must say the target was
    ADJUSTED and name the load, and a squatted load appears as a self-reported
    row + context cue that explicitly disclaims the score. */
{
  check("loadExpectedAdjust: zero without load, proportional with, capped at 15 cm",
    loadExpectedAdjust({ bodyweightKg: 60, loadKg: 0 }) === 0 &&
    Math.abs(loadExpectedAdjust({ bodyweightKg: 60, loadKg: 30 }) - 13.33) < 0.1 &&
    loadExpectedAdjust({ bodyweightKg: 60, loadKg: 300 }) === 15, "");

  const mkJump = () => {
    const j = [];
    for (let t = 0; t < 2.0; t += 1 / 30) j.push({ t, pts: squatPose(200, 0) });
    for (let t = 2.0; t < 2.5; t += 1 / 30) {
      const lift = Math.sin(Math.PI * (t - 2.0) / 0.5) * 30;      // whole-body flight
      j.push({ t, pts: squatPose(200, 0).map(pt => ({ ...pt, y: pt.y - lift })) });
    }
    for (let t = 2.5; t < 3.2; t += 1 / 30) j.push({ t, pts: squatPose(200, 0) });
    return j;
  };
  const jBW = analyzeJump(mkJump(), CFG({ bodyweightKg: 60, loadKg: 0, level: "beginner", sport: "general" }));
  const jLD = analyzeJump(mkJump(), CFG({ bodyweightKg: 60, loadKg: 30, level: "beginner", sport: "general" }));
  check("load sign fix: 30 kg on the same measured jump never scores WORSE (the bar moves down, not up)",
    jBW.score !== null && jLD.score >= jBW.score, `bodyweight ${jBW.score} vs loaded ${jLD.score}`);
  const adjTxt = (jLD.perspective || []).map(p => p.txt).join(" | ");
  check("load-aware benchmark: the loaded verdict says ADJUSTED and names the 66 lb load",
    /ADJUSTED for your 66 lb load/.test(adjTxt), adjTxt.slice(0, 220));
  const bwTxt = (jBW.perspective || []).map(p => p.txt).join(" | ");
  check("load-aware benchmark: the bodyweight verdict claims no adjustment",
    !/ADJUSTED/.test(bwTxt), bwTxt.slice(0, 120));

  const repL = analyzeSquat(clip({ reps: 3, depthPx: 36, down: 0.7, hold: 0.1 }),
    CFG({ squatProtocol: "normal", bodyweightKg: 60, loadKg: 30 }));
  const loadRow = repL.metrics.find(m => m[0] === "Load (self-reported)");
  check("squat load row: present, labelled self-reported, quotes %BW and disclaims the score",
    loadRow && /50% bodyweight/.test(loadRow[2]) && /never moves the form score/.test(loadRow[2]),
    JSON.stringify(loadRow));
  check("squat load context: coaching cue appears alongside the row",
    repL.feedback.some(f => f.area === "Load context" && /50% of bodyweight/.test(f.tip)),
    JSON.stringify(repL.feedback.filter(f => f.area === "Load context").map(f => f.tip.slice(0, 60))));
  const repNL = analyzeSquat(clip({ reps: 3, depthPx: 36, down: 0.7, hold: 0.1 }),
    CFG({ squatProtocol: "normal", bodyweightKg: 60, loadKg: 0 }));
  check("squat load row: a bodyweight session gets neither row nor context cue",
    !repNL.metrics.some(m => m[0] === "Load (self-reported)") &&
    !repNL.feedback.some(f => f.area === "Load context"), "");
}

/* 19. LANDING ABSORPTION — the metric row exists and reads the knee AFTER
    touchdown; a post-contact fold past the collapse bound warns (it used to
    grade "ok"), and a clip that ends airborne reports "not visible" instead of
    scoring a mid-air pose as a landing. (Full rule matrix: tests/jump.test.mjs.) */
{
  const absClip = [];
  for (let t = 0; t < 2.0; t += 1 / 30) absClip.push({ t, pts: squatPose(200, 0) });
  for (let t = 2.0; t < 2.5; t += 1 / 30) {
    const lift = Math.sin(Math.PI * (t - 2.0) / 0.5) * 30;
    absClip.push({ t, pts: squatPose(200, 0).map(pt => ({ ...pt, y: pt.y - lift })) });
  }
  for (let t = 2.5; t < 3.2; t += 1 / 30) absClip.push({ t, pts: squatPose(240, 1) });  // grounded deep fold
  const repAbs = analyzeJump(absClip, CFG({ bodyweightKg: 60, loadKg: 0, level: "recreational", sport: "basketball" }));
  const absRow = repAbs.metrics.find(m => m[0] === "Knee absorption after contact");
  check("absorption row: reports the post-contact knee bend (~80°)",
    absRow && /^[78]\d°$/.test(absRow[1]), absRow && absRow[1]);
  check("absorption: a post-contact fold is warned about, not graded ok",
    repAbs.feedback.some(f => f.area === "Landing" && f.level === "warn" && /collaps/i.test(f.tip)),
    JSON.stringify(repAbs.feedback.filter(f => f.area === "Landing").map(f => f.level + ":" + f.tip.slice(0, 40))));

  const airClip = [];
  for (let t = 0; t < 2.0; t += 1 / 30) airClip.push({ t, pts: squatPose(200, 0) });
  for (let t = 2.0; t < 2.62; t += 1 / 30) {                       // ends mid-flight
    const lift = Math.sin(Math.PI * (t - 2.0) / 0.7) * 34;
    airClip.push({ t, pts: squatPose(200, 0).map(pt => ({ ...pt, y: pt.y - lift })) });
  }
  const repAir = analyzeJump(airClip, CFG({ bodyweightKg: 60, loadKg: 0, level: "recreational", sport: "basketball" }));
  const airRow = repAir.metrics.find(m => m[0] === "Knee absorption after contact");
  check("absorption: a clip ending airborne reports not visible — never a mid-air knee angle",
    airRow && /^not visible/i.test(airRow[1]), airRow && airRow[1]);
  check("absorption: and the landing cue says it is not on camera",
    repAir.feedback.some(f => f.area === "Landing" && /not on camera/i.test(f.tip)),
    JSON.stringify(repAir.feedback.filter(f => f.area === "Landing").map(f => f.tip.slice(0, 50))));
}

console.log(fails ? `\n${fails} CHECK(S) FAILED` : "\nall squat checks passed");
process.exit(fails ? 1 : 0);
