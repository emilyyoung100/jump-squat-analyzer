/* Regression tests for the SPORT / game-footage jump path (feedback round of
   2026-12-02): withheld grades, athlete-confirmed frames, approach-mode cues.
   Run:  node tests/sport.test.mjs   (exits non-zero on any failure)

   Same honest bridge as the other suites: the shipped functions are lifted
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
const FNS = ["function ang(a, b, c)", "function smooth(a, w = 5)", "function footLowY(pts)", "function flightHeightM(tFlightSec)", "function correctedFlightSec(tDetSec, clearanceM)", "function clearanceBiasM(thrM, tFlightSec)",
             "function subFrameEdge(samples, trace, a, b, level)", "function bodyScale(samples, heightCm)",
             "function ramp(x, pts)", "function analyzeJump(samples, cfg)",
             "function jumpFeedback(s, m)", "function jumpPerspective(cm, cfg, bench, levelExp)"];
const body = [
  ...src.split("\n").filter(l => CONSTANTS.test(l)),
  grab("const SPORT_BENCH = {"),
  ...FNS.map(grab),
  "return { analyzeJump };"
].join("\n");
const { analyzeJump } = new Function("LM", "trimMetrics", "showIn", "showCm",
  "clamp01", "cmToIn", "showLb", "samplesInfo", "MODEL_NAME", "srcVideo", '"use strict";' + body)
  (LM, () => [], (cm, d = 1) => (cm / 2.54).toFixed(d) + " in", cm => cm.toFixed(1) + " cm",
   x => Math.max(0, Math.min(1, x)), cm => cm / 2.54, kg => (kg * 2.205).toFixed(0) + " lb",
   null, "test-model", { videoWidth: 640, videoHeight: 480 });

let fails = 0;
const check = (name, ok, extra = "") => {
  console.log(`${ok ? "PASS " : "FAIL "} ${name}${extra ? "  " + extra : ""}`);
  if (!ok) fails++;
};

/* ---- synthetic skeleton: feet can LIFT, knees can bend, visibility set ---- */
const P = (x, y, v = 1) => ({ x, y, v });
function pose(hipY, footLift, kneeBend, ankVis = 1) {
  const p = Array.from({ length: 33 }, () => P(0, 0));
  const shoY = hipY - 120, ankY = 280 - footLift;
  p[LM.NOSE] = P(100, shoY - 30);
  p[LM.L_EAR] = P(96, shoY - 28); p[LM.R_EAR] = P(104, shoY - 28);
  p[LM.L_SHO] = P(98, shoY); p[LM.R_SHO] = P(102, shoY);
  p[LM.L_ELB] = P(96, shoY + 40); p[LM.R_ELB] = P(104, shoY + 40);
  p[LM.L_WRI] = P(94, shoY + 78); p[LM.R_WRI] = P(106, shoY + 78);
  p[LM.L_HIP] = P(98, hipY); p[LM.R_HIP] = P(102, hipY);
  p[LM.L_KNE] = P(98 + kneeBend, (hipY + ankY) / 2); p[LM.R_KNE] = P(102 + kneeBend, (hipY + ankY) / 2);
  p[LM.L_ANK] = P(98, ankY, ankVis); p[LM.R_ANK] = P(102, ankY, ankVis);
  p[LM.L_HEE] = P(94, ankY + 6, ankVis); p[LM.R_HEE] = P(106, ankY + 6, ankVis);
  p[LM.L_FOO] = P(112, ankY + 4, ankVis); p[LM.R_FOO] = P(118, ankY + 4, ankVis);
  return p;
}
/* "Game footage": the tracker's floor line follows the drifting camera, feet
   read near the floor line the whole clip and the hips barely move — the
   classic broadcast artifact. No automatic method can honestly call a jump. */
function gameClip(fps = 30) {
  const out = [];
  for (let t = 0; t < 3.0; t += 1 / fps)
    out.push({ t, pts: pose(t > 0.5 && t < 2.3 ? 190 : 200, t > 0.5 && t < 2.3 ? 60 : 0, 0) });
  return out;
}
const CFG = sport => ({
  bodyweightKg: 75, loadKg: 0, level: "recreational", heightCm: 175,
  sport, view: "side", timeScale: 1
});
const metric = (rep, k) => rep.metrics.find(m => m[0] === k);
const cue = (rep, area) => rep.feedback.filter(f => f.area === area);

/* 1 ── NO validated flight ⇒ NO composite grade (feedback #1: a clip where
      zero flights passed validation must never print "62/100 (C)"). */
{
  const rep = analyzeJump(gameClip(), CFG("basketball"));
  check("withheld: composite score is null, not a capped number", rep.score === null, String(rep.score));
  check("withheld: explosiveness sub-score is n/a (null), not a low score",
    rep.subs["Explosiveness / jump height"] === null, String(rep.subs["Explosiveness / jump height"]));
  check("withheld: other sub-scores still measured",
    Object.entries(rep.subs).filter(([k, v]) => v != null).length >= 4);
  check("withheld: height row says Unavailable", /Unavailable/.test(metric(rep, "Jump height (scored)")[1]),
    metric(rep, "Jump height (scored)")[1]);
  check("withheld: the clearance row refuses to quote a bias for a flight it never timed",
    (() => { const r = metric(rep, "Takeoff clearance line");
      return !!r && !/LOW by up to/.test(r[1]) && /nothing to correct/.test(r[2]); })(),
    JSON.stringify(metric(rep, "Takeoff clearance line")?.[1]));
  check("withheld: takeoff velocity NOT shown (it scales with the rejected flight)",
    !metric(rep, "Est. takeoff velocity"));
  check("withheld: mean power NOT shown", !metric(rep, "Est. mean power"));
  check("withheld: perspective LEADS with the review instruction",
    rep.perspective[0].tier === "rule" && /Review takeoff and landing/i.test(rep.perspective[0].txt));
  check("withheld: hip rise stays labeled context, never a scored height",
    /context only/i.test(metric(rep, "Height B — hip rise (standing→apex)")[2] || ""));
  /* and the jump-squat prescription is untouched in the un-graded report */
  check("withheld: depth prescription still belongs to the non-approach mode",
    cue(rep, "Squat angle").length === 0, "approach mode must not prescribe squat depth");
}

/* 2 ── Athlete-confirmed frames RECOVER the measurement (feedback #2): the
      same hopeless clip becomes gradeable once a human marks takeoff+landing. */
{
  const cfg = { ...CFG("general"), manual: { plantT: 0.7, takeoffT: 0.9, landT: 1.2 } };
  const rep = analyzeJump(gameClip(), cfg);
  check("confirmed: clip is gradeable again", Number.isFinite(rep.score), String(rep.score));
  check("confirmed: method names the human", /athlete-confirmed/.test(rep.method), rep.method);
  check("confirmed: height = g·t²/8 from the marked 300 ms flight",
    Math.abs(metric(rep, "Jump height (scored)")[2].indexOf("11.0 cm") ) < 1 ||
    /11\.0 cm/.test(metric(rep, "Jump height (scored)")[2]), metric(rep, "Jump height (scored)")[2]);
  check("confirmed: velocity and power are back", !!metric(rep, "Est. takeoff velocity") && !!metric(rep, "Est. mean power"));
  check("confirmed: ev timestamps ARE the marks (app+PDF+clip export agree)",
    rep.ev.takeoffT === 0.9 && rep.ev.landT === 1.2 && rep.ev.plantT === 0.7,
    JSON.stringify(rep.ev));
  check("confirmed: manualUsed provenance shipped with the report",
    rep.manualUsed && rep.manualUsed.takeoffT === 0.9);
  check("confirmed: the rep breakdown lists the confirmed flight",
    rep.reps.length === 1 && rep.reps[0].compliant && /athlete-confirmed/.test(rep.reps[0].why),
    JSON.stringify(rep.reps[0] || {}));
  check("confirmed: no rule-line (it measured)", rep.perspective[0].tier !== "rule");
}

/* 3 ── A confirmed but IMPOSSIBLE window is still rejected, with a reason the
      athlete can act on (slow-mo unconverted / wrong frame). */
{
  const rep = analyzeJump(gameClip(), { ...CFG("general"), manual: { takeoffT: 0.6, landT: 2.2 } });
  check("bogus marks: grade stays withheld", rep.score === null);
  check("bogus marks: the reason names the two marks, not the detector",
    /two frames you confirmed/.test(rep.caveat), (rep.caveat || "").slice(0, 120));
}

/* 3b ── Out-of-order marks are NOT half-applied: a landing at or before the takeoff
       (what happens when the athlete re-marks the takeoff later than an existing
       landing) cannot time a flight, so the pair is ignored as a pair and the report
       says what the detector saw. This is the invariant the review panel's ✕ reset
       chips and the auto-dropped stale landing exist to keep the athlete from hitting. */
{
  const rep = analyzeJump(gameClip(), { ...CFG("general"), manual: { takeoffT: 1.1, landT: 0.8 } });
  check("out-of-order marks: never scored as a backwards flight", !(rep.score > 0), String(rep.score));
  check("out-of-order marks: manual pair discarded, not silently partial",
    !rep.manualUsed && !/athlete-confirmed/.test(rep.method || ""), rep.method);
  check("out-of-order marks: the reason comes from the detector, not the marks",
    !/two frames you confirmed/.test(rep.caveat || ""), (rep.caveat || "").slice(0, 120));
}

/* 3c ── The mark BUTTONS, not just the scorer: the review panel keeps its marks in one
       object, and the state machine that owns them is lifted the same way so the rule
       "the pair you leave behind is always usable" is pinned. This is the bug that made
       the takeoff feel unfixable without a page reload — re-marking the takeoff after an
       existing landing used to leave a backwards pair that the scorer silently refused. */
{
  const mk = new Function("frameEcho", '"use strict";' + [
    `const reviewMarks = { plantT: null, takeoffT: null, landT: null };`,
    `let marksNote = "";`,
    `const MARK_LABEL = { takeoffT: "takeoff", landT: "landing", plantT: "plant" };`,
    `const paintMarks = () => {};`,          // DOM side is wiring-check's job; state is this one
    grab("function setMark"),
    grab("function clearMark"),
    grab("function clearReviewMarks"),
    `return { m: reviewMarks, setMark, clearMark, clearReviewMarks, note: () => marksNote };`,
  ].join("\n"))(() => {});
  const { m } = mk;

  mk.setMark("takeoffT", 0.90); mk.setMark("landT", 1.20);
  check("marks: a normal pair survives", m.takeoffT === 0.90 && m.landT === 1.20 && mk.note() === "", JSON.stringify(m));

  mk.setMark("takeoffT", 1.50);   // the fix: takeoff moved PAST the landing
  check("marks: re-marking the takeoff past the landing cannot leave a backwards pair",
    m.takeoffT === 1.50 && m.landT === null, JSON.stringify(m));
  check("marks: it says so, in the echo, instead of going quiet",
    /landing was cleared/i.test(mk.note()), mk.note().slice(0, 90));

  mk.setMark("landT", 1.80);
  check("marks: re-marking the landing keeps the takeoff", m.takeoffT === 1.50 && m.landT === 1.80, JSON.stringify(m));

  mk.clearMark("landT");
  check("✕ reset landing: only the landing goes", m.landT === null && m.takeoffT === 1.50, JSON.stringify(m));

  mk.setMark("landT", 1.80); mk.clearMark("takeoffT");
  check("✕ reset takeoff: takes the now-untimed landing with it (and explains why)",
    m.takeoffT === null && m.landT === null && /landing with it/i.test(mk.note()),
    [JSON.stringify(m), mk.note().slice(0, 60)]);

  mk.setMark("plantT", 0.40); mk.setMark("takeoffT", 0.90); mk.setMark("landT", 1.20);
  mk.clearMark("plantT");
  check("✕ reset plant: the pair it protects is untouched",
    m.plantT === null && m.takeoffT === 0.90 && m.landT === 1.20, JSON.stringify(m));

  mk.setMark("plantT", 1.40);   // later than the takeoff — the scorer would drop it anyway
  check("plant after takeoff: refused with a reason, not stored as dead weight",
    m.plantT === null && /has to sit BEFORE the takeoff/.test(mk.note()), [m.plantT, mk.note().slice(0, 60)]);

  mk.clearReviewMarks();
  check("Clear all: wipes the three, and stays quiet when a new clip just replaced them",
    m.plantT === null && m.takeoffT === null && m.landT === null && mk.note() === "", JSON.stringify(m));
  mk.clearReviewMarks(true);
  check("Clear all (pressed by hand): tells the athlete nothing needs a reload",
    /Analyze again/.test(mk.note()) && /reload/.test(mk.note()), mk.note().slice(0, 90));
}

/* 4 ── Approach mode cues (feedback #3): last-two-steps/plant, arm, landing —
      no squat-depth or stance prescription from a broadcast camera. */
{
  const cfg = { ...CFG("basketball"), manual: { plantT: 0.7, takeoffT: 0.9, landT: 1.2 } };
  const rep = analyzeJump(gameClip(), cfg);
  check("approach: plant cue measured from the marked frames",
    cue(rep, "Plant & penultimate step").length === 1 &&
    /200 ms|quick, springy|final contact/i.test(cue(rep, "Plant & penultimate step")[0].tip),
    (cue(rep, "Plant & penultimate step")[0] || {}).tip || "MISSING");
  check("approach: landing cue exists", cue(rep, "Landing").length === 1);
  check("approach: takeoff set reported, never prescribed", cue(rep, "Takeoff set").length === 1);
  check("approach: no squat-depth target anywhere in the cues",
    !rep.feedback.some(f => /90[–-]110|competition squat depth/i.test(f.tip)));
  check("approach: no shoulder-width stance prescription",
    !rep.feedback.some(f => f.area === "Foot position" && /shoulder width/i.test(f.tip)));
  check("approach: arm cue still present (it is measurable)",
    cue(rep, "Arm distribution").length >= 1);
  /* without a plant mark the cue becomes the honest "mark the frame" version */
  const rep2 = analyzeJump(gameClip(), { ...CFG("volleyball"), manual: { takeoffT: 0.9, landT: 1.2 } });
  check("approach: no plant mark ⇒ cue asks for the mark, not a fake number",
    cue(rep2, "Plant & penultimate step").length === 1 &&
    /Review-the-frames/i.test(cue(rep2, "Plant & penultimate step")[0].tip));
}

/* 5 ── Jump Squat mode (sport=general) keeps its depth/stance prescriptions —
      approach filtering must not leak into the gym tab. */
{
  const rep = analyzeJump(gameClip(), CFG("general"));
  check("jump-squat: depth prescription preserved for the gym tab",
    cue(rep, "Squat angle").length >= 1);
}


/* 6 ── CLIP SPEED (cfg.timeScale) is REAL seconds per FILE second. A slow-motion file is
      time-STRETCHED — 240 fps shot into a 120 fps file plays at ½ speed — so ½ speed must
      SHORTEN the flight that gets timed, and since height goes as g·t²/8, a ½-speed clip
      measures ¼ the height. v0.9.19 found the settings builder DIVIDING by the option
      instead of using it, so a ¼-speed clip scored its jump 256× too tall — the exact
      opposite of what the label promises. Pinned numerically on the analyzer, and on the
      builder's own text, because the builder itself needs a browser. */
{
  const manual = { takeoffT: 0.9, landT: 1.2 };              // a 300 ms flight in FILE seconds
  const repAt = ts => analyzeJump(gameClip(), { ...CFG("general"), manual, timeScale: ts });
  const cm = rep => +/([\d.]+) cm/.exec(metric(rep, "Jump height (scored)")[2])[1];
  const one = cm(repAt(1)), half = cm(repAt(0.5)), dbl = cm(repAt(2));
  check("clip speed: a ½-speed file times a SHORTER flight, not a longer one",
    half < one, `${half} cm vs ${one} cm`);
  check("clip speed: ½ speed → ¼ of the height (height goes as t²)",
    Math.abs(half - one / 4) < 0.2, `${half} cm vs ${(one / 4).toFixed(1)} cm expected`);
  check("clip speed: double speed → four times the height",
    Math.abs(dbl - one * 4) < 0.5, `${dbl} cm vs ${(one * 4).toFixed(1)} cm expected`);
  check("clip speed: the settings builder uses the selector's own value as kT",
    /timeScale: \+\(\$\("clipSpeed"\)\.value\) \|\| 1/.test(src),
    "the builder divides by the option again — slow-motion clips would score TALLER");
}

/* ---- 9 · Landing knees L/R (v0.9.21, revamp-plan boundary): reported,
   NEVER scored. Each side is only read when THAT side's landmarks were visible —
   the pre-0.9.21 gate checked only the LEFT leg, and rig C below is the canary
   that fails if it ever returns. The L-R difference is only read from a clear
   front view: from the side both knees overlap in projection. Variants ride on
   EVERY frame here, so wherever the analyzer calls touchdown, the frame is ready. */
{
  const poseV = (hipY, lift, o = {}) => {
    const p = pose(hipY, lift, 0);
    const kneeY = (hipY + (280 - lift)) / 2;
    if (o.bendR) p[LM.R_KNE] = P(102 + o.bendR, kneeY);
    if (o.visR != null) { p[LM.R_KNE] = P(102 + (o.bendR || 0), kneeY, o.visR); p[LM.R_ANK].v = o.visR; p[LM.R_HIP].v = o.visR; }
    return p;
  };
  /* A drifting-floor broadcast clip: feet near the floor line, hips barely moving —
     no flight validates, but the landing row and the L/R measurement still compute. */
  const landClip = (o = {}) => {
    const out = [];
    for (let t = 0; t < 3.0; t += 1 / 30)
      out.push({ t, pts: (t > 0.5 && t < 2.3) ? poseV(190, 60, o) : poseV(200, 0, o) });
    return out;
  };
  /* A real jump: dip, airborne 0.4 s with a hip rise that matches the flight-time
     height, and a touchdown — the rig the numeric block is asserted against. */
  const realClip = (o = {}) => {
    const out = [];
    for (let t = 0; t < 3.0; t += 1 / 30) {
      let f;
      if (t < 0.45) f = poseV(200, 0, o);
      else if (t < 0.58) f = poseV(215, 0, o);
      else if (t < 1.0) f = poseV(172, 140, o);
      else f = poseV(200, 0, o);
      out.push({ t, pts: f });
    }
    return out;
  };
  const FRONT = () => ({ ...CFG("basketball"), view: "front" });

  const sym = analyzeJump(landClip(), FRONT());
  const rowSym = metric(sym, "Landing knees (L/R)");
  check("landing row: a front-view symmetric landing prints BOTH knees",
    !!rowSym && rowSym[1] === "180\u00b0 / 180\u00b0", rowSym && rowSym[1]);
  check("landing row: the difference is stated as recorded, not scored",
    !!rowSym && /apart .* recorded, not scored/.test(rowSym[2]), rowSym && rowSym[2]);
  check("landing numeric: a symmetric landing measures a zero difference",
    !!sym.numeric && sym.numeric.landingAsymDeg === 0, sym.numeric && String(sym.numeric.landingAsymDeg));

  const asym = analyzeJump(landClip({ bendR: 20 }), FRONT());
  const rowAsym = metric(asym, "Landing knees (L/R)");
  check("landing row: a stiff right leg reads a real difference, both sides named",
    !!rowAsym && rowAsym[1].split(" / ")[0] === "180\u00b0"
    && +rowAsym[1].split(" / ")[1].replace("\u00b0", "") > 60 && +rowAsym[1].split(" / ")[1].replace("\u00b0", "") < 110,
    rowAsym && rowAsym[1]);
  check("landing numeric: the difference is a number a rater can import, not a string",
    !!asym.numeric && asym.numeric.landingAsymDeg > 60 && asym.numeric.landingAsymDeg < 140,
    asym.numeric && String(asym.numeric.landingAsymDeg));
  check("landing cue: the difference says measurement-only and disclaims risk",
    asym.feedback.some(f => f.area === "Landing" && /not scored/.test(f.tip) && /no risk prediction/.test(f.tip)));
  check("landing: no injury or screening claim anywhere on either report",
    !/injur|screening|predictor/i.test(JSON.stringify(asym)) && !/injur|screening|predictor/i.test(JSON.stringify(sym)));

  /* rig C — the landVis canary: only the RIGHT leg is visible at touchdown.
     The old left-only gate called that measurable and printed a verdict. */
  const occl = analyzeJump(landClip({ visR: 0.3 }), FRONT());
  const rowOccl = metric(occl, "Landing knees (L/R)");
  check("landing row: an occluded side prints n/a, not an average of a leg the camera never saw",
    !!rowOccl && rowOccl[1] === "n/a" && /not visible/.test(rowOccl[2]), rowOccl && JSON.stringify(rowOccl));
  check("landing: with one leg invisible the report owns the blindness — no verdict on the unseen average",
    !/Soft landing|stiff-legged|collapsed deep/.test(JSON.stringify(occl.feedback)));

  const sideRep = analyzeJump(landClip({ bendR: 20 }), CFG("general"));
  const rowSide = metric(sideRep, "Landing knees (L/R)");
  check("landing row: angles read from a side view, but the L/R difference is withheld",
    !!rowSide && /needs a front view/.test(rowSide[2]) && rowSide[1] !== "n/a", rowSide && JSON.stringify(rowSide));
  check("landing numeric: side view stores NO difference rather than a projection artifact",
    !!sideRep.numeric && sideRep.numeric.landingAsymDeg === null,
    sideRep.numeric && String(sideRep.numeric.landingAsymDeg));

  const real = analyzeJump(realClip(), FRONT());
  const num = real.numeric || {};
  check("numeric block: flight interval, clearance line and BOTH heights ship as numbers",
    num.flightDetectedSec > 0 && num.clearanceM > 0 && Number.isFinite(num.heightDisplacementM)
    && num.flightCorrectedSec >= num.flightDetectedSec
    && num.heightFlightCorrectedM >= num.heightFlightUncorrectedM
    && num.manualConfirmed === false,
    JSON.stringify(num));
  check("the injury-prediction sentence never returns",
    !/predictor of landing injuries/.test(src));
}

console.log(fails ? `\n${fails} sport-mode check(s) FAILED` : "\nall sport-mode checks passed");
process.exit(fails ? 1 : 0);
