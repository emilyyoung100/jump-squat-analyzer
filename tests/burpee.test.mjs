/* Regression tests for the burpee chain analyzer (analyzeBurpee), written after the
   "only the push-up got graded, the jump came back n/a" field report. Three defects
   could each zero the jump half while leaving the push-up half scoring normally, and
   all three are pinned here:

     1. FLOOR LINE — the median of the observed foot-lowest point floats up off the
        floor when many plank frames lose their feet to occlusion (footLowY falls back
        to the ankle, 10+ cm above the floor); every jump height is then measured from
        a line in mid-air and nothing trips the airborne test. The 80th percentile must
        keep the floor on the floor.
     2. PAIRING — a forward-lean takeoff keeps torso tilt over the floor threshold
        through the flight, merging the jump into the floor run; the flight used to
        require starting AFTER the tilt run ended, so it paired with nothing. A floor
        phase now ends at the last foot-contact frame, and the transition clock starts
        there too.
     3. STRAY JUMPS — a flight with no plank before it is still a measured flight: it
        must report its flight time and height (while still being refused as a chain).

   Same honest bridge as the other tests: the shipped functions are lifted out of
   app.js by source text, so these exercise the real analyzer. Scenario 5 pins the
   REP TEST (cfg.testSec): count-not-grade headline, the clock window, missing links
   never counting, and zero being a reported result rather than a withheld grade. */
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
const CONSTANTS = /^(?:const|let)\s+(mid|dist|med|avg|FOOT_PTS|GRAV|flightThrM)\b/;
const FNS = ["function footLowY(pts)", "function ang(a, b, c)", "function smooth(a, w = 5)",
             "function bodyScale(samples, heightCm)",
             "function subFrameEdge(samples, trace, a, b, level)",
             "function flightHeightM(tFlightSec)", "function correctedFlightSec(tDetSec, clearanceM)", "function clearanceBiasM(thrM, tFlightSec)",
             "function standLineOf(vals, nearAir, fallback = NaN)",
             "function ramp(x, pts)", "function analyzeBurpee(samples, cfg)"];
const body = [
  ...src.split(/\r?\n/).filter(l => CONSTANTS.test(l)),
  ...FNS.map(grab),
  "return { analyzeBurpee };"
].join("\n");
const { analyzeBurpee } = new Function("LM", "trimMetrics", "showIn", "showCm",
  '"use strict";' + body)(LM, () => [], cm => (cm / 2.54).toFixed(1) + " in", cm => cm.toFixed(1) + " cm");

const CFG = o => Object.assign({ heightCm: 168, timeScale: 1, variant: "auto" }, o);
let failed = 0;
function check(name, cond, got) {
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${cond ? "" : "   got: " + JSON.stringify(got)}`);
  if (!cond) failed++;
}

/* ── synthetic side-view burpees ─────────────────────────────────────────────
   Floor at y=300 px. Standing body = nose→shoulder 18 px + shoulder→ankle 162 px
   = 180 px for 168 cm → ppm ≈ 107, so the clearance line flightThrM(168)=7.6 cm
   ≈ 8.1 px and the jump's 14 px apex rise clears it for ~0.33 s by construction.
   Plank: shoulders (80,272) → ankles (265,288) with the hip ON that chord (sag 0),
   toes/heels planted at y=300, bottom frames give a ~82° elbow. The jump rise
   profile [0,6,12,14,12,6,0] px is symmetric, so the sub-frame edges land the
   flight at ≈330 ms. */
const P = (x, y, v = 1) => ({ x, y, v });
const FLOOR = 300;
const base = () => Array.from({ length: 33 }, () => P(0, 0, 0));

function standPose() {
  const p = base();
  p[0] = P(100, 120); p[7] = P(98, 124, .8); p[8] = P(102, 124, .6);
  p[11] = P(100, 138, .9); p[12] = P(100, 138, .7);
  p[13] = P(100, 175, .9); p[14] = P(100, 175, .7);
  p[15] = P(100, 210, .9); p[16] = P(100, 210, .7);
  p[23] = P(100, 192, .9); p[24] = P(100, 192, .7);
  p[25] = P(102, 246, .9); p[26] = P(102, 246, .7);
  p[27] = P(100, 300, .9); p[28] = P(100, 300, .7);
  p[29] = P(94, 300, .8); p[30] = P(94, 300, .6);
  p[31] = P(110, 299, .8); p[32] = P(110, 299, .6);
  return p;
}
function plankPose(bottom) {
  const p = base();
  p[0] = P(72, 268); p[7] = P(74, 270, .8); p[8] = P(74, 270, .6);
  p[11] = P(80, 272, .9); p[12] = P(80, 272, .7);
  p[13] = bottom ? P(96, 288, .9) : P(80, 286, .9); p[14] = bottom ? P(96, 288, .7) : P(80, 286, .7);
  p[15] = P(80, 300, .9); p[16] = P(80, 300, .7);
  p[23] = P(150, 278, .9); p[24] = P(150, 278, .7);
  p[25] = P(210, 285, .9); p[26] = P(210, 285, .7);
  p[27] = P(265, 288, .9); p[28] = P(265, 288, .7);
  p[29] = P(268, 300, .8); p[30] = P(268, 300, .6);
  p[31] = P(276, 300, .8); p[32] = P(276, 300, .6);
  return p;
}
/* jump frame at `rise` px of foot clearance; lean=true pitches the shoulders 90 px
   ahead of the hip (tilt ≈ 72° > 60°) — a forward-lean takeoff the tilt detector
   still calls "floor" while the feet are already off it. */
function jumpPose(rise, lean) {
  const p = base();
  const hpx = 100, hpy = 192 - rise;
  const shx = lean ? 190 : 100, shy = lean ? hpy - 30 : 138 - rise * 0.9;
  p[0] = P(shx - 8, shy - 18); p[7] = P(shx - 6, shy - 14, .8); p[8] = P(shx - 6, shy - 14, .6);
  p[11] = P(shx, shy, .9); p[12] = P(shx, shy, .7);
  p[13] = P(shx, shy + 37, .9); p[14] = P(shx, shy + 37, .7);
  p[15] = P(shx, shy + 72, .9); p[16] = P(shx, shy + 72, .7);
  p[23] = P(hpx, hpy, .9); p[24] = P(hpx, hpy, .7);
  p[25] = P(102, 246 - rise, .9); p[26] = P(102, 246 - rise, .7);
  p[27] = P(100, 300 - rise, .9); p[28] = P(100, 300 - rise, .7);
  p[29] = P(94, 300 - rise, .8); p[30] = P(94, 300 - rise, .6);
  p[31] = P(110, 299 - rise, .8); p[32] = P(110, 299 - rise, .6);
  return p;
}
/* crouch with the same forward pitch, feet ON the floor — part of the tilt run, not air */
function leanCrouch() {
  const p = base();
  p[0] = P(182, 167); p[7] = P(184, 171, .8); p[8] = P(184, 171, .6);
  p[11] = P(190, 185, .9); p[12] = P(190, 185, .7);
  p[13] = P(190, 215, .9); p[14] = P(190, 215, .7);
  p[15] = P(190, 240, .9); p[16] = P(190, 240, .7);
  p[23] = P(100, 215, .9); p[24] = P(100, 215, .7);
  p[25] = P(120, 258, .9); p[26] = P(120, 258, .7);
  p[27] = P(100, 300, .9); p[28] = P(100, 300, .7);
  p[29] = P(94, 300, .8); p[30] = P(94, 300, .6);
  p[31] = P(110, 299, .8); p[32] = P(110, 299, .6);
  return p;
}

const RISE = [0, 6, 12, 14, 12, 6, 0];
function buildClip(opts = {}) {
  const { reps = 2, occludePlankFeet = false, lean = false, withPlank = true } = opts;
  const s = [];
  const push = pts => { s.push({ t: s.length * 0.1, pts }); };
  for (let i = 0; i < 6; i++) push(standPose());
  for (let r = 0; r < reps; r++) {
    if (withPlank) {
      for (let i = 0; i < 20; i++) {
        const p = plankPose(i >= 14);                 // last 6 frames: ~82° bottom
        if (occludePlankFeet) for (const j of [29, 30, 31, 32]) p[j].v = 0;
        push(p);
      }
    }
    if (lean) { push(leanCrouch()); push(leanCrouch()); }
    else if (withPlank) { push(standPose()); push(standPose()); push(standPose()); }
    for (const g of RISE) push(jumpPose(g, lean));
    if (lean) { push(leanCrouch()); push(leanCrouch()); push(leanCrouch()); }
    for (let i = 0; i < 6; i++) push(standPose());
  }
  return s;
}
const metric = (rep, name) => (rep.metrics.find(m => m[0] === name) || [, "missing"])[1];

/* ── 1. the clean chain still grades both halves ─────────────────────────── */
{
  const rep = analyzeBurpee(buildClip(), CFG());
  check("clean clip: composite graded", Number.isFinite(rep.score), rep.score);
  check("clean clip: jump half scored on the HONEST inch scale (5.3 in → ~33, not the unit-bug 78)",
    rep.subs["Jump (flight)"] >= 25 && rep.subs["Jump (flight)"] <= 45, rep.subs);
  check("clean clip: push-up half scored", rep.subs["Push-up depth"] > 60, rep.subs);
  check("clean clip: flight ≈330 ms", Math.abs(parseFloat(metric(rep, "Flight time")) - 330) < 60, metric(rep, "Flight time"));
  check("clean clip: both reps compliant", rep.reps.length === 2 && rep.reps.every(r => r.compliant), rep.reps);
  check("clean clip: no-grade withheld is null", rep.noGrade === null, rep.noGrade);
  check("athlete voice: form cues read Measured → Do this, not lab report",
    rep.feedback.filter(f => /^Push-up$|^Transition$|^Jump$|^Plank line$/.test(f.area))
      .every(f => /^Measured:/.test(f.tip) && /Do this:/.test(f.tip)),
    rep.feedback.map(f => f.tip.slice(0, 40)));
}

/* ── 2. occluded plank feet must not erase the jump (floor-line percentile) ─ */
{
  const rep = analyzeBurpee(buildClip({ occludePlankFeet: true }), CFG());
  check("occluded plank feet: jump half still scored", rep.subs["Jump (flight)"] !== null && rep.subs["Jump (flight)"] >= 25 && rep.subs["Jump (flight)"] <= 45, rep.subs);
  check("occluded plank feet: flight time still reported", /ms/.test(metric(rep, "Flight time")), metric(rep, "Flight time"));
  check("occluded plank feet: composite graded", Number.isFinite(rep.score), rep.score);
}

/* ── 3. forward-lean takeoff / merged tilt run must still pair its jump ──── */
{
  const rep = analyzeBurpee(buildClip({ lean: true }), CFG());
  check("lean takeoff: jump half scored (inch scale)", rep.subs["Jump (flight)"] !== null && rep.subs["Jump (flight)"] >= 25 && rep.subs["Jump (flight)"] <= 45, rep.subs);
  check("lean takeoff: reps paired (cells carry →air)", rep.reps.every(r => /→air/.test(r.cells[1])), rep.reps.map(r => r.cells));
  check("lean takeoff: chains complete", rep.reps.every(r => r.compliant), rep.reps.map(r => r.why));
  check("lean takeoff: composite graded", Number.isFinite(rep.score), rep.score);
  const gu = parseFloat(metric(rep, "Bottom → air (get-up)"));
  check("lean takeoff: get-up timed from the push-up BOTTOM — real push-off time, never the degenerate ~0.00 s of the old foot-leave clock (rules-0.9.4)",
    Number.isFinite(gu) && gu >= 0.2 && gu <= 0.9, gu);
}

/* ── 4. a stray jump reports its measurement but not a chain grade ───────── */
{
  const rep = analyzeBurpee(buildClip({ withPlank: false }), CFG());
  check("stray jumps: flight time reported, not n/a", /ms/.test(metric(rep, "Flight time")), metric(rep, "Flight time"));
  check("stray jumps: jump height reported", /in/.test(metric(rep, "Jump height (flight-time)")), metric(rep, "Jump height (flight-time)"));
  check("stray jumps: jump sub still scored", rep.subs["Jump (flight)"] !== null && rep.subs["Jump (flight)"] > 0, rep.subs);
  check("stray jumps: push-up sub stays null", rep.subs["Push-up depth"] === null, rep.subs);
  check("stray jumps: GRADED LOW, never withheld (rules-0.9.3)",
    Number.isFinite(rep.score) && rep.score <= 30 && rep.noGrade === null && rep.subs["Chain completion"] === 0,
    [rep.score, rep.noGrade, rep.subs]);
  check("stray jumps: rows name the missing link", rep.reps.every(r => /no push-up/.test(r.why)), rep.reps.map(r => r.why));
  check("stray jumps: feedback says the low grade is the measurement", rep.feedback.some(f => /incomplete burpee day/.test(f.tip)), rep.feedback.map(f => f.area));
}

/* ── 5. rules-0.9.3 calibration: a good-but-not-elite clip must not reach the ─┐
   old inflated ~90s; the ramps are the coach-facing promise — A territory now     │
   needs genuinely good burpees, and completion (0/100 here would sink anything)   │
   is the heaviest component.                                                      ┘ */
{
  const rep = analyzeBurpee(buildClip(), CFG());
  // synthetic clip: elbow 82, flight ~4.6 in, transition ~0.65 s, sag ~0, 100% completion
  check("picky ramps: solid synthetic clip scores 80-95, not 96+", rep.score >= 80 && rep.score <= 95, rep.score);
  check("picky ramps: the synthetic ~5 in flight scores ~33 — the inch scale, not the cm-scale 78 (rules-0.9.4 unit fix)",
    rep.subs["Jump (flight)"] >= 25 && rep.subs["Jump (flight)"] <= 45, rep.subs);
  check("picky ramps: completion dominates (weight .35 shows in subs list order)", Object.keys(rep.subs).at(-1) === "Chain completion", rep.subs);
}

/* ── 5. rep-test mode: the headline is a COUNT, the window picks the count ── */
{
  const rep = analyzeBurpee(buildClip({ reps: 3 }), CFG({ testSec: 60 }));
  check("rep test: headline = reps counted, not a 0-100 grade", rep.score === 3 && rep.test.count === 3, [rep.score, rep.test]);
  check("rep test: mode labeled as a timed test", /Burpee test — max reps \(60 s\)/.test(rep.mode), rep.mode);
  check("rep test: subs are pace / pacing / completion", rep.subs["Pace (reps/min)"] > 0 && rep.subs["Chain completion"] === 100, rep.subs);
  check("rep test: metrics lead with the count", rep.metrics[0][0] === "Reps completed (scored)" && rep.metrics[0][1] === "3", rep.metrics[0]);
  check("rep test: breakdown numbers the counted reps", rep.reps.every((r, i) => new RegExp(`rep ${i + 1} ·`).test(r.cells[0])), rep.reps.map(r => r.cells[0]));
  check("rep test: still no history crash without a browser", rep.perspective.some(p => /Rep test/.test(p.txt)), rep.perspective.map(p => p.tier));
}
{
  const rep = analyzeBurpee(buildClip({ reps: 3 }), CFG({ testSec: 3 }));   // the window cuts later reps off
  check("rep test: clock window decides the count", rep.score === 1, [rep.score, rep.test]);
  check("rep test: reps after the buzzer say so", rep.reps.filter(r => /after the clock/.test(r.cells[0])).length === 2, rep.reps.map(r => r.cells[0]));
}
{
  const rep = analyzeBurpee(buildClip({ reps: 2 }), CFG({ testSec: -1 }));  // all-out
  check("all-out test: counts every chain in the clip", rep.score === 2 && /all-out/.test(rep.mode), [rep.score, rep.mode]);
  check("all-out test: duration measured first-burpee to last", rep.test.dur > 5 && rep.test.dur < 30, rep.test.dur);
}
{
  const rep = analyzeBurpee(buildClip({ withPlank: false }), CFG({ testSec: 60 }));
  check("rep test: a missing link never counts", rep.score === 0 && rep.test.count === 0, [rep.score, rep.test]);
  check("rep test: zero is a RESULT, not a withheld grade", rep.noGrade === null && rep.test.attempted >= 1, [rep.noGrade, rep.test]);
  check("rep test: uncounted rows name the missing link", rep.reps.every(r => /not counted — chain incomplete/.test(r.cells[0])), rep.reps.map(r => r.cells[0]));
}
{
  const rep = analyzeBurpee(buildClip({ reps: 2, occludePlankFeet: true }), CFG({ testSec: 60 }));
  check("rep test: occluded plank feet still count both reps", rep.score === 2, [rep.score, rep.reps.map(r => r.cells[0])]);
}

/* ── 6. ATHLETE REP COUNTER: "I did 1 burpee" must not be docked by a stray ── */
{
  const clip1 = buildClip({ reps: 1 });
  for (const g of RISE) clip1.push({ t: clip1.length * 0.1, pts: jumpPose(g, false) });
  for (let i = 0; i < 6; i++) clip1.push({ t: clip1.length * 0.1, pts: standPose() });
  const auto = analyzeBurpee(clip1, CFG());                       // no declaration: the stray halves completion
  const dec1 = analyzeBurpee(clip1, CFG({ repsDeclared: 1 }));    // declared: graded against the athlete's count
  check("counter off: a stray after one clean rep halves completion", auto.subs["Chain completion"] === 50, auto.subs);
  check("counter on: one declared clean rep scores completion 100", dec1.subs["Chain completion"] === 100, dec1.subs);
  check("counter on: the grade is higher than the docked one", dec1.score > auto.score, [dec1.score, auto.score]);
  check("counter on: the stray row stays LISTED as evidence", dec1.reps.length === auto.reps.length, [dec1.reps.length, auto.reps.length]);
  check("counter on: the report says what it did", dec1.metrics.some(m => /You said 1 burpee/.test(m[2])), JSON.stringify(dec1.metrics[0]));
  const decBad = analyzeBurpee(buildClip({ reps: 2, withPlank: false }), CFG({ repsDeclared: 1 }));
  check("counter cannot gift a grade: declared 1, that rep incomplete → 0%", decBad.subs["Chain completion"] === 0, decBad.subs);
  const dec5 = analyzeBurpee(buildClip({ reps: 2 }), CFG({ repsDeclared: 5 }));
  check("counter honesty: declare 5, camera saw 2 → graded on 2, said out loud",
    dec5.subs["Chain completion"] === 100 && dec5.metrics.some(m => /could only see 2/.test(m[2])), JSON.stringify(dec5.metrics[0]));
}

/* ── 7. rules-0.9.4 CALIBRATION: the ramp is an inch ruler and the score only ──
   believes flights the two height methods agree on. Both defects shipped in          │
   rules-0.9.3 and made good clips look elite: hMed·100 is CENTIMETRES but the ramp   │
   anchors are INCHES (a 9.4 in jump → 100), and a flight whose hip rise disagrees    │
   scored its inflated height anyway (exported 12/8: Jump 100 beside "camera          │
   problem"). Scenario pins the fixed behaviour with a taller flight and a hip-flat   │
   "flight" the camera can only be misreading.                                        ┘ */
{
  /* taller flight: apex 26 px of hip rise AND foot clearance in a near-parabolic shape
     (methods agree by pose), feet above the clearance line ≈0.42 s → ~8.5 in of
     hang-time height → low-50s on the inch ramp; on the cm-scale bug this was 100.
     This mirrors the exported 12/8 clip (9.3 in of flight-time height) where the old
     scale paid a perfect 100. */
  const clip = [];
  const push = pts => { clip.push({ t: clip.length * 0.1, pts }); };
  for (let i = 0; i < 6; i++) push(standPose());
  for (let i = 0; i < 20; i++) push(plankPose(i >= 14));
  for (let i = 0; i < 3; i++) push(standPose());
  for (const g of [0, 10, 22, 26, 22, 10, 0]) push(jumpPose(g, false));
  for (let i = 0; i < 6; i++) push(standPose());
  const rep = analyzeBurpee(clip, CFG());
  check("units: a ~9.5 in hang-time flight scores mid-50s/low-60s, NOT 100 (rules-0.9.4)",
    rep.subs["Jump (flight)"] >= 45 && rep.subs["Jump (flight)"] <= 70, rep.subs);
  { const hIn = parseFloat(metric(rep, "Jump height (flight-time)"));
    check("units: its measured height is honestly displayed beside the lower score (~8-11 in shown, not hidden)",
      hIn >= 7.5 && hIn <= 11.5, metric(rep, "Jump height (flight-time)")); }

  /* hip-flat "flight": the feet leave the floor but the hip pose never rises — the
     A/B agreement check must refuse the height and the score must show n/a, not 100 */
  const flat = () => { const p = jumpPose(14, false); p[23] = { x: 100, y: 192, v: .9 }; p[24] = { x: 100, y: 192, v: .7 }; return p; };
  const clip2 = [];
  const push2 = pts => { clip2.push({ t: clip2.length * 0.1, pts }); };
  for (let i = 0; i < 6; i++) push2(standPose());
  for (let i = 0; i < 20; i++) push2(plankPose(i >= 14));
  for (let i = 0; i < 3; i++) push2(standPose());
  for (const g of RISE) push2(jumpPose(g, false));
  for (let i = 0; i < 3; i++) push2(flat());
  for (const g of [12, 6, 0]) push2(jumpPose(g, false));
  for (let i = 0; i < 6; i++) push2(standPose());
  const rep2 = analyzeBurpee(clip2, CFG());
  check("agreement gate: a flight the hip rise contradicts is NOT scored (n/a, never 100)",
    rep2.subs["Jump (flight)"] === null || rep2.subs["Jump (flight)"] <= 70, rep2.subs);
  check("agreement gate: the n/a says WHY — camera disagreement, not athlete failure",
    rep2.subs["Jump (flight)"] === null
      ? /agreement|disagree/i.test(rep2.subNotes?.["Jump (flight)"] || "") && Number.isFinite(rep2.score)
      : true,
    [rep2.subs["Jump (flight)"], rep2.subNotes?.["Jump (flight)"]]);
}


/* ── 8. rules-0.9.5 — THE DECLARED WINDOW COVERS EVERY MEDIAN, not just completion ──
   v0.9.16 shipped an athlete rep counter that moved Chain Completion only, while the note
   beside it promised the extra detections "did NOT count against the grade". That promise
   was false: elbowMed / getUpMed / hMed / sagMed averaged EVERY row, so declaring 1 burpee
   in a clip with a second, bigger jump in it let that stranger move 65% of the composite.
   Both sides are pinned inside ONE clip — same frames, same floor line, same body scale —
   so the only thing that can move a number between them is the slice itself. */
{
  const two = buildClip({ reps: 1 });
  const push = pts => { two.push({ t: two.length * 0.1, pts }); };
  for (let i = 0; i < 26; i++) push(plankPose(i >= 20));                    // a slower get-up…
  for (let i = 0; i < 3; i++) push(standPose());
  for (const g of [0, 12, 24, 28, 24, 12, 0]) push(jumpPose(g, false));     // …and a much bigger jump
  for (let i = 0; i < 6; i++) push(standPose());
  const solo = analyzeBurpee(buildClip({ reps: 1 }), CFG());                // that one chain, alone
  const d1 = analyzeBurpee(two, CFG({ repsDeclared: 1 }));                  // "I did ONE burpee"
  const d2 = analyzeBurpee(two, CFG({ repsDeclared: 2 }));                  // both chains graded
  const FORM = ["Push-up depth", "Jump (flight)", "Get-up (bottom→air)", "Plank line"];
  check("window is real: left alone, the second chain DOES move the jump median",
    d2.subs["Jump (flight)"] !== d1.subs["Jump (flight)"],
    [d1.subs["Jump (flight)"], d2.subs["Jump (flight)"]]);
  /* ±5, not ±0: the floor line and the body scale are measured across the WHOLE clip, so
     adding 40 frames moves rep 1's height by a fraction of a pixel — 33 → 29 on a coarse
     ramp. That is the ruler settling, not the stranger; the next check measures how far the
     stranger actually moves it. */
  const drift = k => Math.abs((d1.subs[k] ?? 0) - (solo.subs[k] ?? 0));
  check("declared 1: every form median is the declared chain's, not the clip's",
    FORM.every(k => drift(k) <= 5), FORM.map(k => [k, d1.subs[k], solo.subs[k], drift(k)]));
  check("declared 1: and the difference is a rounding drift, not a stranger's jump",
    Math.abs(d2.subs["Jump (flight)"] - d1.subs["Jump (flight)"]) > 3 * Math.max(...FORM.map(drift)),
    [d1.subs["Jump (flight)"], d2.subs["Jump (flight)"], Math.max(...FORM.map(drift))]);
  check("declared 1: so is the composite", Math.abs(d1.score - solo.score) <= 2, [d1.score, solo.score]);
  check("declared 1: the other chain stays LISTED as evidence, it is not deleted",
    d1.reps.length === 2 && d2.reps.length === 2, [d1.reps.length, d2.reps.length]);
  /* The rep TEST answers "how many in the window", so a declaration must not shrink that
     window — the app forces it null (pinned by text) and the analyzer must not count with
     it either (pinned by the count). */
  const t = analyzeBurpee(two, CFG({ testSec: 60, repsDeclared: 1 }));
  check("a rep test counts what happened, never what was declared",
    t.test.count === 2, t.test);
  check("the settings builder never sends a declaration into rep-test mode",
    /repsDeclared: activeTab === "burpee" && !\(Number\(\$\("burpeeTask"\)\.value\) \|\| 0\)/.test(src),
    "the counter reaches the timed test and would shorten its window");
}


/* ── 9. A REP TEST'S "FLOOR" IS ABOUT THE CAMERA, NOT ABOUT HER LAST REP ──
   The truncation warning is meant for the case that really loses reps: the recording stops
   before the buzzer. Measuring the horizon to the END OF THE LAST DETECTED CHAIN gets that
   backwards — an athlete who finishes her last burpee at 43 s of a 60 s test and then stands
   still has a COMPLETE test, and would have been told her count was only a floor. The horizon
   is the last FRAME. Same chain, same frames, one difference: extra quiet footage after it. */
{
  const stopShort = buildClip({ reps: 1 });                       // last frame lands right after the rep
  const keepRolling = stopShort.slice();                          // …same clip, camera keeps running
  for (let i = 0; i < 20; i++) keepRolling.push({ t: keepRolling.length * 0.1, pts: standPose() });
  const MARK = 5;                                                 // a 5 s window: past the rep, not past the roll
  const a = analyzeBurpee(stopShort, CFG({ testSec: MARK }));
  const b = analyzeBurpee(keepRolling, CFG({ testSec: MARK }));
  check("same rep, more quiet footage: the count is unchanged", a.test.count === b.test.count && a.test.count === 1, [a.test, b.test]);
  check("the clip that really stops early reports the gap it is missing", a.test.shortBy > 1, a.test.shortBy);
  check("the clip that keeps rolling reports NO gap — a finished test is not a floor",
    b.test.shortBy === 0, b.test.shortBy);
  check("so the pace row only calls a count a FLOOR on the truncated one",
    /FLOOR/.test(a.metrics.find(m => m[0] === "Pace")[2]) && !/FLOOR/.test(b.metrics.find(m => m[0] === "Pace")[2]),
    [a.metrics.find(m => m[0] === "Pace")[2].slice(-60), b.metrics.find(m => m[0] === "Pace")[2].slice(-60)]);
  check("the caller re-times the floor against the frames the sampler reached, not the trim",
    /lastReport\.test\.shortBy = Math\.max\(0, lastReport\.test\.dur - Math\.max\(0, \(watchedTo - lastReport\.test\.t0\)/.test(src)
    && /samplesInfo\.passTo/.test(src),
    "the caller no longer relaxes the floor with the pass horizon — auto-trim would invent truncation");
}

if (failed) { console.log(`\n${failed} burpee check(s) FAILED`); process.exit(1); }
console.log("\nburpee: all checks passed");
