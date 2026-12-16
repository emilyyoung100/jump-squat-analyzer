/* Regression tests for the push-up rating (analyzePushUp), which follows the
   manuscript's Fig. 4(b) and Section IV.F:
     · ONE side of the body is measured (the side with the higher mean landmark
       confidence), not an average of sides;
     · every length is a RATIO against the median shoulder-to-ankle pixel distance
       (shoulder-to-knee for the knee variant) — no push-up measure in metres;
     · the bottom is the extremum of smoothed SHOULDER height;
     · two alignment measures: the BREAK angle at the hip (straight = 0) and the
       signed CHORD OFFSET, positive downward, which is what separates a sag from a pike;
     · the pass rule = extension gate + bottom elbow limit + the two SIGNED body-line gates (no unsigned chord limit — with |chord| equal to whichever of sag/pike is non-zero, a limit above the signed pair can never bind: audit finding E1),
       and the break angle does NOT enter the rule (it enters smoothness only, with a
       10° allowance); the rule is shown beside the result so the verdict is auditable.
   Same honest bridge as the other tests: the shipped functions are lifted out of
   app.js by source text, so these exercise the real analyzer. */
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
const oneLiner = re => { const m = src.match(re); if (!m) throw new Error("not found: " + re); return m[0]; };
const FNS = ["function ang(a, b, c)", "function smooth(a, w = 5)", "function perFrame(samples, fn)",
             "function bodyScale(samples, heightCm)",
             "function ramp(x, pts)", "function findShoulderBottoms", "function shoulderDips",
             "function dipProminences", "function roughBottoms",
             "function worstSide(geom)", "function worstLineChord(geom)",
             "function analyzePushUp(samples, cfg)",
             "function pushFeedback(m)", "function pushPerspective(reps, depth, cfg, variant,"];
const body = [
  ...src.split(/\r?\n/).filter(l => CONSTANTS.test(l)),
  oneLiner(/^const PUSH_RULE = .*$/m),
  oneLiner(/^const PUSH_RULE_INCLINE = .*$/m),
  ...FNS.map(grab),
  "return { analyzePushUp };"
].join("\n");
/* a factory, because some checks need to tell the analyzer what the sampling pass
   actually reached (see the truncated-pass spec at the end of this file) */
const buildRig = (si = null, extra = {}) => new Function("LM", "trimMetrics", "showIn", "showCm", "clamp01",
  "cmToIn", "showLb", "samplesInfo", "MODEL_NAME", "srcVideo", '"use strict";' + body)
  (LM, () => [], cm => (cm / 2.54).toFixed(1) + " in", cm => cm.toFixed(1) + " cm",
   x => Math.max(0, Math.min(1, x)), cm => cm / 2.54, kg => (kg * 2.205).toFixed(0) + " lb", si, "test-model",
   { videoWidth: extra.videoWidth || 640, videoHeight: extra.videoHeight || 480 });
const { analyzePushUp } = buildRig();

const CFG = o => Object.assign({ heightCm: 168, bodyweightKg: 62, view: "side", variant: "auto",
                                 level: "recreational", timeScale: 1 }, o);
let failed = 0;
function check(name, cond, got) {
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${cond ? "" : "   got: " + JSON.stringify(got)}`);
  if (!cond) failed++;
}

/* ── synthetic side-view push-up ─────────────────────────────────────────────
   Hands and toes are PLANTED (the support points are the ruler). Arm segments are
   30 px each, so the elbow angle is exact by construction: ~180° at the top, 90° at
   the bottom, 120° for a shallow rep. The hip and knee always sit ON the
   shoulder→toe line, so a correct rep reads a chord offset of 0°, and sagPx/pikePx
   inject a known, measurable fault. */
const P = (x, y) => ({ x, y, v: 1 });
const FLOOR = 278, HAND = { x: 60, y: 278 }, TOE = { x: 190, y: 278 };
/* arm segments are 34 px each, so the elbow angle is exact by construction: ~180° at the
   top, 90° at the bottom, 120° for the shallow rep. */
const SHO_TOP = { x: 62, y: 210 }, ELB_TOP = { x: 62, y: 244 };
const SHO_BOT = { x: 86.5, y: 238 }, ELB_BOT = { x: 93.4, y: 271.3 };
const SHO_SHALLOW = { x: 74.7, y: 221 }, ELB_SHALLOW = { x: 83.9, y: 253.8 };
const lerp = (a, b, u) => ({ x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u });

function pushPose(u, { sagPx = 0, pikePx = 0, shallow = false, noLockout = false, jitter = false, rigidArm = false, t = 0 } = {}) {
  const p = Array.from({ length: 33 }, () => P(0, 0));
  let sho = lerp(SHO_TOP, shallow ? SHO_SHALLOW : SHO_BOT, u);
  let elb = lerp(ELB_TOP, shallow ? ELB_SHALLOW : ELB_BOT, u);
  if (noLockout && u < 0.5) {                       // the arm never clears the extension gate at the top
    sho = { x: sho.x, y: sho.y + 4 };
    elb = { x: elb.x + 12, y: elb.y + 8 };
  }
  /* jitter = a jerky descent and a hip that wanders: the two wobble measures of the
     method (shoulder jerk, hip offset scatter) exist to see exactly this */
  if (jitter) {
    sho = { x: sho.x, y: sho.y + (Math.sin(t * 137) + Math.sin(t * 61)) * 1.6 };
    elb = { x: elb.x, y: elb.y + Math.sin(t * 97) * 1.4 };
  }
  const jitH = jitter ? Math.sin(t * 29) * 5.5 : 0;
  /* rigidArm = the arm the tracker cannot resolve folding: the elbow is put ON the straight
     shoulder→hand line, so the angle reads ~180° at the bottom exactly as it does at the
     top, while the BODY travels through a real push-up. */
  if (rigidArm) elb = lerp(sho, HAND, 0.5);
  const onLine = f => ({ x: sho.x + (TOE.x - sho.x) * f, y: sho.y + (TOE.y - sho.y) * f });
  const hip = onLine(0.45), kne = onLine(0.72);
  const drop = (sagPx - pikePx) * u;                // the fault grows as she descends
  p[LM.NOSE] = P(sho.x - 14, sho.y - 12);
  p[LM.L_EAR] = P(sho.x - 16, sho.y - 14); p[LM.R_EAR] = P(sho.x - 12, sho.y - 14);
  for (const [dx, s] of [[0, "L"], [4, "R"]]) {
    const put = (k, q) => { p[LM[s + "_" + k]] = P(q.x + dx, q.y); };
    put("SHO", sho); put("ELB", elb); put("WRI", HAND);
    put("HIP", { x: hip.x, y: hip.y + drop + jitH }); put("KNE", kne); put("ANK", TOE);
    put("HEE", { x: TOE.x + 6, y: FLOOR + 4 }); put("FOO", { x: TOE.x - 8, y: FLOOR + 2 });
  }
  return p;
}
function pushClip(n, opts = {}) {
  const down = 0.5, hold = 0.15, up = 0.4, top = 0.45, cyc = down + hold + up + top;
  const ss = u => u * u * (3 - 2 * u);
  const out = [];
  /* stop just after the last rep's top: running on would start another descent and the
     clip would honestly contain one more rep than the test asked for */
  for (let t = 0; t < n * cyc - 0.1; t += 1 / 30) {
    const x = t % cyc;
    const u = x < down ? ss(x / down) : x < down + hold ? 1
      : x < down + hold + up ? 1 - ss((x - down - hold) / up) : 0;
    out.push({ t, pts: pushPose(u, { ...opts, t }) });
  }
  return out;
}
/* The same clip rescaled in pixels: a push-up measure is a RATIO, so moving the
   camera closer must not change the rating by a single degree. */
const rescale = (clip, k) => clip.map(f => ({ t: f.t, pts: f.pts.map(q => ({ x: q.x * k, y: q.y * k, v: q.v })) }));

const clean = analyzePushUp(pushClip(4), CFG({}));
const per = clean.geom.per;

check("clean set: 4 reps counted", per.length === 4, per.length);
check("clean set: every rep passes the rule", per.every(r => r.compliant), JSON.stringify(per.map(r => r.why)));
check("clean set: measured on ONE side, and it says which",
  ["left", "right"].includes(clean.geom.side) && Number.isFinite(clean.geom.sideConf?.left),
  JSON.stringify(clean.geom.sideConf));
check("clean set: elbow clears the 145° gate at the top and drops under 105° at the bottom",
  per.every(r => r.topElbow >= 145 && r.elbow <= 105), JSON.stringify(per.map(r => [r.elbow, r.topElbow])));
check("clean set: a straight body reads a ~0° chord offset",
  per.every(r => Math.abs(r.chord) < 2), JSON.stringify(per.map(r => r.chord)));
check("clean set: break angle ~0 (a straight body reads zero, per Fig. 4(b))",
  per.every(r => r.brk < 4), JSON.stringify(per.map(r => r.brk)));
check("clean set: depth also reported as a body-length ratio, not a joint angle alone",
  per.every(r => r.depthBody > 0.05), JSON.stringify(per.map(r => r.depthBody)));
check("clean set: the ruler is the median shoulder-to-support pixel distance",
  Number.isFinite(clean.geom.Lpx) && clean.geom.Lpx > 100 && /shoulder/.test(clean.geom.scaleName || ""),
  JSON.stringify([clean.geom.Lpx, clean.geom.scaleName]));
check("clean set: no push-up LENGTH is reported in inches or centimetres",
  !clean.metrics.some(m => /\d+(\.\d+)? (in|cm)\b/.test(String(m[1]))),
  JSON.stringify(clean.metrics.map(m => m.slice(0, 2))));

/* ── the pass rule, as the manuscript states it, displayed beside the result ── */
check("rule: the manuscript's own numbers are the ones used",
  clean.rule.topGate === 145 && clean.rule.bottomLimit === 105 && clean.rule.chordMax === undefined &&
  clean.rule.sagMax === 14 && clean.rule.pikeMax === 14 && clean.rule.breakAllow === 10,
  JSON.stringify(clean.rule));
check("rule: no unsigned chord limit exists to be audited (E1 - it could never bind before the signed pair)",
  clean.rule.chordMax === undefined && !/chordMax/.test(JSON.stringify(clean.rule)), JSON.stringify(clean.rule));
check("rule: shown to the user (an auditable pass criterion)",
  (clean.perspective || []).some(r => /145/.test(r.txt) && /105/.test(r.txt) && /14/.test(r.txt)),
  JSON.stringify((clean.perspective || []).map(r => r.txt.slice(0, 70))));
check("rule: the break angle never gates a rep — it feeds smoothness only",
  per.every(r => r.compliant || !/break/i.test(r.why)), JSON.stringify(per.map(r => r.why)));

/* ── sag vs pike: the signed chord offset is what Fig. 4(b) is for ── */
const sag = analyzePushUp(pushClip(4, { sagPx: 25 }), CFG({}));
check("sag: measured POSITIVE, and roughly as big as injected",
  sag.geom.per.every(r => r.chord > 5 && r.chord < 14), JSON.stringify(sag.geom.per.map(r => r.chord)));
check("sag: named a sag, never a pike",
  sag.geom.per.every(r => r.sag > 0 && r.pike === 0), JSON.stringify(sag.geom.per.map(r => [r.sag, r.pike])));
check("sag: inside the signed limits, so still a legal rep",
  sag.geom.per.every(r => r.compliant), JSON.stringify(sag.geom.per.map(r => r.why)));
check("sag: but scored below the clean set",
  sag.subs["Body line (chord offset)"] < clean.subs["Body line (chord offset)"],
  JSON.stringify([sag.subs["Body line (chord offset)"], clean.subs["Body line (chord offset)"]]));

const bigSag = analyzePushUp(pushClip(4, { sagPx: 45 }), CFG({}));
check("big sag: rejected, naming the rule and its number",
  bigSag.geom.per.every(r => !r.compliant && /sag/i.test(r.why) && /14/.test(r.why)),
  JSON.stringify(bigSag.geom.per.map(r => r.why)));

const pike = analyzePushUp(pushClip(4, { pikePx: 45 }), CFG({}));
check("pike: measured NEGATIVE — the sign that separates it from a sag",
  pike.geom.per.every(r => r.chord < -14 && r.pike > 14 && r.sag === 0), JSON.stringify(pike.geom.per.map(r => [r.chord, r.sag, r.pike])));
check("pike: rejected as a PIKE, not as a sag",
  pike.geom.per.every(r => !r.compliant && /pike/i.test(r.why) && !/sag/i.test(r.why)),
  JSON.stringify(pike.geom.per.map(r => r.why)));

/* ── the other two gates: depth and the top extension gate ── */
const shallow = analyzePushUp(pushClip(4, { shallow: true }), CFG({}));
check("shallow set: still counted as reps (a rep is a rep), then failed on depth",
  shallow.geom.per.length >= 3 && shallow.geom.per.every(r => !r.compliant && /depth/i.test(r.why) && /105/.test(r.why)),
  JSON.stringify(shallow.geom.per.map(r => [r.elbow, r.why])));
check("shallow set: the depth sub-score drops hard",
  shallow.subs["Depth (elbow @ bottom)"] <= clean.subs["Depth (elbow @ bottom)"] - 30,
  JSON.stringify([shallow.subs["Depth (elbow @ bottom)"], clean.subs["Depth (elbow @ bottom)"]]));

const nolock = analyzePushUp(pushClip(4, { noLockout: true }), CFG({}));
check("no lockout: the extension gate fails it and says 145°",
  nolock.geom.per.every(r => !r.compliant && /lock|extension/i.test(r.why) && /145/.test(r.why)),
  JSON.stringify(nolock.geom.per.map(r => [r.topElbow, r.why])));

/* ── scale freedom: the paper's central claim about push-up measures ── */
{
  /* the SAG clip, rescaled: the whole point is that the angle the rule judges does not
     move when the camera moves. (Comparing a clean set against a fault set would compare
     the fault, not the scale.) */
  const near = analyzePushUp(rescale(pushClip(4, { sagPx: 25 }), 1.7), CFG({}));
  const far = analyzePushUp(rescale(pushClip(4, { sagPx: 25 }), 0.55), CFG({}));
  const med_ = a => { const s = a.slice().sort((x, y) => x - y); return s[s.length >> 1]; };
  const cA = med_(sag.geom.per.map(r => r.chord)), cB = med_(near.geom.per.map(r => r.chord)), cC = med_(far.geom.per.map(r => r.chord));
  check("scale freedom: the chord offset is the same angle at 1.7x and 0.55x zoom",
    Math.abs(cA - cB) < 0.6 && Math.abs(cA - cC) < 0.6, JSON.stringify([cA, cB, cC].map(v => +v.toFixed(2))));
  check("scale freedom: so is the score",
    Math.abs(sag.score - near.score) <= 2 && Math.abs(sag.score - far.score) <= 2,
    JSON.stringify([sag.score, near.score, far.score]));
  const tall = analyzePushUp(pushClip(4, { sagPx: 25 }), CFG({ heightCm: 190 }));
  check("scale freedom: and it does not depend on the stature typed in either",
    Math.abs(tall.score - sag.score) <= 2 && Math.abs(med_(tall.geom.per.map(r => r.chord)) - cA) < 0.3,
    JSON.stringify([tall.score, sag.score]));
}

/* ── consistency: the paper's two wobble measures, normalised by body length ── */
{
  const w = analyzePushUp(pushClip(4, { jitter: true }), CFG({}));
  check("wobble: hip and shoulder wobble are reported as ratios of body length",
    w.geom.per.every(r => r.hipWobble >= 0 && r.shWobble >= 0 && r.hipWobble < 0.5),
    JSON.stringify(w.geom.per.map(r => [+r.hipWobble.toFixed(3), +r.shWobble.toFixed(3)])));
  check("smoothness: it is a sub-score, and jitter costs points",
    w.subs["Smoothness (wobble + break)"] <= clean.subs["Smoothness (wobble + break)"] + 2 &&
    w.subs["Smoothness (wobble + break)"] < clean.subs["Smoothness (wobble + break)"],
    JSON.stringify([w.subs["Smoothness (wobble + break)"], clean.subs["Smoothness (wobble + break)"]]));
}

/* ── per-rep evidence and the frames the coaching points at ── */
{
  check("breakdown: each rep row carries its evidence in the paper's units",
    sag.reps.length === 4 && sag.reps.every(r => r.cells.some(c => /°/.test(c)) && r.cells.some(c => /sag|pike|line/i.test(c))),
    JSON.stringify(sag.reps.map(r => r.cells)));
  const ts = new Set((sag.feedback || []).filter(f => f.t != null).map(f => f.t.toFixed(2)));
  check("coaching: cues point at several distinct frames, not one shared instant",
    ts.size >= 3, JSON.stringify((sag.feedback || []).map(f => `${f.area}@${f.t}`)));
  check("coaching: the advice names the fault the figure measures (sag, not a vague 'plank')",
    (sag.feedback || []).some(f => /sag/i.test(f.tip) && /°/.test(f.tip)),
    JSON.stringify((sag.feedback || []).map(f => f.area)));
  check("graph data: the trace the rule was judged on ships with the report",
    Array.isArray(sag.geom.elbowTrace) && sag.geom.elbowTrace.length === sag.geom.shTrace.length &&
    sag.geom.elbowTrace.length > 100,
    JSON.stringify([sag.geom.elbowTrace?.length, sag.geom.shTrace?.length]));
  check("graph data: the rep bottoms and tops the graph marks are timed in order",
    sag.geom.bottoms.length === 4 && sag.geom.bottoms.every((b, i) => i === 0 || b > sag.geom.bottoms[i - 1]) &&
    sag.geom.tops.every((tp, i) => tp !== null && (i === 0 || tp < sag.geom.bottoms[i])),
    JSON.stringify([sag.geom.bottoms, sag.geom.tops]));
  /* ── the unreadable arm: a floor clip that hides the fold ─────────────────────
   Floor work hides one arm behind the torso and snaps the wrist onto the head, so the
   elbow angle can read flat all the way through a real set. The rating must then NOT
   reject reps on the two arm rules (it never saw an arm), must fall back to the body's
   own descent, and must leave symmetry unscored instead of inventing it. */
{
  const rigid = analyzePushUp(pushClip(4, { rigidArm: true }), CFG({}));
  const rp = rigid.geom.per;
  check("rigid arm: the fold really is unreadable in this fixture",
    rigid.geom.armReadable === false, JSON.stringify([rigid.geom.armReadable, rigid.geom.armSpread]));
  check("rigid arm: the reps are still counted from the shoulder's travel",
    rp.length === 4, rp.length);
  check("rigid arm: no rep is rejected on an arm rule it could not be judged by",
    rp.every(r => r.compliant && !/elbow|lockout/i.test(r.why)), JSON.stringify(rp.map(r => r.why)));
  check("rigid arm: depth is scored on the descent, and it is a real number",
    rp.every(r => Number.isFinite(r.dropBody) && r.dropBody > 0.1), JSON.stringify(rp.map(r => r.dropBody)));
  check("rigid arm: symmetry is left unscored rather than guessed",
    rigid.subs["Left/right symmetry"] === null, JSON.stringify(rigid.subs));
  check("rigid arm: the score still stands with five sub-scores",
    Number.isFinite(rigid.score) && rigid.score > 0 && rigid.score <= 100, rigid.score);
  check("rigid arm: the rule row says which two rules were not applied",
    (rigid.perspective || []).some(r => r.tier === "rule" && /could NOT be checked/.test(r.txt)),
    JSON.stringify((rigid.perspective || []).map(r => r.txt.slice(0, 60))));
  check("rigid arm: the elbow metric rows say NOT APPLIED instead of quoting a guess",
    rigid.metrics.some(m => /Elbow angle @ bottom/.test(m[0]) && /NOT APPLIED/.test(String(m[2]))) &&
    rigid.metrics.some(m => /Elbow angle @ top/.test(m[0]) && /NOT APPLIED/.test(String(m[2]))),
    JSON.stringify(rigid.metrics.filter(m => /Elbow angle/.test(m[0]))));
  check("rigid arm: symmetry's own row is n/a, not a fabricated angle",
    rigid.metrics.some(m => /asymmetry/i.test(m[0]) && m[1] === "n/a"),
    JSON.stringify(rigid.metrics.filter(m => /asymmetry/i.test(m[0]))));
  check("rigid arm: the breakdown rows drop arm numbers and show the descent",
    rigid.reps.every(r => r.cells.some(c => /drop .* body-len/.test(c)) &&
                           !r.cells.some(c => /^elbow /.test(c))),
    JSON.stringify(rigid.reps.map(r => r.cells)));
  check("rigid arm: the advice stops quoting elbow degrees",
    rigid.feedback.some(f => f.area === "Depth" && /body-lengths|BODY descends|body descends/i.test(f.tip)) &&
    !rigid.feedback.some(f => /\d+° elbows|Bottom elbow/.test(f.tip)),
    JSON.stringify(rigid.feedback.map(f => f.tip.slice(0, 50))));
}

check("measures: the shoulder really came down about a fifth of a body length",
    per.every(r => r.dropBody > 0.14 && r.dropBody < 0.28), JSON.stringify(per.map(r => +r.dropBody.toFixed(3))));
}

/* ── the pass that never reached the reps ───────────────────────────────────
   On a slow machine (or at 120 fps on a long clip) the landmarking hits its own time
   limit a couple of seconds in. The frames it did land can look exactly like a body that
   will not descend — and the old report told the athlete their FILM was bad, when the
   truth was that the analysis had not looked at the film yet. Two things follow: the
   coverage has to be measurable, and the message has to name the real cause. */
{
  /* passCoverage(): what did the pose pass actually reach? */
  const covRig = si => new Function("samplesInfo", '"use strict";\n' + grab("function passCoverage") + "\nreturn passCoverage;")(si);
  const cov = si => covRig(si)();
  const full = { scanned: 400, frames: 400, passFrom: 0, passTo: 30, passTarget: 30, budgetHit: false };
  const cut  = { scanned: 34, frames: 34, passFrom: 0.1, passTo: 1.6, passTarget: 44, budgetHit: true };

  check("coverage: a pass that reached the end of the clip reports nothing wrong",
    cov(full) === null, cov(full));
  check("coverage: a pass stopped by its time limit is reported with its numbers",
    cov(cut) && Math.abs(cov(cut).reached - 1.5) < 0.05 && cov(cut).target === 44 && cov(cut).hardStop === true,
    cov(cut));
  check("coverage: reaching the end is fine even when auto-trim later cut the clip down",
    cov({ ...full, trim: { from: 4, to: 9, trimmed: 25, how: "test", rate: 12 } }) === null,
    cov({ ...full, trim: { from: 4, to: 9, trimmed: 25, how: "test", rate: 12 } }));

  /* A body that is simply not moving: what the truncated Elisha/Nessie/Ethan clips looked like. */
  const still = Array.from({ length: 60 }, (_, i) => ({ t: i / 30, pts: pushPose(0, {}) }));
  const threw = fn => { try { fn(); return ""; } catch (e) { return String(typeof e === "string" ? e : e.message); } };

  const msgCut = threw(() => buildRig(cut).analyzePushUp(still, CFG({})));
  const msgFull = threw(() => buildRig(full).analyzePushUp(still, CFG({})));

  check("truncated pass: it says how much of the clip was actually landmarked",
    /only landmarked 1\.5 s of a 44\.0 s clip/.test(msgCut), msgCut.slice(0, 140));
  check("truncated pass: it names the time limit and the fix that applies (the sample rate)",
    /time limit/.test(msgCut) && /[Ll]ower the Sample rate/.test(msgCut), msgCut.slice(120, 330));
  check("truncated pass: it does NOT blame the recording for what was a cut short",
    !/the file is the problem, not the athlete/.test(msgCut) && /not necessarily a bad recording/.test(msgCut),
    msgCut.slice(-260));
  check("full pass, still body: the recording really is the suspect, and it says so",
    /skeleton the tracker could not follow/.test(msgFull) && /the file is the problem, not the athlete/.test(msgFull) &&
      !/only landmarked/.test(msgFull), msgFull.slice(0, 130));
}

/* ── a rep that takes its time ───────────────────────────────────────────────
   Every clip above turns around in under a second, which is how the segmentation was
   written and how the real footage arrived: a coached push-up goes DOWN over ~2.5 s and
   UP over ~2.5 s. Measuring a dip against the highest shoulder within ±0.45 s of it read
   that 197 px descent as 19 px, and a clean set on a real clip came back "No push-up reps
   detected" while the elbows on the very same frames folded 58°. So dip depth is measured
   from the top the body came down from, and these clips are what the fix is checked on. */
{
  function tempoClip({ reps = 1, down = 2.5, hold = 0.4, up = 2.5, rest = 0.6,
                       rate = 13, driftPx = 0, opts = {} } = {}) {
    const cyc = down + hold + up + rest, ss = u => u * u * (3 - 2 * u), out = [];
    const span = reps * cyc;
    for (let t = 0; t < span - 0.1; t += 1 / rate) {
      const x = t % cyc;
      const u = x < down ? ss(x / down) : x < down + hold ? 1
        : x < down + hold + up ? 1 - ss((x - down - hold) / up) : 0;
      const dy = driftPx * (t / span);                       // the whole body slides as she fatigues
      out.push({ t, pts: pushPose(u, { ...opts, t }).map(q => ({ x: q.x, y: q.y + dy, v: q.v })) });
    }
    return out;
  }
  const threw2 = fn => { try { fn(); return ""; } catch (e) { return String(typeof e === "string" ? e : e.message); } };

  const one = analyzePushUp(tempoClip({ reps: 1 }), CFG({}));
  check("slow tempo: one rep down 2.5 s and back up 2.5 s is counted (Ethan's shape)",
    one.geom.per.length === 1, JSON.stringify({ reps: one.geom.per.length, why: one.geom.per.map(r => r.why) }));
  check("slow tempo: and it is ONE rep, not the descent chopped into pieces",
    one.geom.per.length === 1 && one.geom.per.every(r => r.compliant),
    JSON.stringify(one.geom.per.map(r => [r.elbow?.toFixed(0), r.topElbow?.toFixed(0), r.compliant])));

  const three = analyzePushUp(tempoClip({ reps: 3 }), CFG({}));
  check("slow tempo: three of them are counted as three", three.geom.per.length === 3, three.geom.per.length);
  check("slow tempo: the depth is still the real descent (measured from the top, not from 0.45 s ago)",
    three.geom.per.every(r => r.dropBody > 0.14 && r.dropBody < 0.28),
    JSON.stringify(three.geom.per.map(r => +r.dropBody.toFixed(3))));
  check("slow tempo: no rep is called a fault for being slow, and the score stands",
    three.geom.per.every(r => r.compliant) && three.score >= 90,
    JSON.stringify([three.score, three.subs?.Tempo ?? three.subs?.tempo]));
  check("slow tempo: one rep has no period to time, so the row says n/a, not 0.00 s/rep",
    one.metrics.some(m => m[0] === "Rep tempo" && m[1] === "n/a"),
    JSON.stringify(one.metrics.filter(m => /tempo/i.test(String(m[0])))));

  const slid = analyzePushUp(tempoClip({ reps: 3, driftPx: 0.15 * 140 }), CFG({}));
  check("drift: sliding down 15% of a body length across the set neither adds nor loses a rep",
    slid.geom.per.length === 3, slid.geom.per.length);

  /* The other side of the same coin: depth credited from the LOWER of the two tops is the
     smaller round trip, so a body that only slides down never registers a dip at all. Drift
     cannot buy a rep, which is the property that makes the wider window safe to take. */
  const slidOnly = Array.from({ length: 80 }, (_, i) => {
    const t = i / 13, p = pushPose(0, { t });
    const dy = 0.5 * 140 * (t / (80 / 13));
    return { t, pts: p.map(q => ({ x: q.x, y: q.y + dy, v: q.v })) };
  });
  const msgSlide = threw2(() => analyzePushUp(slidOnly, CFG({})));
  check("drift: a body that only slides down, and never comes back up, is not a set of reps",
    /No push-up reps detected/.test(msgSlide) && !/skeleton the tracker could not follow/.test(msgSlide),
    msgSlide.slice(0, 150));
}

/* ── when our own window is what cut the set ────────────────────────────────
   Auto-trim keeps the part of the clip where it thinks the reps are. A narrow miss by that
   window looks identical to an athlete who will not descend, and the old message sent people
   off to re-film a clip that was already good. So a hard trim in the run data is disclosed. */
{
  const covRig2 = si => new Function("samplesInfo", '"use strict";\n' + grab("function passCoverage") + "\nreturn passCoverage;")(si);
  const full = { scanned: 400, frames: 400, passFrom: 0, passTo: 30, passTarget: 30, budgetHit: false };
  const still = Array.from({ length: 60 }, (_, i) => ({ t: i / 30, pts: pushPose(0, {}) }));
  const threw3 = fn => { try { fn(); return ""; } catch (e) { return String(typeof e === "string" ? e : e.message); } };
  /* Ethan's real numbers: a 7.8 s clip, landmarked all the way through, that auto-trim then
     cut down to the bottom of one rep. */
  const trimmed = { scanned: 104, frames: 104, passFrom: 0.03, passTo: 7.71, passTarget: 7.77, budgetMs: 45000,
                    trim: { from: 3.3, to: 4.8, trimmed: 6.2, how: "1 arm-fold found", rate: 15 } };

  check("coverage: a pass that reached the end is clean even when auto-trim cut hard afterwards",
    covRig2(trimmed)() === null, covRig2(trimmed)());
  const msgTrim = threw3(() => buildRig(trimmed).analyzePushUp(still, CFG({})));
  check("auto-trim: the failure message owns the cut, with its numbers",
    /Auto-trim kept only 3\.3/.test(msgTrim) && /cut 6\.2 s as dead time/.test(msgTrim),
    msgTrim.slice(-240));
  check("auto-trim: and it offers the switch to turn off, instead of a re-filming",
    /Auto-trim dead time/.test(msgTrim) && /the window was wrong, not the filming/.test(msgTrim),
    msgTrim.slice(-200));
  const msgCut2 = threw3(() => buildRig({ scanned: 34, frames: 34, passFrom: 0.1, passTo: 1.6,
                                          passTarget: 44, budgetHit: true }).analyzePushUp(still, CFG({})));
  check("auto-trim: a pass that never reached the reps is still reported as that, not as a trim problem",
    !/Auto-trim kept only/.test(msgCut2) && /only landmarked/.test(msgCut2), msgCut2.slice(0, 130));
}

/* ---- v0.9.22 · the work row: watts are watts, travel is measured, count is ----
   evidence. The old row divided watts by 1000 (kJ/min/60 = kW, labelled W — a
   60 W set printed “0.06 W avg” with no test anywhere to notice), counted every
   detected rep at the median travel, and when the shoulder descent was unreadable
   it fell back to a MADE-UP 0.65 m of travel — confident joules under a depth row
   that said n/a. All three are pinned below. */
{
  const durOf = (c) => c.at(-1).t - c[0].t;
  const clip4 = pushClip(4);
  const rep4 = analyzePushUp(clip4, CFG({}));
  const row = rep4.metrics.find(m => m[0] === "Est. total work");
  const kj = row ? +String(row[1]).replace(" kJ", "") : NaN;
  const wPrinted = row ? +(String(row[2]).match(/(\d+) W avg/) || [])[1] : NaN;
  check("work: the printed watts equal the printed kJ over the clip seconds (was: kW labelled W)",
    Math.abs(wPrinted - kj * 1000 / durOf(clip4)) <= 2.5, `${wPrinted} W vs ${kj} kJ / ${durOf(clip4).toFixed(1)} s`);
  check("work: the row states the rep count its average stands on",
    !!row && /over \d+ reps whose descent was measured/.test(row[2]), row && row[2].slice(0, 90));
  const clip1 = pushClip(1);
  const row1 = analyzePushUp(clip1, CFG({})).metrics.find(m => m[0] === "Est. total work");
  check("work: a one-rep set says one repetition carries the whole figure",
    !!row1 && row1[2].includes("one repetition carries the whole figure") && /over 1 rep /.test(row1[2]),
    row1 && row1[2].slice(0, 90));
  const pushCode = grab("function analyzePushUp(");
  check("work: the made-up 0.65 m travel distance never returns",
    !/: 0\.65;/.test(pushCode) && !/totalWork \/ 1000 \/ Math\.max/.test(pushCode));
  check("work: no measurable descent means n/a, not joules off a guessed distance",
    /travelM = Number\.isFinite\(medDrop\)[^;]*null/.test(pushCode)
    && pushCode.includes('totalWork === null ? "n/a"'));
}
console.log(failed ? `\n${failed} push-up check(s) FAILED` : "\nall push-up checks passed");
process.exit(failed ? 1 : 0);
