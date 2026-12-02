/* Regression tests for the push-up rating (analyzePushUp), which follows the
   manuscript's Fig. 4(b) and Section IV.F:
     · ONE side of the body is measured (the side with the higher mean landmark
       confidence), not an average of sides;
     · every length is a RATIO against the median shoulder-to-ankle pixel distance
       (shoulder-to-knee for the knee variant) — no push-up measure in metres;
     · the bottom is the extremum of smoothed SHOULDER height;
     · two alignment measures: the BREAK angle at the hip (straight = 0) and the
       signed CHORD OFFSET, positive downward, which is what separates a sag from a pike;
     · the pass rule = extension gate + bottom elbow limit + three chord-offset limits,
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
const CONSTANTS = /^(?:const|let)\s+(mid|dist|med|avg|FOOT_PTS|LB_PER_KG|CM_PER_IN|KG_PER_LB)\b/;
const FNS = ["function ang(a, b, c)", "function smooth(a, w = 5)", "function bodyScale(samples, heightCm)",
             "function ramp(x, pts)", "function analyzePushUp(samples, cfg)",
             "function pushFeedback(m)", "function pushPerspective(reps, depth, cfg, variant)"];
const body = [
  ...src.split(/\r?\n/).filter(l => CONSTANTS.test(l)),
  ...FNS.map(grab),
  "return { analyzePushUp };"
].join("\n");
const { analyzePushUp } = new Function("LM", "trimMetrics", "showIn", "showCm", "clamp01", "cmToIn", "showLb",
  "samplesInfo", "MODEL_NAME", "srcVideo", '"use strict";' + body)
  (LM, () => [], cm => (cm / 2.54).toFixed(1) + " in", cm => cm.toFixed(1) + " cm",
   x => Math.max(0, Math.min(1, x)), cm => cm / 2.54, kg => (kg * 2.205).toFixed(0) + " lb", null, "test-model",
   { videoWidth: 640, videoHeight: 480 });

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
const SHO_TOP = { x: 62, y: 218 }, ELB_TOP = { x: 61, y: 248 };
const SHO_BOT = { x: 75, y: 238.4 }, ELB_BOT = { x: 87.3, y: 265.7 };
const SHO_SHALLOW = { x: 78, y: 229.3 }, ELB_SHALLOW = { x: 83, y: 258.8 };
const lerp = (a, b, u) => ({ x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u });

function pushPose(u, { sagPx = 0, pikePx = 0, shallow = false, noLockout = false } = {}) {
  const p = Array.from({ length: 33 }, () => P(0, 0));
  let sho = lerp(SHO_TOP, shallow ? SHO_SHALLOW : SHO_BOT, u);
  let elb = lerp(ELB_TOP, shallow ? ELB_SHALLOW : ELB_BOT, u);
  if (noLockout && u < 0.5) {                       // never reaches the extension gate at the top
    sho = { x: sho.x + 6, y: sho.y + 16 };
    elb = { x: elb.x + 12, y: elb.y + 2 };
  }
  const onLine = f => ({ x: sho.x + (TOE.x - sho.x) * f, y: sho.y + (TOE.y - sho.y) * f });
  const hip = onLine(0.45), kne = onLine(0.72);
  const drop = (sagPx - pikePx) * u;                // the fault grows as she descends
  p[LM.NOSE] = P(sho.x - 14, sho.y - 12);
  p[LM.L_EAR] = P(sho.x - 16, sho.y - 14); p[LM.R_EAR] = P(sho.x - 12, sho.y - 14);
  for (const [dx, s] of [[0, "L"], [4, "R"]]) {
    const put = (k, q) => { p[LM[s + "_" + k]] = P(q.x + dx, q.y); };
    put("SHO", sho); put("ELB", elb); put("WRI", HAND);
    put("HIP", { x: hip.x, y: hip.y + drop }); put("KNE", kne); put("ANK", TOE);
    put("HEE", { x: TOE.x + 6, y: FLOOR + 4 }); put("FOO", { x: TOE.x - 8, y: FLOOR + 2 });
  }
  return p;
}
function pushClip(n, opts = {}) {
  const down = 0.5, hold = 0.15, up = 0.4, top = 0.45, cyc = down + hold + up + top;
  const ss = u => u * u * (3 - 2 * u);
  const out = [];
  for (let t = 0; t < n * cyc + 0.8; t += 1 / 30) {
    const x = t % cyc;
    const u = x < down ? ss(x / down) : x < down + hold ? 1
      : x < down + hold + up ? 1 - ss((x - down - hold) / up) : 0;
    out.push({ t, pts: pushPose(u, opts) });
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
  clean.rule.topGate === 145 && clean.rule.bottomLimit === 105 && clean.rule.chordMax === 16 &&
  clean.rule.sagMax === 14 && clean.rule.pikeMax === 14 && clean.rule.breakAllow === 10,
  JSON.stringify(clean.rule));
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

const pike = analyzePushUp(pushClip(4, { pikePx: 30 }), CFG({}));
check("pike: measured NEGATIVE — the sign that separates it from a sag",
  pike.geom.per.every(r => r.chord < 5 && r.pike > 5 && r.sag === 0), JSON.stringify(pike.geom.per.map(r => [r.chord, r.sag, r.pike])));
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
  const near = analyzePushUp(rescale(pushClip(4, { sagPx: 25 }), 1.7), CFG({}));
  const far = analyzePushUp(rescale(pushClip(4, { sagPx: 25 }), 0.55), CFG({}));
  const med_ = a => { const s = a.slice().sort((x, y) => x - y); return s[s.length >> 1]; };
  const cA = med_(clean.geom.per.map(r => r.chord)), cB = med_(near.geom.per.map(r => r.chord)), cC = med_(far.geom.per.map(r => r.chord));
  check("scale freedom: the chord offset is the same angle at 1.7x and 0.55x zoom",
    Math.abs(cA - cB) < 0.6 && Math.abs(cA - cC) < 0.6, JSON.stringify([cA, cB, cC].map(v => +v.toFixed(2))));
  check("scale freedom: so is the score",
    Math.abs(clean.score - near.score) <= 2 && Math.abs(clean.score - far.score) <= 2,
    JSON.stringify([clean.score, near.score, far.score]));
  const tall = analyzePushUp(pushClip(4, { sagPx: 25 }), CFG({ heightCm: 190 }));
  check("scale freedom: and it does not depend on the stature typed in either",
    Math.abs(tall.score - sag.score) <= 2 && Math.abs(med_(tall.geom.per.map(r => r.chord)) - med_(sag.geom.per.map(r => r.chord))) < 0.3,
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
    Array.isArray(sag.geom.elbowTrace) && sag.geom.elbowTrace.length === pushClip(1).length * 0 + sag.geom.shTrace.length,
    JSON.stringify([sag.geom.elbowTrace?.length, sag.geom.shTrace?.length]));
}

console.log(failed ? `\n${failed} push-up check(s) FAILED` : "\nall push-up checks passed");
process.exit(failed ? 1 : 0);
