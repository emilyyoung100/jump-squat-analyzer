/* Regression tests for the rep-window finder.
   Run:  node tests/findwindow.test.mjs   (exits non-zero on any failure)

   The functions under test are lifted straight out of app.js so the tests exercise
   the shipped code, not a copy. app.js is an ES module written for a browser, so it
   cannot be imported here; extracting the helper block is the smallest honest bridge. */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, "..", "app.js"), "utf8");

/* pull real function source text out of app.js */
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
  NOSE: 0, L_SHO: 11, R_SHO: 12, L_ELB: 13, R_ELB: 14, L_WRI: 15, R_WRI: 16,
  L_HIP: 23, R_HIP: 24, L_KNE: 25, R_KNE: 26, L_ANK: 27, R_ANK: 28,
  L_HEE: 29, R_HEE: 30, L_FOO: 31, R_FOO: 32
};
const CONSTANTS = /^(?:const|let)\s+(mid|dist|med|avg|FOOT_PTS|PUSHUP_BOTTOM_DEG|MAX_SAMPLES|MAX_CLIP)\b/;
const FNS = ["function ang(a, b, c)", "function smooth(a, w = 5)", "function footLowY(pts)",
             "function shoulderDips(shY, dt)", "function findWindow(sims, mode, dur)"];
const body = [
  ...src.split("\n").filter(l => CONSTANTS.test(l)),
  ...FNS.map(grab),
  "return findWindow;"
].join("\n");
const findWindow = new Function("LM", '"use strict";' + body)(LM);

/* ---- synthetic skeleton, realistic proportions ----
   shoulder y = hipY-120, ankle y = hipY+80  ->  ankle->shoulder proxy = 200 px ≈ 0.8·height */
const P = (x, y) => ({ x, y, v: 1 });
function pose({ hipY, ankleY, elbow = 178, drift = 0, ankleLift = 0 }) {
  const p = Array.from({ length: 33 }, () => P(0, 0));
  const shoY = hipY - 120;
  p[LM.NOSE] = P(100 + drift, shoY - 30);
  p[LM.L_SHO] = P(98 + drift, shoY); p[LM.R_SHO] = P(102 + drift, shoY);
  for (const [S, E, W, x] of [[LM.L_SHO, LM.L_ELB, LM.L_WRI, 98], [LM.R_SHO, LM.R_ELB, LM.R_WRI, 102]]) {
    p[E] = P(x + drift, shoY + 40);                                   // elbow under the shoulder
    const A = elbow * Math.PI / 180;                                  // angle at the elbow
    p[W] = P(p[E].x + Math.sin(A) * 40, p[E].y - Math.cos(A) * 40);   // 180° = straight arm
  }
  p[LM.L_HIP] = P(98 + drift, hipY); p[LM.R_HIP] = P(102 + drift, hipY);
  p[LM.L_KNE] = P(98 + drift, (hipY + ankleY) / 2); p[LM.R_KNE] = P(102 + drift, (hipY + ankleY) / 2);
  // the ankle can rise off the floor (rearing onto the toes) while heel and toe stay down
  const aY = ankleY - ankleLift;
  p[LM.L_ANK] = P(98 + drift, aY); p[LM.R_ANK] = P(102 + drift, aY);
  p[LM.L_HEE] = P(94 + drift, ankleY + 6); p[LM.R_HEE] = P(106 + drift, ankleY + 6);
  p[LM.L_FOO] = P(112 + drift, ankleY + 4); p[LM.R_FOO] = P(118 + drift, ankleY + 4);
  return p;
}
const HIP = 300, ANK = 380, BODY = 200;          // px
const S = (t, o) => ({ t: +t.toFixed(4), pts: pose(o) });
const span = a => `${a.from.toFixed(2)}–${a.to.toFixed(2)} s (${a.how})`;
const win = (arr, mode, dur) => { const w = findWindow(arr, mode, dur); return w ? span(w) : "null"; };

/* 1 — 10 s clip: walks in for 1.5 s, stands, one jump with feet airborne 4.0–4.6 s */
const jump = [];
for (let t = 0; t <= 10; t += 1 / 12) {
  const air = t >= 4.05 && t <= 4.55 ? Math.sin((t - 4.05) / 0.5 * Math.PI) * 0.30 * BODY : 0;
  jump.push(S(t, { hipY: HIP + (t > 3.6 && t < 4.05 ? 18 : 0) - air * 0.8, ankleY: ANK - air, drift: t < 1.5 ? t * 30 : 0 }));
}
console.log("1 jump clip       ->", win(jump, "jump", 10), "| airborne 4.05–4.55, walk-in 0–1.5 s");

/* 2 — 12 s clip: stands 0–4.5 s, three push-ups at 5.0 / 6.2 / 7.4, then rests */
const push = [];
for (let t = 0; t <= 12; t += 1 / 12) {
  let el = 178;
  for (const c of [5.0, 6.2, 7.4]) if (Math.abs(t - c) < 0.35) el = 178 - 78 * Math.cos((t - c) / 0.7 * Math.PI / 2) ** 2;
  push.push(S(t, { hipY: HIP, ankleY: ANK, elbow: el }));
}
console.log("2 push-up clip    ->", win(push, "pushup", 12), "| reps at 5.0/6.2/7.4");

/* 3 — no motion: must refuse to trim */
const still = [];
for (let t = 0; t <= 8; t += 1 / 12) still.push(S(t, { hipY: HIP, ankleY: ANK }));
console.log("3 static clip     ->", win(still, "jump", 8), "(want null)");

/* 4 — rep already fills the clip: nothing worth trimming */
const full = jump.filter(s => s.t >= 3.0 && s.t <= 5.2).map(s => ({ ...s, t: +(s.t - 3).toFixed(4) }));
console.log("4 rep fills clip  ->", win(full, "jump", 2.2), "(want null)");

/* 5 — game footage: player sprints across frame, no clean flight read */
const game = [];
for (let t = 0; t <= 12; t += 1 / 12) {
  const on = t >= 3 && t <= 8, ph = (t - 3) * 7;
  game.push(S(t, {
    hipY: HIP + (on ? Math.sin(ph) * 10 : 0), ankleY: ANK + (on ? Math.sin(ph * 2) * 5 : 0),
    drift: on ? (t - 3) * 90 : 0
  }));
}
console.log("5 game footage    ->", win(game, "jump", 12), "| active 3–8 s");

/* 6 — small hop (12 cm ankle rise) should NOT count as a jump window trigger */
const hop = [];
for (let t = 0; t <= 8; t += 1 / 12) {
  const air = t >= 3.2 && t <= 3.5 ? Math.sin((t - 3.2) / 0.3 * Math.PI) * 0.06 * BODY : 0;
  hop.push(S(t, { hipY: HIP - air * 0.8, ankleY: ANK - air }));
}
console.log("6 tiny hop        ->", win(hop, "jump", 8), "| 12 cm rise, no real flight");

/* 7 — landmark jitter while standing (±3 cm) must not fake a jump */
const jitter = [];
let seed = 7;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5);
for (let t = 0; t <= 8; t += 1 / 12) jitter.push(S(t, { hipY: HIP + rnd() * 8, ankleY: ANK + rnd() * 8 }));
console.log("7 standing jitter ->", win(jitter, "jump", 8), "(want null)");

/* 8 — rears up onto the toes for a second (ankle climbs ~20 cm, feet stay planted).
   This is what made a real clip report a 1611 ms flight: the ankle is not the floor. */
const toes = [];
for (let t = 0; t <= 8; t += 1 / 12) {
  const up = t >= 3.5 && t <= 4.5 ? Math.sin((t - 3.5) / 1.0 * Math.PI) * 0.10 * BODY : 0;
  toes.push(S(t, { hipY: HIP - up * 0.4, ankleY: ANK, ankleLift: up }));
}
console.log("8 up on the toes  ->", win(toes, "jump", 8), "(want null — feet never left the floor)");

/* 9 — the same push-up set with the arms unreadable (wrist/elbow visibility zero, which is
       what floor work does to a hand landmark): no arm fold exists, so the window has to
       come from the shoulder's own travel — the signal the rating itself places reps on. */
const pushBlind = [];
for (let t = 0; t <= 12; t += 1 / 12) {
  let dip = 0;
  for (const c of [5.0, 6.2, 7.4]) if (Math.abs(t - c) < 0.35) dip = 22 * Math.cos((t - c) / 0.7 * Math.PI / 2) ** 2;
  const f = S(t, { hipY: HIP + dip, ankleY: ANK + dip, elbow: 178 });
  for (const k of [LM.L_ELB, LM.R_ELB, LM.L_WRI, LM.R_WRI]) f.pts[k] = { ...f.pts[k], v: 0 };
  pushBlind.push(f);
}
console.log("9 blind wrists    ->", win(pushBlind, "pushup", 12), "| no arm fold readable at all");

/* 10 — ONE slow-tempo rep on a 10 s clip: the arm starts folding at 1.5 s, is at the bottom
        at 4.0 s and is straight again at 6.5 s, which is a coached tempo (down 2.5 s, up
        2.5 s). Marking the window by the low frames alone trimmed this to 3.4–4.6 s: inside
        that fragment the arm never looks like it folded, and a real clip was reported as an
        unreadable recording. The window is the rep, so it has to reach both tops. */
const slowRep = [];
for (let t = 0; t <= 10; t += 1 / 13) {
  let el = 178;
  if (t > 1.5 && t < 6.5) el = 178 - 118 * Math.sin((t - 1.5) / 5 * Math.PI) ** 2;
  slowRep.push(S(t, { hipY: HIP, ankleY: ANK, elbow: el }));
}
console.log("10 one slow rep   ->", win(slowRep, "pushup", 10), "| folds 1.5–6.5 s, bottom at 4.0 s");

/* 11 — the same slow set with unreadable hands (case 9's weakness at a slow tempo): the
        window has to come from the shoulder's travel AND reach the tops of each dip. */
const slowBlind = [];
for (let t = 0; t <= 16; t += 1 / 13) {
  let dip = 0;
  for (const c of [6.0, 11.0]) if (Math.abs(t - c) < 2.6) dip = 22 * Math.cos((t - c) / 2.6 * Math.PI / 2) ** 2;
  const f = S(t, { hipY: HIP + dip, ankleY: ANK + dip, elbow: 178 });
  for (const k of [LM.L_ELB, LM.R_ELB, LM.L_WRI, LM.R_WRI]) f.pts[k] = { ...f.pts[k], v: 0 };
  slowBlind.push(f);
}
console.log("11 slow, blind    ->", win(slowBlind, "pushup", 16), "| shoulder dips centred 6.0 / 11.0 s");

/* 12 — the same single slow rep, but landmark jitter wobbling the elbow across the 110° line
        while it is down there. The raw low-frame count called that "3 arm-folds found" on a
        clip with one rep in it, which is a number the user cannot check against the video. */
const wobFold = [];
for (let t = 0; t <= 10; t += 1 / 13) {
  let el = 178;
  if (t > 1.5 && t < 6.5) el = 178 - 118 * Math.sin((t - 1.5) / 5 * Math.PI) ** 2 + Math.sin(t * 47) * 9;
  wobFold.push(S(t, { hipY: HIP, ankleY: ANK, elbow: Math.min(178, el) }));
}
console.log("12 wobbly fold    ->", win(wobFold, "pushup", 10), "| ONE slow rep, elbow jittered");

/* ---- assertions: exit non-zero if any case regresses ---- */
const res = {
  jump: findWindow(jump, "jump", 10),
  push: findWindow(push, "pushup", 12),
  blind: findWindow(pushBlind, "pushup", 12),
  slow: findWindow(slowRep, "pushup", 10),
  slowBlind: findWindow(slowBlind, "pushup", 16),
  wobble: findWindow(wobFold, "pushup", 10),
  still: findWindow(still, "jump", 8),
  full: findWindow(full, "jump", 2.2),
  hop: findWindow(hop, "jump", 8),
  jitter: findWindow(jitter, "jump", 8),
  toes: findWindow(toes, "jump", 8)
};
const checks = [
  ["jump window covers the airborne phase", !!res.jump && res.jump.from <= 4.0 && res.jump.to >= 4.6],
  ["jump window cuts the walk-in",          !!res.jump && res.jump.from > 1.5],
  ["push-up window covers all three reps",  !!res.push && res.push.from <= 5.0 && res.push.to >= 7.4],
  ["push-up window survives unreadable hands", !!res.blind && res.blind.from <= 5.0 && res.blind.to >= 7.4],
  ["slow rep: the window starts at the top the arm folded FROM", !!res.slow && res.slow.from <= 2.4],
  ["slow rep: and ends at the top it returned to", !!res.slow && res.slow.to >= 6.0],
  ["slow rep: it is the rep's length, not the 1.5 s the bottom alone needed",
   !!res.slow && res.slow.to - res.slow.from >= 4],
  ["slow rep, blind hands: the shoulder's own travel reaches both tops",
   !!res.slowBlind && res.slowBlind.from <= 4.5 && res.slowBlind.to >= 12.5],
  /* Reaching the top is one thing; dragging the whole standing lead-in along with it is
     another. The reps here fold 4.65–7.75 s, so the window may keep a second either side of
     that and no more. */
  ["blind set: it stops at the top instead of walking off through the standing frames",
   !!res.blind && res.blind.from >= 3.0 && res.blind.to <= 9.6],
  /* The count in the status line ("Cut 1.5 s of dead time (N arm-folds found)") has to be a
     number the viewer can check against the video: one long wobbly fold is one fold. */
  ["wobbling inside one fold is not reported as three folds",
   !!res.wobble && /^1 arm-fold/.test(res.wobble.how) && res.wobble.from <= 2.4 && res.wobble.to >= 6.0],
  ["a static clip is never trimmed",        res.still === null],
  ["a clip that is all rep is not trimmed", res.full === null],
  ["a 12 cm hop does not count as flight",  res.hop === null],
  ["standing landmark jitter is not a jump", res.jitter === null],
  ["rising onto the toes is not a flight",  res.toes === null]
];
let bad = 0;
console.log("");
for (const [name, ok] of checks) { console.log((ok ? "PASS  " : "FAIL  ") + name); if (!ok) bad++; }
console.log(bad ? `${bad} of ${checks.length} checks FAILED` : `all ${checks.length} checks passed`);
if (bad) process.exit(1);
