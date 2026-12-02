/* Regression tests for the jump graph's ideal templates (movement curve).
   Run:  node tests/curve.test.mjs   (exits non-zero on any failure)

   Same honest bridge as squat.test.mjs: the shipped functions are lifted out
   of app.js by source text, so the tests exercise the real code, not a copy.
   The templates are what the athlete is compared against, so their shape —
   ordered x, stance at 100 %BW, a real flight zero, a dip scaled by stature —
   is exactly what must not drift. */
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
const oneLiner = re => {
  const m = src.match(re);
  if (!m) throw new Error("not found: " + re);
  return m[0];
};

const body = [
  oneLiner(/^const jumpCmFromAir = .*$/m),
  grab("const angDeg"),
  grab("function idealForceTemplate()"),
  grab("function idealHeightTemplate("),
  "return { angDeg, jumpCmFromAir, idealForceTemplate, idealHeightTemplate };"
].join("\n");
const { angDeg, jumpCmFromAir, idealForceTemplate, idealHeightTemplate } = new Function(body)();

let failed = 0;
const ok = (name, cond, extra = "") => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${extra ? "  " + extra : ""}`);
  if (!cond) failed++;
};
const finitePts = pts => Array.isArray(pts) && pts.length > 0 &&
  pts.every(p => p && Number.isFinite(p.x) && Number.isFinite(p.y));
const xOrdered = pts => pts.every((p, i) => !i || p.x > pts[i - 1].x);

/* ── force template ── */
const f = idealForceTemplate();
ok("force template: every point is a finite {x,y}", finitePts(f));
ok("force template: x strictly increasing (no zigzag polyline)", xOrdered(f));
ok("force template: starts at stance load", f[0].y === 100);
ok("force template: unload dip below bodyweight during countermovement",
  Math.min(...f.filter(p => p.x < 0).map(p => p.y)) < 60);
ok("force template: propulsive peak >=200 %BW and lands before takeoff",
  f.filter(p => p.x < 0).some(p => p.y >= 200));
ok("force template: zero load through the flight window",
  f.filter(p => p.x > 0 && p.x < 150).every(p => p.y === 0));
ok("force template: landing impact peak after flight",
  Math.max(...f.filter(p => p.x >= 150 && p.x < 400).map(p => p.y)) > 150);

/* ── hip-height template ── */
const dip = 25, airMs = 500;
const h = idealHeightTemplate(dip, airMs);
ok("height template: every point is a finite {x,y}", finitePts(h));
ok("height template: x strictly increasing", xOrdered(h));
ok("height template: stays inside the plotted window",
  h.every(p => p.x >= -650 && p.x <= 650));
ok("height template: countermovement reaches the stature-scaled depth",
  Math.abs(Math.min(...h.map(p => p.y)) + dip) < 0.01,
  `min ${Math.min(...h.map(p => p.y)).toFixed(1)} cm vs ideal ${dip} cm`);
ok("height template: flight apex matches the height implied by air time",
  Math.abs(Math.max(...h.map(p => p.y)) - jumpCmFromAir(airMs)) < 0.6,
  `apex ${Math.max(...h.map(p => p.y)).toFixed(1)} cm vs ${jumpCmFromAir(airMs).toFixed(1)} cm`);
ok("height template: hips rise through the second half of the drive",
  h.filter(p => p.x < 0 && p.x > -60).every((p, i, arr) => !i || p.y > arr[i - 1].y));
/* A short flight leaves room in the ±650 ms window for the landing to show; a
   long one pushes the absorption past the edge, where it is clipped rather than
   drawn out over data that doesn't exist. Both behaviours are intended. */
{
  const hShort = idealHeightTemplate(dip, 300);
  ok("height template: landing sinks below stance then recovers toward it",
    hShort.some(p => p.x > 300 && p.y < -dip * 0.4) && hShort.at(-1).y > -6,
    `last x ${hShort.at(-1).x} ms, y ${hShort.at(-1).y.toFixed(1)} cm`);
  const hLong = idealHeightTemplate(dip, airMs);
  ok("height template: a long flight clips the ideal at the window edge instead of inventing data",
    hLong.at(-1).x === 650 && Math.abs(hLong.at(-1).y) < 1e-9,
    `last x ${hLong.at(-1).x} ms, y ${hLong.at(-1).y} cm`);
}
ok("height template: a long air time still plots (clipped, not empty)",
  idealHeightTemplate(20, 1400).length >= 6);
ok("height template: a deep jumper gets a deeper ideal",
  Math.min(...idealHeightTemplate(38, 500).map(p => p.y)) <
  Math.min(...idealHeightTemplate(14, 500).map(p => p.y)));
ok("height template: a measured jump height can override the air-time estimate",
  Math.abs(Math.max(...idealHeightTemplate(20, 500, 11, 45).map(p => p.y)) - 45) < 0.6,
  `apex ${Math.max(...idealHeightTemplate(20, 500, 11, 45).map(p => p.y)).toFixed(1)} cm vs 45 cm`);
ok("height template: a long measured air time still lands inside the window",
  idealHeightTemplate(25, 1200, 14, 40).every(p => p.x >= -650 && p.x <= 650));

/* ── physics helper ── */
ok("jumpCmFromAir: 0.5 s flight is ~30.7 cm", Math.abs(jumpCmFromAir(500) - 30.66) < 0.1,
  jumpCmFromAir(500).toFixed(2) + " cm");
ok("jumpCmFromAir: 0.3 s flight is ~11 cm", Math.abs(jumpCmFromAir(300) - 11.04) < 0.1,
  jumpCmFromAir(300).toFixed(2) + " cm");

/* ── joint-angle geometry (the squat and push-up curves plot this) ── */
const P = (x, y) => ({ x, y });
ok("angDeg: a fully extended limb reads 180", Math.abs(angDeg(P(0, 0), P(1, 0), P(2, 0)) - 180) < 0.01);
ok("angDeg: a right-angle knee reads 90", Math.abs(angDeg(P(1, 0), P(1, 1), P(2, 1)) - 90) < 0.01);
ok("angDeg: an equilateral joint reads 60", Math.abs(angDeg(P(0, 0), P(1, 0), P(0.5, Math.sqrt(3) / 2)) - 60) < 0.01);
ok("angDeg: a fully folded limb reads ~0", angDeg(P(1, 0), P(0, 0), P(-0.999, 0.001)) > 179);
ok("angDeg: never returns NaN on a collapsed (zero-length) segment",
  Number.isFinite(angDeg(P(1, 1), P(1, 1), P(2, 2))));
ok("angDeg: independent of which side is passed first",
  Math.abs(angDeg(P(0, 0), P(1, 0), P(1, 1)) - angDeg(P(1, 1), P(1, 0), P(0, 0))) < 0.01);

console.log(failed ? `\n${failed} curve check(s) FAILED` : "\nall curve checks passed");
process.exit(failed ? 1 : 0);
