/* Regression tests for the SESSION RECORD (v0.9.1 — workbook Task 6 + the verification
   plan): the rule-set stamp, provenance comparability, repeat-day repeatability, the
   CSV export, and the rule that an ungraded attempt is stored blank, never as a 0.

   Run:  node tests/record.test.mjs   (exits non-zero on any failure)

   Same honest bridge as the other suites: the shipped functions are lifted out of
   app.js by source text, so these tests exercise the real code, not a re-typed copy. */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, "..", "app.js"), "utf8");
const html = readFileSync(join(here, "..", "index.html"), "utf8");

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

const LINE = /^(?:const|let)\s+(APP_VERSION|RULES_VERSION|SESSIONS_KEY|PROV_LABEL|isBuildDiff)\b/;
const FNS = ["function provDiffs(a, b)", "function sessionDay(x)", "function deviceTag()",
             "function repeatability(sessions, mode, prov0, current)", "function sessionsCsv(sessions)"];

let fails = 0, ran = 0;
const check = (name, ok, extra = "") => {
  ran++;
  console.log(`${ok ? "PASS " : "FAIL "} ${name}${extra ? "  " + extra : ""}`);
  if (!ok) fails++;
};

/* Lift the shipped helpers, with navigator as an injectable parameter. */
const load = navigator => new Function("navigator", '"use strict";' + [
  ...src.split("\n").filter(l => LINE.test(l)),
  ...FNS.map(grab),
  "return { provDiffs, sessionDay, deviceTag, repeatability, sessionsCsv, PROV_LABEL, RULES_VERSION };"
].join("\n"))(navigator);
const M = load({ userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36" });
const { provDiffs, sessionDay, repeatability, sessionsCsv, PROV_LABEL, RULES_VERSION } = M;
const uaTag = s => load({ userAgent: s }).deviceTag();

/* A full 0.9.1 provenance stamp — the shape currentProv() returns. */
const PROV = { view: "side", viewDet: "side", variant: "auto", level: "recreational", sport: "general",
  heightCm: 170, bwLb: "132", fpsSrc: 30, fpsEff: 15, model: "pose_landmarker_full",
  rules: RULES_VERSION, device: "Chrome/Windows", app: "0.9.1 · 2026-12-03" };

const TODAY = Date.now();
const at = (day, hour = 10) => Date.parse(`${day}T${String(hour).padStart(2, "0")}:00:00`);
const ses = (score, over = {}) => ({
  id: at("2026-11-28"), date: "11/28/2026, 10:00:00 AM", mode: "Jump squat",
  score, why: score == null ? "the tracked feet never rose above the floor line at all" : null,
  file: "jump.mp4", reps: 1, subs: { "Height & flight": score, "Form": 80 },
  key: ["Jump height (scored): 18.1 in"], prov: { ...PROV }, ...over
});
const onDay = (day, score) => ses(score, { id: at(day) });
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const sd = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };

/* ---- 1 · the rule set is part of the ruler ---- */
check("the rule set has a version of its own, apart from the app build",
  /^rules-\d+\.\d+(\.\d+)?$/.test(RULES_VERSION) && src.includes("rules: RULES_VERSION, device: deviceTag()"));
/* provDiffs is always called (current, older) so it quotes "then → now", the order
   every diff in the app is displayed in. A reversed diff would read as a future setup. */
check("a scoring-rule change reads as a setup change, quoted then → now",
  new RegExp("^scoring rules: rules-0\\.8 → " + RULES_VERSION.replace(/\./g, "\\.") + "$")
    .test((provDiffs(PROV, { ...PROV, rules: "rules-0.8" })[0] || "")),
  provDiffs(PROV, { ...PROV, rules: "rules-0.8" })[0]);
check("the device shows up, so cross-browser runs stop comparing as equivalents",
  provDiffs(PROV, { ...PROV, device: "Safari/iOS" }).some(d => /^device & browser: /.test(d)));
check("a session saved before rules were stamped is UNKNOWN rules, not today's",
  provDiffs(PROV, { ...PROV, rules: undefined }).some(d => /^scoring rules: \? → rules-/.test(d)));
check("an identical setup produces no diffs at all", provDiffs({ ...PROV }, PROV).length === 0);
check("only app version is tolerated between builds — not view, not calibration, not frame rate",
  /\.filter\(d => !\/\^app version: \/\.test\(d\)\)\.length === 0\)\.slice\(-5\)/.test(src));

/* ---- 2 · device tag: coarse on purpose, but it must not be fooled ---- */
check("Chrome on Windows reads as Chrome/Windows",
  uaTag("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36") === "Chrome/Windows");
check("iPhone Safari is Safari/iOS even though its UA says Safari and Apple",
  uaTag("Mozilla/5.0 (iPhone; CPU iPhone OS 17_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Mobile/15E148 Safari/604.1") === "Safari/iOS");
check("Edge is not swallowed by the Chrome token inside its own UA",
  uaTag("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0") === "Edge/Windows");

/* ---- 3 · calendar days, not timestamps ---- */
check("two runs hours apart are the same day",
  sessionDay({ id: at("2026-12-01", 9) }) === sessionDay({ id: at("2026-12-01", 21) }));
check("either side of midnight are different days",
  sessionDay({ id: at("2026-12-01", 23) }) !== sessionDay({ id: at("2026-12-02", 0) }));

/* ---- 4 · repeatability is measured, and refuses to invent itself ---- */
const sameToday = ses(70, { id: TODAY - 3600e3 });
check("two scores on ONE day measure re-run noise, not repeat-day error",
  (() => { const r = repeatability([sameToday], "Jump squat", PROV, 76);
    return r.te === null && r.sdc95 === null && r.n === 2 && r.days === 1; })());
check("a different camera view is a different ruler, not a repeat",
  repeatability([onDay("2026-11-27", 70), onDay("2026-11-28", 76)], "Jump squat", { ...PROV, view: "front" }, 76).te === null);
check("another mode's sessions never leak into this mode's noise",
  repeatability([ses(70, { mode: "Squat", id: at("2026-11-27") }), ses(76, { mode: "Squat", id: at("2026-11-28") })], "Jump squat", PROV, 76).te === null);
check("an ungraded session adds no score to the statistic",
  (() => { const r = repeatability([onDay("2026-11-27", null), onDay("2026-11-28", null)], "Jump squat", PROV, 76);
    return r.te === null && r.n === 1; })());

const pooled = [onDay("2026-11-27", 70), onDay("2026-11-28", 76)];
const r3 = repeatability(pooled, "Jump squat", PROV, 76);
const expect = sd([70, 76, 76]);
check("cross-day scores pool into a typical error", Number.isFinite(r3.te) && r3.days === 3, JSON.stringify(r3));
check("typical error is the within-subject SD, checked by hand", Math.abs(r3.te - expect) < 1e-9, `${r3.te.toFixed(3)} vs ${expect.toFixed(3)}`);
check("smallest detectable change is 1.96·√2·TE", Math.abs(r3.sdc95 - 1.96 * Math.SQRT2 * r3.te) < 1e-9,
  `TE ${r3.te.toFixed(2)} → SDC ${r3.sdc95.toFixed(2)}`);
check("a new build or rule set still pools (comparability is a separate question)",
  (() => { const r = repeatability([{ ...pooled[0], prov: { ...PROV, app: "0.8.9 · 2026-12-02", rules: "rules-0.8" } }, pooled[1]], "Jump squat", PROV, 76);
    return Number.isFinite(r.te) && r.n === 3; })());
check("a tight repeatability lowers the threshold instead of hiding behind the default",
  (() => { const r = repeatability([onDay("2026-11-27", 74), onDay("2026-11-28", 76)], "Jump squat", PROV, 75);
    return r.te < 1.1 && 1.96 * Math.SQRT2 * r.te < 4; })());
check("the noise floor uses the measurement when there is one, the default when there is not",
  /const noise = rb\?\.sdc95 \? Math\.max\(2, Math\.round\(rb\.sdc95\)\) : 4;/.test(src)
  && /Math\.abs\(d\) < noise \? "info"/.test(src) && /Math\.abs\(diff\) >= noise/.test(src));
check("the app admits out loud when the threshold is its own assumption",
  /default assumption rather than your measurement/.test(src));

/* ---- 5 · the exportable record ---- */
const csv = sessionsCsv([ses(72), ses(null)]);
const rows = csv.replace(/^/, "").split("\r\n");
check("opens with a BOM so a spreadsheet reads the punctuation as UTF-8", csv.charCodeAt(0) === 0xFEFF);
check("four plain-language meta lines before the table", rows.length === 4 + 1 + 2, `rows=${rows.length}`);
check("the file names itself, its size and the rules that made the numbers",
  /"JumpLab session record - 2 sessions/.test(rows[0]) && rows[1].includes(RULES_VERSION)
  && rows[1].includes("nothing was uploaded"),
  `r0=[${rows[0].slice(0, 46)}] r1=[${rows[1].slice(0, 60)}]`);
check("a blank score is explained as not-a-zero inside the file", /blank score is not a zero/i.test(rows[2]));
check("header carries score, reason, and every provenance label",
  ["/score", "reason (blank score = analyzed, not graded)", "scoring rules", "device & browser",
   "pose model", "calibration height", "sampling fps"].every(h => rows[4].includes(h.replace(/^\//, '"'))), rows[4]);
check("sub-scores get their own columns", rows[4].includes('"sub-score: Height & flight"'));
check("a graded row keeps its number", rows[5].startsWith(`"11/28/2026, 10:00:00 AM","Jump squat","72",""`));
check("an ungraded row exports a BLANK score with its reason — never null, never 0",
  rows[6].startsWith(`"11/28/2026, 10:00:00 AM","Jump squat","","the tracked feet never rose above the floor line at all","jump.mp4"`));
check("quotes and commas in a file name survive as one cell",
  sessionsCsv([{ ...ses(80), file: 'the "good" clip, take 2', key: [] }]).includes(`"the ""good"" clip, take 2"`));
check("an empty or missing history produces a file instead of a crash",
  sessionsCsv([]).includes("0 sessions") && sessionsCsv(undefined).includes("0 sessions"));
check("the CSV button is wired and the label matches what it does",
  /\$\("csvHistBtn"\)\.onclick = \(\) => \{/.test(src) && /id="csvHistBtn"/.test(html)
  && /a\.download = "jumplab-sessions\.csv"/.test(src));

/* ---- 6 · the shipped code actually uses all of this ---- */
check("every attempt is saved, graded or not", /saveSession\(rep\);\s*\/\/ EVERY attempt is stored/.test(src));
check("a blank score and its reason are what get stored",
  /score: rep\.score \?\? null, why: rep\.score == null \? \(rep\.noGrade \|\|/.test(src));
check("the jump analyzer states in one place why it withheld the grade",
  /rep\.noGrade = heightTrusted \? null : whyNoFlight;/.test(src));
check("history renders a withheld row as “no grade”, never as “null”",
  (src.match(/\$\{x\.score \?\? "no grade"\}/g) || []).length >= 2);
check("nothing subtracts scores across a missing grade",
  /Number\.isFinite\(s\[0\]\.score\) && Number\.isFinite\(x\.score\) \? s\[0\]\.score - x\.score : null/.test(src));
check("run stability ignores ungraded rows when measuring re-run spread",
  /x\.file === videoName && Number\.isFinite\(x\.score\)/.test(src));
check("sessions that only differ by build/rule stamp are explained, not silently dropped",
  /area: "Baseline paused"/.test(src) && /count as unknown rules rather than today's/.test(src));
check("the rule stamp reaches the on-screen report, the PDF and the .txt alike",
  /rep\.metrics\.push\(\["Scoring rules", RULES_VERSION/.test(src) && /scoring rules \$\{RULES_VERSION\}/.test(src));
check("the footer version is generated from APP_VERSION and no stale v0.x label survives",
  /document\.querySelector\("footer \.build"\)[\s\S]{0,200}APP_VERSION\.split/.test(src) && !/build v0\.[0-8] /.test(html));
check("the index cache-busters match the version being shipped",
  (html.match(/\?v=(\d+\.\d+\.\d+)/g) || []).every(t => t === `?v=${src.match(/APP_VERSION = "(\d+\.\d+\.\d+)/)[1]}`));


/* ---- 7 · THE HEADLINE AN EXPORT LEADS WITH · the rep test's answer is a COUNT ----
   The screen says so in words; the export paths did not. A 14-rep test printed
   "Score: 14/100" in the .txt, the PDF stamped gradeFor(14) beside the number, and the
   burned-in clip card painted 14 red with the letter that count earns — an F on a
   conditioning test whose only question was how many she could finish. A withheld grade
   printed "null/100". Lifted by SLICE, not by grab(): the arrow's body is a conditional
   of templates with no braces for the brace counter to balance on. */
const headlineLine = new Function("gradeFor",
  src.slice(src.indexOf("const headlineLine = r =>"), src.indexOf("const gradeFor = score =>"))
  + "\nreturn headlineLine;")(score => "T — Test label");
const TESTREP = { mode: "Burpee test — max reps (60 s)", score: 14, noGrade: null,
  test: { capLabel: "60 s", dur: 60, count: 14, attempted: 17, pace: 14.0, shortBy: 0 } };
check("the rep test's .txt headline is a COUNT — never 14/100, never a letter",
  (() => { const l = headlineLine(TESTREP);
    return /14 completed reps in the 60 s window/.test(l)
      && !/\d+\/100/.test(l) && !/T — Test label/.test(l); })(),
  headlineLine(TESTREP));
check("a rep test the file cut short is reported as a FLOOR, in the export too",
  (() => { const l = headlineLine({ ...TESTREP, test: { ...TESTREP.test, shortBy: 4.2 } });
    return /ends 4\.2 s before the mark/.test(l) && /floor/.test(l); })(),
  headlineLine({ ...TESTREP, test: { ...TESTREP.test, shortBy: 4.2 } }));
check("a withheld grade says none — reason, never \"null/100\"",
  (() => { const l = headlineLine({ mode: "Squat — normal protocol", score: null, noGrade: "no complete rep found" });
    return !/null/.test(l) && /^Score: none — no complete rep found$/.test(l); })(),
  headlineLine({ mode: "Squat — normal protocol", score: null, noGrade: "no complete rep found" }));
check("a jump with no trustworthy height names ITS reason, not a generic one",
  /jump height unavailable/.test(headlineLine({ mode: "Jump — basketball focus", score: null, noGrade: "x" })),
  headlineLine({ mode: "Jump — basketball focus", score: null, noGrade: "x" }));
check("a graded quality report still prints score/100 with its letter",
  /^Score: 77\/100 · T — Test label$/.test(headlineLine({ mode: "Squat — normal protocol", score: 77 })),
  headlineLine({ mode: "Squat — normal protocol", score: 77 }));
check("the drawn surfaces branch on rep.test BEFORE anything calls gradeFor",
  /if \(r\.test\) \{[\s\S]{0,1200}rep test ·/.test(src) && /if \(lastReport\.test\) \{/.test(src),
  "a count is being painted through the grade machinery again");
check("the CSV's reps column keeps the COUNTED reps on a rep test",
  /reps: rep\.test \? rep\.test\.count : \(Array\.isArray\(rep\.reps\)/.test(src));

/* ---- v0.9.21: the trial export carries the raw quantities the study plan asks
   for, and the setup screen tells the truth about camera placement. ---- */
check("the trial export carries the jump numerics and the per-rep rows, not only printed strings",
  /numeric: lastReport\.numeric \?\? null/.test(src) && /reps: lastReport\.reps \?\? null/.test(src));
check("the jump analyzer really attaches the numeric block it advertises",
  /rep\.numeric = \{ flightDetectedSec/.test(src));
check("the filming note has a single home in the HTML and the JS rewrites it per tab",
  /id="filmHint"/.test(html) && /\$\("filmHint"\)\.innerHTML = activeTab/.test(src));
check("the push-up guidance says floor level, the squat note says views differ - Oliosi, not vibes",
  /on the floor, straight to the side/.test(src) && /affects squats and push-ups differently/.test(src));
console.log(fails ? `\n${fails}/${ran} FAILED` : `\n${ran}/${ran} record checks passed`);
process.exit(fails ? 1 : 0);
