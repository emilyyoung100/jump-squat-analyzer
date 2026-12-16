# JumpLab — Single-Camera Jump Squat, Squat, Push-Up, Burpee & Game Footage Analyzer

Analyze **jump squats**, **squats**, **push-up form**, **burpee chains** and **game footage**
(basketball, volleyball, soccer) from one ordinary video — entirely in your browser. AI pose
estimation (MediaPipe Pose Landmarker) runs locally; no video is uploaded to any server. Six
tabs: the four movements above, game footage, and a Technique Guide that states how every number
is measured and what it may not be used for.

## What it measures

Units in the UI are US customary (lb, ft/in, inches); all physics is computed in SI and converted for display.

### Jump squat / game footage mode
| Metric | How |
|---|---|
| Vertical jump height (cm) | flight-time method (`h = g·t²/8`) — timing, not pixels. Your entered height sets only the foot-clearance line that starts and stops the clock: 4.5% of stature, never below 5 cm. The clock starts when the feet cross that line, not at floor contact, so the graded Jump height adds the closed-form ends back — `T = √(t² + 8c/g)`, which under the model costs exactly the clearance, whatever the jump size or frame rate. The uncorrected figure is printed beside it, athlete-confirmed timings are never corrected, and the Burpee tab deliberately still reports the figure without applying it (see its clearance row) |
| Takeoff velocity, mean power (W, W/kg) | from flight time + your bodyweight **and external load** |
| Countermovement depth & squat angle | knee/hip angle at the bottom of the dip |
| Foot position | stance width vs shoulder width (toe-out noted as camera-limited) |
| Arm distribution | L vs R arm-swing travel, overhead follow-through, symmetry |
| Head angle & trunk lean | shoulder-hip line off vertical; ear-shoulder alignment at apex |
| Triple extension | hip & knee extension at takeoff |
| Leg symmetry | L vs R ankle rise through the jump |

### Push-up mode
Rep count, elbow depth at the bottom, lockout at the top, hip sag/pike (plank rigidity),
left/right arm symmetry, tempo — plus a full corrective checklist. A repetition must close the
elbow to **105° or less** and return to **145° or more**; depth is then scored on a ramp
(100 at 80°, 88 at 105°, 62 at 115°), and when the arm cannot be read, depth falls
back to the body's descent measured in body lengths, labelled as the fallback it is. Plank rigidity
is a signed angle: the hip may not fall more than 14° below the shoulder-to-foot line or rise
more than 14° above it. Support position is Auto-detect / Standard (toes) / Knee variation, and
the position used is recorded with the result.

### Squat mode
A rep is found at the **bottom** of a hip dip: the standing baseline is the 85th percentile of hip
height among the grounded frames (every frame is grounded in a squat, so a median would call the bottom
of the set "standing"), and a rep is a minimum at least 15 cm below it — 12 cm on the single-leg
protocol — with the frames of a held pause merged into one rep rather than counted as several. Frames
where the feet leave the floor are excluded, and a clip containing a flight is refused with that reason:
a jump is not a squat rep. **Depth at bottom** is then scored on the knee
angle at the deepest frame, and the scale is a *plateau*: 72°–100° all score full marks,
so a rep just below parallel and a rep at 100° are graded alike, and only below 72° does
depth start to cost points. The other sub-scores are **Bottom control** (a motionless hold under
the paused protocol, descent tempo otherwise), **Trunk position** from the side or **Trunk control
(lateral)** from the front, plus **Knee tracking** and **Pelvic level** whenever the camera allows
them to be measured. Hip depth is drawn against a per-athlete target of 15% of entered stature. The
protocol filter — normal continuous reps, paused with a 1–2 s motionless hold, or single-leg —
decides what counts as a repetition, and it travels into the session record.

### Burpee mode — form grading, and the timed rep test
Form mode grades the chain as a chain, weighted by what a coach watches: **Push-up depth .20,
Jump (flight) .20, Get-up .15, Plank line .10, Chain completion .35**. Completion carries the most
weight on purpose, so a chain that never happens grades low with the missing link named on every
row rather than being withheld. **Get-up** is timed from the bottom of the push-up to the instant
the feet leave the floor (0.5 s scores 100, 1.3 s scores 74).

The **timed rep test** — 60 s, 90 s, 2 minutes, or all-out across the whole clip — answers a
different question and prints a different kind of number: a **count** of complete chains. A rep needs
both links (a floor phase AND a feet-off-floor jump) and must start inside the window, which opens at
the first burpee rather than at video start. That count stays a count in every surface — screen,
`.txt`, PDF, burned-in clip card, CSV — and never a score out of 100; a rep missing a link does not
count and its row names the link; and if the recording stops before the buzzer, the count is labelled
a **floor**, measured against the last frame the pose pass actually reached. The optional **declared
rep count** scopes every median to the reps you say you did — extra detections stay listed as
evidence with their seek buttons and set none of the numbers — and it is athlete-asserted scope,
the one input the app cannot check.

### Every output is put in perspective
* Tier verdict vs **sedentary adult → recreational → competitive → elite** benchmarks,
  tuned to your selected **athletic level, load, and sport** (NBA/pro volleyball ~80–90 cm,
  competitive ~60–70, gym-goer ~40–50, general population ~25–35).
* Loaded jumps are scored on **W/kg power**, not raw height.
* Feedback written for **average runners, weightlifters and gym-goers** too — including
  carryover notes (clean/snatch second pull, running stiffness/economy, cardiac-risk
  context for push-up capacity).

## Frame rate — what "120 fps" really means here

The Sample rate selector goes up to 240 fps, but a video file only contains the frames
the camera recorded. The app reads your file's real frame rate (from the decoder's
presentation timestamps via `requestVideoFrameCallback`) and shows it next to the
selector; sampling then stops at that ceiling and duplicate frames are discarded, so
120 fps on a 30 fps clip costs time but adds no information. To get genuinely higher
temporal detail, record in your phone's **slow-motion (120 or 240 fps)** mode and upload
that file — the app will report `source: 120 fps` and analyze every frame.

Webcam capture asks for `frameRate: { ideal: 120, max: 240 }`, records at whatever the
camera actually delivers, and tells you that number. Most webcams cap at 30 fps.

**How sampling actually works (and why it used to hang):** the app steps through the
clip **one presented frame at a time** — play, wait for the next frame the decoder
delivers, pause, run the pose model, repeat. It does *not* teleport the playhead with
`currentTime` seeks: on real footage a paused seek completes its `seeked` event in a
few milliseconds but then never delivers a frame, and the old loop waited on it forever
(13-second clip, 30 minutes, no result). Frame stepping also decouples accuracy from
speed — a slow machine takes longer instead of silently dropping frames. On this
machine's GPU that costs 24–55 ms per frame, so a 13 s 30 fps clip analyzes in about
30 s. If a pass can't finish, it stops early and says how many frames it got rather
than appearing frozen; lower the sample rate to cover a longer clip in one pass.

**Auto-trim (✂, on by default):** the app plays the file once, tracking every frame,
and then *scores* only the window where the rep actually is — feet-off-floor runs for
jumps, elbow minima for push-ups, joint motion energy as a fallback — keeping 1.2 s of
standing before the rep and 0.6 s after. Those kept frames are not dead time: the floor
line, the standing baseline hip height and the start of the countermovement are all
calibrated from them, so trimming to the exact takeoff frame would break the
measurement. On the 12.85 s test clip it cuts 9.1 s of standing and walking. The window
used is reported in the results and the export, and playback loops just that window.
Untick the box to score the whole file.

Known limits of the trimmer: with several jump attempts in one clip it keeps the
**highest** flight only; if the rep starts within ~1 s of the first frame the pre-roll is
clipped and the baseline comes from fewer frames; a clip with no clear live/dead contrast
(walking around the whole time) is left untrimmed rather than guessed at.

**When the app refuses to believe its own numbers:** flight time drives jump height,
takeoff velocity, power and the explosiveness score, so a bad flight window silently
poisons everything downstream. Two cross-checks have to pass before flight time is
used at all. First, the feet are tracked as the **lowest visible point of the whole
foot** (heel and toe included) — timing flight from the ankle alone counts the ~10 cm
the ankle climbs when an athlete rises onto their toes while still planted. Second, the
flight time has to *imply* the height the hips actually reached: the two estimates must land
within a factor of 0.45 to 2.2 of each other, and the hips must have risen more than 2 cm, so a still
camera cannot "agree" with a noise-level rise. The band a result was judged against is exported with
it. Walking trips the first test and looks like continuous flight — a real clip read 7.8 s of
"airborne" for a body that rose half a metre — so it is rejected rather than reported. When height cannot be verified the app says so in red, explains
the specific reason (too few frames, feet never left the floor, walking, or a
time-stretched slow-motion file), stops quoting benchmark comparisons built on it, and
WITHHOLDS the grade: Explosiveness goes n/a (its weight folds into what the clip did
measure) and the composite is not printed at all. A capped number still reads as a
verdict, and "62/C" was once handed out on a clip where zero flights passed validation.
The angle and symmetry scores stay, because those still measure fine — and marking the
takeoff and landing frames by hand in the Review panel recovers the whole grade from the
same pose data, in seconds.

**An unfinished chain is a result, not a missing measurement:** the same
no-misleading-number rule governs the Burpee tab, and since rules-0.9.3 it points the
other way from the jump tab. A clip with **zero complete chains** (every attempt skipped
or broke a link of floor → push-up → feet recovered → jump) is graded on what it did
measure — usually a low score, with Chain Completion naming the missing link on every
row — because "you completed none of five" is a measurement. Before v0.9.3 a good
push-up half could carry an unfinished chain to a B; the fix was to make completion 35%
of the composite, not to hide the grade. In the timed rep test the headline IS a count of
completed reps, printed as a count (a zero there is a zero, and the exports never say
"14/100" for 14 burpees); if the recording stops before the clock does, the count is
labeled a floor rather than a result. The athlete rep counter grades the reps it was
told to: declare 3 and the 4th detection stays listed as evidence but stops moving the
medians. Only a jump height that could not be measured withholds its grade — stored
blank plus the reason, never as a zero — and the CSV record names the event frames and
thresholds each number was measured against.

**Clip speed selector:** a slow-motion file is already time-stretched (e.g. 240 fps footage
saved as a 120 fps file plays at ½ speed, so its timestamps run half as fast as real time).
Pick ½ or ¼ speed in the UI and flight time / tempo are converted back to real seconds; otherwise
slow-mo clips report 4× the true jump height. Default is real time (1×). This one is worth taking
seriously because the app got it backwards once: until v0.9.19 the selector was applied as its own
reciprocal, so a clip declared ¼-speed came out 256× too tall rather than 16× too short. An
undeclared or misdeclared time base was therefore capable of more error than the measurement itself.
The direction is now a checked invariant (½ speed must quarter a height, double speed must quadruple it),
not a promise in a comment.

Because flight time is what drives jump height, takeoff and landing are *interpolated
between* frames rather than snapped to them, so timing precision is better than
1/frame-rate even on 30 fps clips (a 300 ms flight is only ~9 frames at 30 fps).

## Where the numbers come from

1. **MediaPipe Pose Landmarker** (`pose_landmarker_full`, ~10 MB) runs locally in the
   browser (WASM + WebGL) and returns 33 2-D landmarks per analyzed frame with a
   visibility confidence. No video leaves your machine — the only network traffic is the
   one-time model + WASM download from a public CDN.
2. **Calibration:** pixel distances are converted to metres using *your* entered height, over the
   nose → shoulder → ankle pixel span. That chain starts below the crown and ends above the floor, so
   it is shorter than the stature it is divided by: joint angles and ratios in body lengths are
   unaffected (the constant cancels), while distances reported in cm — squat and countermovement depth,
   the hip-rise cross-check, the clearance line, stance width, arm travel — inherit that endpoint
   assumption. Flight-time jump height, the graded number, does not: it is measured from time.
3. **Geometry:** joint angles from landmark triples (dot product), trunk lean off
   vertical, hip deviation from the shoulder-ankle line for plank quality.
4. **Physics:** flight time → `h = g·t²/8`, `v₀ = g·t/2`, mean power `P = m·g·v₀` using
   bodyweight + entered load. The push-up window finder calls a fold below 110° and the arm
   straight again at 140°; the scorer's own gates (105° / 145°) are stricter and are what
   the verdict uses.
5. **Scores / tiers:** hand-written piecewise ramps, with a plateau band wherever coaching wants a
   band rather than a point — jump-mode depth peaks across 95–110° of knee, squat-mode depth holds
   full marks across 72–100°, and a push-up rep must clear 105° closed and 145° open before it
   is scored at all — weighted into the 0–100 composite, plus published population and combine ranges
   hardcoded in `SPORT_BENCH`. Reference ranges, not a validated normative database, and no criterion
   validated against a laboratory reference. Every ramp's domain is machine-audited for monotonicity,
   because a table written in the wrong order scores its own opposite without ever throwing an error.

The Technique Guide tab spells all of this out, including the limitations.

## How to run
Because it uses ES modules + fetches the AI model, serve it over `http` (not `file://`):

```bash
cd jump-squat-analyzer
python -m http.server 8000
# or:  npx serve .
```

Open http://localhost:8000 (Chrome or Edge recommended; internet needed once to
download the ~10 MB pose model — analysis itself runs on your device).

## Filming tips (accuracy depends on these)
1. **Side view**, camera tripod-height, perpendicular to the movement plane.
2. Whole body inside frame at all times; athlete large in frame.
3. Steady camera — for game footage pick clips without zoom/pan; broadcast angles reduce accuracy (the app flags uncertain reads).
4. 3–10 second clips work best for a single rep; a burpee clip wants 3–12 chains (or the whole timed test). Stand still ~1 s before the first rep so the app can calibrate the floor line and the standing baseline — the 80th-percentile floor the burpee tab scores against and the quiet-frame median the jump tab uses are both computed from those frames.
5. Enter your real height, bodyweight and load — they drive all physics estimates. An **emptied**
   bodyweight box stops the run and says why, before the pose model downloads: the app cannot tell
   "she typed 165" from "she erased the box" once a number is in the field, and bodyweight is an input
   to the measurement (load penalty, load-scaled depth target), not a preference. Note the box ships
   pre-filled at 165 lb and Reset restores that value, so clear it and type yours.
6. The processing pass is capped at 2,600 pose detections and a wall-clock budget scaled to the clip (45 s at minimum, 5 minutes at maximum); when a pass cannot finish, the app says how far it got and labels the result a window rather than pretending it covered the file. Lower the sample rate to cover a longer clip in one pass.

## Honest limitations
2-D single-camera estimates are coaching-grade, not force-plate grade. Occlusion
(other players), motion blur, high frame-rate TV footage, and camera panning will
degrade numbers. Use trends across sessions, not any single absolute value.

**Codecs:** iPhone records H.265/HEVC, which the browser must be able to decode. On
Windows that means the HEVC Video Extensions; without them the clip loads, shows a
duration, and then never decodes a frame — the app now tests one real frame when you
load a file and tells you the file is undecodable instead of appearing to hang. On a
machine with no usable GPU the pose model falls back from the GPU delegate to the CPU,
which is roughly 3× slower, and says so.

**Testing:** `node --test tests/` runs ten suites, and `node tests/wiring-check.mjs`
checks that every element id the code touches exists in the HTML, and prints the import list to be read
rather than asserted (as of this build it contains the pose model's runtime and nothing else). The suites
are `findwindow` (the rep-window finder against synthetic clips:
a jump with a walk-in, push-up triples, a static clip, an all-rep clip, game footage, a small hop,
landmark jitter, rising onto the toes), `height` (one gravity and one flight-height formula at every
call site, and the takeoff-clearance correction as an exact identity (`T = √(t² + 8c/g)`, costing
one clearance) that is applied on the Jump tab, opted out of on athlete-confirmed frames, and
reported-with-a-reason rather than applied on the Burpee tab), `squat`, `pushup` (measuring one side rather than averaging sides, lengths
as body-length ratios, the sag/pike chord offset, and the pass rule shown beside the verdict),
`burpee` (chain detection, the percentile floor line, the A/B agreement gate, what a declared rep
count does and does not scope, and when a truncated clip may call its count a floor), `curve` (the
ideal-rep templates the athlete is compared against), `coverage` (the analysis-window disclosure and
the rule that a complete run must not carry a warning), `sport` (withheld grades, athlete-confirmed
frames, and the direction a ½- or ¼-speed file must move a height), `record` (provenance
comparability, measured repeatability, how each output surface must phrase a count versus a grade, and
that the footer cannot drift behind the build stamp) and `ramps`, which machine-audits every scoring
anchor table for an ascending domain — the invariant a descending table silently breaks. Each suite
lifts the shipped functions out of `app.js` by source text, so a passing suite is evidence about the
deployed file rather than about a copy of it. All of them exit non-zero on any regression.
