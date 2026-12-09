# JumpLab — Single-Camera Jump Squat, Push-Up & Game Footage Analyzer

Analyze **jump squats**, **push-up form**, and **game footage** (basketball, volleyball,
soccer) from one ordinary video — entirely in your browser. AI pose estimation
(MediaPipe Pose Landmarker) runs locally; no video is uploaded to any server.

## What it measures

Units in the UI are US customary (lb, ft/in, inches); all physics is computed in SI and converted for display.

### Jump squat / game footage mode
| Metric | How |
|---|---|
| Vertical jump height (cm) | flight-time method (`h = g·t²/8`), calibrated to your real height |
| Takeoff velocity, mean power (W, W/kg) | from flight time + your bodyweight **and external load** |
| Countermovement depth & squat angle | knee/hip angle at the bottom of the dip |
| Foot position | stance width vs shoulder width (toe-out noted as camera-limited) |
| Arm distribution | L vs R arm-swing travel, overhead follow-through, symmetry |
| Head angle & trunk lean | shoulder-hip line off vertical; ear-shoulder alignment at apex |
| Triple extension | hip & knee extension at takeoff |
| Leg symmetry | L vs R ankle rise through the jump |

### Push-up mode
Rep count, elbow depth at bottom (90° target), lockout at top, hip sag/pike
(plank rigidity), left/right arm symmetry, tempo — plus a full corrective checklist.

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
flight time has to *imply* the height the hips actually reached (`h = g·t²/8`, within
about a factor of 2). Walking trips the first test and looks like continuous flight — a
real clip read 7.8 s of "airborne" for a body that rose half a metre — so it is rejected
rather than reported. When height cannot be verified the app says so in red, explains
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
Pick ½ or ¼ speed in the UI and flight time / tempo are converted back to real seconds —
otherwise slow-mo clips report 4× the true jump height. Default is real time (1×).

Because flight time is what drives jump height, takeoff and landing are *interpolated
between* frames rather than snapped to them, so timing precision is better than
1/frame-rate even on 30 fps clips (a 300 ms flight is only ~9 frames at 30 fps).

## Where the numbers come from

1. **MediaPipe Pose Landmarker** (`pose_landmarker_full`, ~10 MB) runs locally in the
   browser (WASM + WebGL) and returns 33 2-D landmarks per analyzed frame with a
   visibility confidence. No video leaves your machine — the only network traffic is the
   one-time model + WASM download from a public CDN.
2. **Calibration:** pixel distances are converted to metres using *your* height (ankle →
   shoulder → nose pixel span divided by the height you entered).
3. **Geometry:** joint angles from landmark triples (dot product), trunk lean off
   vertical, hip deviation from the shoulder-ankle line for plank quality.
4. **Physics:** flight time → `h = g·t²/8`, `v₀ = g·t/2`, mean power `P = m·g·v₀` using
   bodyweight + entered load. Push-up reps are elbow-angle cycles (<110° bottom, >150° top).
5. **Scores / tiers:** hand-written coaching thresholds (90–110° knee at the bottom,
   170–180° plank, 30–45° trunk lean) weighted into the 0–100 score, plus published
   population/combine ranges hardcoded in `SPORT_BENCH`. Reference ranges, not a validated
   normative database.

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
4. 3–10 second clips work best; stand still ~1 s before the rep so the app can calibrate the floor and baseline.
5. Enter your real height, bodyweight and load — they drive all physics estimates.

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

**Testing:** `node tests/findwindow.test.mjs` runs the rep-window finder against
synthetic clips (jump with a walk-in, push-up triples, a static clip, a clip that is
all rep, game footage, a 12 cm hop, landmark jitter, and rising onto the toes) and
asserts it finds the rep in the first two and refuses to trim the rest. It exits
non-zero on any regression.
