/* =========================================================
   JumpLab — single-camera biomechanics analyzer
   Pose estimation: MediaPipe Pose Landmarker (runs locally in browser)
   ========================================================= */
import { PoseLandmarker, FilesetResolver } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const CDN_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
const MODEL_NAME = "pose_landmarker_full";           // provenance stamped into sessions & PDF
const APP_VERSION = "0.9.22 · 2026-12-16";              // bump when the PROGRAM changes; a threshold/weight/band change bumps RULES_VERSION below
/* Move the ?v= on style.css and app.js in index.html with this number: it is the only thing
   standing between a deploy and a browser running the previous release out of its cache. */

/* ---------- landmark indices ---------- */
const LM = {
  NOSE: 0, L_EAR: 7, R_EAR: 8,
  L_SHO: 11, R_SHO: 12, L_ELB: 13, R_ELB: 14, L_WRI: 15, R_WRI: 16,
  L_HIP: 23, R_HIP: 24, L_KNE: 25, R_KNE: 26, L_ANK: 27, R_ANK: 28,
  L_HEE: 29, R_HEE: 30, L_FOO: 31, R_FOO: 32
};

/* ---------- units: the UI is US customary, all math stays SI ---------- */
const LB_PER_KG = 2.2046226218, CM_PER_IN = 2.54;
const lbToKg = lb => lb / LB_PER_KG;
const kgToLb = kg => kg * LB_PER_KG;
const cmToIn = cm => cm / CM_PER_IN;
/* display helpers — imperial first, metric second */
const showIn = (cm, d = 1) => `${cmToIn(cm).toFixed(d)} in`;
const showCm = (cm, d = 1) => `${cm.toFixed(d)} cm`;
const showLb = kg => `${kgToLb(kg).toFixed(0)} lb`;
const showFtIn = cm => {
  const r = Math.round(cmToIn(cm));
  return `${Math.floor(r / 12)}'${r % 12}"`;
};
const heightCmFromInputs = () =>
  (+($("heightFt")?.value || 5) * 12 + +($("heightIn")?.value || 8)) * CM_PER_IN;

function initHeightSelects() {
  const ft = $("heightFt"), inch = $("heightIn");
  for (let f = 3; f <= 7; f++) ft.add(new Option(f, f));
  for (let i = 0; i < 12; i++) inch.add(new Option(i, i));
  ft.value = 5; inch.value = 10;                       // 5'10" ≈ 178 cm
  ft.onchange = inch.onchange = updateHeightEcho;
  updateHeightEcho();
}
function updateHeightEcho() {
  $("heightCmEcho").textContent = `(${Math.round(heightCmFromInputs())} cm)`;
}

/* ---------- DOM ---------- */
const $ = id => document.getElementById(id);
const srcVideo = $("srcVideo"), overlay = $("overlay"), octx = overlay.getContext("2d");
const statusMsg = $("statusMsg");

let landmarker = null;
let samples = [];          // [{t, pts, world}]  pts in pixel coords
let lastReport = null;     // for export
let activeTab = "jump";
let mediaRecorder = null, camStream = null;

/* =========================================================
   TABS
========================================================= */
document.querySelectorAll(".tab").forEach(btn => {
  btn.onclick = () => {
    const prevTab = activeTab;
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeTab = btn.dataset.tab;
    $("guidePanel").classList.toggle("hidden", activeTab !== "guide");
    document.querySelector(".settings").classList.toggle("hidden", activeTab === "guide");
    document.querySelector(".capture").classList.toggle("hidden", activeTab === "guide");
    if (activeTab === "sport") $("captureTitle").textContent = "Game footage (basketball / volleyball / soccer …)";
    else if (activeTab === "pushup") $("captureTitle").textContent = "Push-up video (side view, whole body)";
    else if (activeTab === "squat") $("captureTitle").textContent = "Squat video — side view for depth & trunk, front view for knee tracking";
    else if (activeTab === "burpee") $("captureTitle").textContent = "Burpee video (push-up + jump, side view, whole body)";
    else $("captureTitle").textContent = "Jump squat video";
    $("pushupVariantRow").classList.toggle("hidden", activeTab !== "pushup");
    $("burpeeVariantRow").classList.toggle("hidden", activeTab !== "burpee");
    $("burpeeTestRow").classList.toggle("hidden", activeTab !== "burpee");
    $("burpeeRepsRow").classList.toggle("hidden", activeTab !== "burpee");
    $("squatProtocolRow").classList.toggle("hidden", activeTab !== "squat");
    /* Camera placement measurably changes pose-estimation accuracy, and it changes the
       squat and the push-up DIFFERENTLY (Oliosi et al., 2026) - so the filming note
       under the camera select is rewritten per tab instead of one universal tip. */
    $("filmHint").innerHTML = activeTab === "pushup"
      ? "\ud83d\udcf7 Put the camera <b>on the floor, straight to the side</b>, level with the body - a phone propped against a shoe works. A camera above floor level looks along the body and flattens exactly the hip sag and elbow depth this tab reads. The squat wants a different spot on purpose: one phone position does not fit both tasks."
      : activeTab === "squat"
      ? "\ud83d\udcf7 A <b>side</b> view shows the depth and trunk the protocol grades; a <b>front</b> view shows knee tracking and pelvic level. Camera position affects squats and push-ups differently, so these tabs intentionally ask for different setups."
      : activeTab === "burpee"
      ? "\ud83d\udcf7 Side view, far enough back that the <b>whole chain</b> stays in frame - plank to jump landing and back. Camera near the middle height of that range, not the standing height."
      : "\ud83d\udcf7 Film from the <b>side</b>, camera level with the athlete, whole body in frame, steady camera. For game footage, pick clips where the player is large in frame and the camera is steady.";
    /* A report, a skeleton overlay and a trim window belong to the MODE that made
       them. Carrying a push-up's overlay and numbers under the Jump Squat header
       reads as a bug — and invites reading one mode's results as another's. On a
       real mode switch, clear the working pass (the pose cache survives, so
       re-analyzing the same clip stays fast) and wipe the painted skeleton. */
    if (prevTab !== activeTab && prevTab !== "guide" && activeTab !== "guide" && running) {
      /* The sampler owns the playhead for the length of a run; wiping its samples
         mid-pass produces a report built from a half-cleared pass. The tab UI still
         switches (that is what was clicked), the working pass is left alone. */
      status(`Switched to ${btn.textContent.replace(/^\S+\s/, "")} while an analysis is still running — that run reports into the mode it started in. Press ✕ Cancel first to measure this clip in the new mode.`);
    } else if (prevTab !== activeTab && prevTab !== "guide" && activeTab !== "guide") {
      /* clearWorkingPass() is what makes that status line true: it empties the pass,
         wipes the painted skeleton, hides the review panel AND drops lastReport, so a
         Jump → Squat → Jump round trip cannot re-show a report whose ▶ show frame
         buttons seek an emptied sample list. */
      clearWorkingPass();
      status(`Switched to ${btn.textContent.replace(/^\S+\s/, "")} — the previous mode's overlay and report are cleared. Press ▶ Analyze to measure this clip in the new mode (the pose pass may reuse the tracked landmarks, so it is fast).`);
    }
    $("results").classList.toggle("hidden", !lastReport || lastReport.tab !== activeTab || activeTab === "guide");
  };
});

/* =========================================================
   VIDEO INPUT
========================================================= */
/* One place that forgets a clip's leftovers. A report, a painted skeleton and an open
   review panel all belong to the clip and mode that produced them, and TWO paths need
   to forget them: switching mode (which did) and loading a different file (which
   forgot the samples, the overlay, the report and the panel). The file path's gap was
   visible: analyze clip A, choose clip B, press play — clip A's skeleton is painted
   over clip B, because the overlay un-hides whenever a sample list exists, and the
   whole results panel still showed clip A's numbers under clip B's filename. */
function clearWorkingPass() {
  samples = []; samplesInfo = null; lastReport = null;
  /* clearRect obeys the canvas transform, and the last paint left a scaled, offset one
     in place — clearing without resetting it only wipes part of the old skeleton, which
     then reappears the moment the overlay un-hides. Reset to identity FIRST. */
  octx.setTransform(1, 0, 0, 1, 0, 0);
  octx.clearRect(0, 0, overlay.width, overlay.height);
  overlay.classList.add("hidden");
  $("reviewPanel").classList.add("hidden");
  $("results").classList.add("hidden");
}

/* The analysis in flight, if any. Loading a new clip awaits this instead of yanking
   srcVideo.src out from under a sampler that is mid-seek — that race produced stalled
   decodes and timestamps from two different videos in one sample list. */
let runPromise = null;
/* Can this browser actually decode the file? iPhone records H.265/HEVC: the container
   opens fine (so duration is known and the UI looks happy) but no picture ever decodes,
   which otherwise shows up as an analysis that never finishes. Test one real frame. */
async function decodeCheck(name) {
  const v = srcVideo;
  try {
    await new Promise(r => v.readyState >= 1 ? r() : waitEvent(v, "loadedmetadata"));
  } catch (e) { /* fall through to the frame test */ }
  if (!isFinite(v.duration) || v.duration <= 0)
    return `${name}: the browser cannot read this file's duration. Re-export it as MP4/H.264 and try again.`;
  if (!v.videoWidth)
    return `${name}: no video track could be decoded (${v.videoWidth}×${v.videoHeight}).`;
  try {
    v.currentTime = Math.min(0.2, v.duration / 2);
    await withTimeout(nextFrame(v), 10000, "First frame decode");
  } catch (e) {
    const hevc = !v.canPlayType('video/mp4; codecs="hvc1.1.6.L93.B0"') && !v.canPlayType('video/mp4; codecs="hev1.1.6.L93.B0"');
    return `${name}: no video frame could be decoded, so there is nothing to analyze.` +
      (hevc ? ` iPhone clips are usually H.265/HEVC — install the "HEVC Video Extensions" from the Microsoft Store, or re-export/shrink the clip as H.264.` :
              ` Try converting the clip to MP4/H.264.`);
  }
  v.currentTime = 0;
  return null;
}

/* ── In-browser clip conversion (ffmpeg.wasm) ─────────────────────────────
   iPhone records .MOV in H.265/HEVC, which Chrome cannot decode at all and
   Edge decodes only haltingly. Rather than turning the user away, rebuild the
   clip as H.264 MP4 locally with ffmpeg.wasm: the file never leaves the
   device, and the single-thread core needs no special security headers, so it
   works on plain static hosting. The ~32 MB core downloads once, lazily —
   only when a clip actually fails to decode. */
let lastFile = null;
let ffmpegInstance = null;
async function getFFmpeg() {
  if (ffmpegInstance?.loaded) return ffmpegInstance;
  setProgress(0, "Downloading the video converter engine (~32 MB, one time only)…");
  /* ffmpeg.wasm 0.12 single-thread, vendored same-origin at /vendor/ffmpeg/:
     the CDN builds die on static hosting (cross-origin worker) or need
     SharedArrayBuffer (which GitHub Pages cannot enable). Same-origin + the
     non-mt core needs neither, and the engine is cached by the browser after
     the first conversion. */
  const { FFmpeg } = await import("./vendor/ffmpeg/index.js");
  const ff = new FFmpeg();
  ff.on("log", ({ message }) => console.debug("[ffmpeg]", message));
  await ff.load({
    coreURL: new URL("./vendor/ffmpeg/ffmpeg-core.js", location.href).href,
    wasmURL: new URL("./vendor/ffmpeg/ffmpeg-core.wasm", location.href).href
  });
  ff.loaded = true;
  ffmpegInstance = ff;
  return ff;
}

async function convertClip() {
  if (!lastFile) { status("Re-select the video file first — the browser dropped its handle on it.", true); return; }
  $("convertBtn").disabled = true;
  $("analyzeBtn").disabled = true;
  try {
    const ff = await getFFmpeg();
    const ext = (lastFile.name.match(/\.([a-z0-9]+)$/i) || [, "mov"])[1].toLowerCase();
    const inName = "input." + ext, outName = "output.mp4";
    setProgress(0, "Reading the clip…");
    await ff.writeFile(inName, new Uint8Array(await lastFile.arrayBuffer()));
    const dur = isFinite(srcVideo.duration) && srcVideo.duration > 0 ? srcVideo.duration : null;
    const onProg = ({ time }) => {
      if (dur) setProgress(Math.min(0.98, time / 1e6 / dur), `Converting ${lastFile.name} → MP4… ${Math.round(Math.min(98, time / 1e6 / dur * 100))}%`);
      else setProgress(0.5, `Converting ${lastFile.name} → MP4… (duration unknown)`);
    };
    ff.on("progress", onProg);
    let ok = true;
    try {
      await ff.exec(["-i", inName, "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                     "-pix_fmt", "yuv420p", "-movflags", "faststart", "-an", outName]);
    } catch (e) { ok = false; console.error(e); }
    ff.off("progress", onProg);
    const data = await ff.readFile(outName).catch(() => null);
    await ff.deleteFile(inName).catch(() => {});
    await ff.deleteFile(outName).catch(() => {});
    if (!ok || !data || !data.length) throw "The converter could not read this file (ffmpeg failed on it).";
    const blob = new Blob([data], { type: "video/mp4" });
    const convertedName = lastFile.name.replace(/\.[a-z0-9]+$/i, "") + " (MP4).mp4";
    srcVideo.src = URL.createObjectURL(blob);
    videoName = convertedName;
    poseCache = null; detectedFps = null; samplesInfo = null;
    $("fpsInfo").textContent = "re-checking the converted clip…";
    const bad = await decodeCheck(convertedName);
    if (bad) throw "The converted file still will not decode: " + bad;
    const fps = await probeSourceFps();
    if (fps) {
      detectedFps = fps;
      $("fpsInfo").textContent = `source: ${fps} fps · ${srcVideo.videoWidth}×${srcVideo.videoHeight} · converted from HEVC`;
      const sel = $("fpsSel");
      [...sel.options].filter(o => o.dataset.dynamic).forEach(o => o.remove());
      if (![...sel.options].some(o => +o.value === fps)) {
        const opt = new Option(`${fps} fps (every frame in this file)`, fps);
        opt.dataset.dynamic = "1";
        sel.add(opt);
      }
      sel.value = String(fps);
    }
    $("convertBtn").classList.add("hidden");
    $("analyzeBtn").disabled = false;
    status(`✔ Converted to MP4 (${Math.round(blob.size / 1e6 * 10) / 10} MB) — the clip is playable and decodable now. Press ▶ Analyze.`);
  } catch (e) {
    status("Conversion failed: " + ((e && e.message) || e) + " — as a fallback, re-export the clip as MP4/H.264 (iPhone: Settings → Camera → Formats → Most Compatible).", true);
    $("analyzeBtn").disabled = !srcVideo.src;
  } finally {
    $("convertBtn").disabled = false;
    setProgress(1, "");
  }
}
$("convertBtn").onclick = convertClip;

$("fileInput").onchange = async e => {
  const f = e.target.files[0];
  if (!f) return;
  if (runPromise) {
    status("Waiting for the analysis in progress to settle — press ✕ Cancel to load this clip sooner.");
    await runPromise.catch(() => {});
  }
  lastFile = f;
  srcVideo.src = URL.createObjectURL(f);
  videoName = f.name;
  clearWorkingPass();    // the previous clip's report, skeleton and marks are not this clip's
  clearReviewMarks();   // marks belong to the clip they were taken on
  poseCache = null;
  srcVideo.classList.remove("hidden");
  $("analyzeBtn").disabled = false;
  $("convertBtn").classList.add("hidden");
  $("fpsInfo").textContent = "reading frame rate…";
  detectedFps = null; samplesInfo = null;
  status("Video loaded: " + f.name + ". Press Analyze.");
  const bad = await decodeCheck(f.name);
  if (bad) {
    $("fpsInfo").textContent = "this file cannot be decoded";
    $("analyzeBtn").disabled = true;
    $("convertBtn").classList.remove("hidden");
    status(bad + " Press the 🔁 Convert button — the app will rebuild the clip as MP4 inside your browser (nothing is uploaded), then Analyze becomes available.", true);
    return;
  }
  const fps = await probeSourceFps();
  if (!fps) { $("fpsInfo").textContent = "frame rate unknown — will auto-cap while sampling"; return; }
  detectedFps = fps;
  $("fpsInfo").textContent = `source: ${fps} fps · ${srcVideo.videoWidth}×${srcVideo.videoHeight}`;
  // offer the file's own rate so "every frame" is one click away
  const sel = $("fpsSel");
  [...sel.options].filter(o => o.dataset.dynamic).forEach(o => o.remove());
  if (![...sel.options].some(o => +o.value === fps)) {
    const opt = new Option(`${fps} fps (every frame in this file)`, fps);
    opt.dataset.dynamic = "1";
    sel.add(opt);
  }
  sel.value = String(fps);
  status(`Video loaded: ${f.name} — ${fps} fps, ${srcVideo.videoWidth}×${srcVideo.videoHeight}. Press Analyze.`);
};

$("camBtn").onclick = async () => {
  /* getUserMedia takes a second or two and shows nothing while it waits. Without this
     guard a double-click opens the camera TWICE, keeps only the second stream in
     camStream, and the first one keeps the camera light on with nothing left to stop
     it except closing the tab. */
  $("camBtn").disabled = true;
  let camFps = 30;
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", frameRate: { ideal: 120, max: 240 } }, audio: false
    });
    camFps = Math.round(camStream.getVideoTracks()[0].getSettings().frameRate || 30);
  } catch (err) {
    $("camBtn").disabled = false;
    status("Camera blocked: " + err.message, true); return;
  }
  $("camBtn").disabled = false;
  const cam = $("camVideo");
  cam.srcObject = camStream; cam.play();
  $("camWrap").classList.remove("hidden");
  $("recBtn").classList.remove("hidden");
  $("recBtn").onclick = startRecording;      // the Stop handler from a previous session must not survive
  $("recBtn").textContent = "⏺ Record";
  $("camBtn").classList.add("hidden");
  $("camFpsInfo").classList.remove("hidden");
  $("camFpsInfo").textContent = `camera is live at ${camFps} fps — recording at that rate. ` +
    (camFps < 60 ? "Most webcams top out at 30 fps; for higher detail record slow-motion on a phone and upload the file." : "");
  cam.dataset.fps = camFps;
};

function startRecording() {
  const cam = $("camVideo");
  const fps = +cam.dataset.fps || 30;
  const chunks = [];
  const rec = new MediaRecorder(cam.captureStream(fps));
  rec.ondataavailable = e => chunks.push(e.data);
  rec.onstop = () => {
    const blob = new Blob(chunks, { type: "video/webm" });
    srcVideo.src = URL.createObjectURL(blob);
    videoName = "webcam-" + new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    poseCache = null;
    clearWorkingPass();      // whatever was on screen belongs to the clip before this one
    clearReviewMarks();
    srcVideo.classList.remove("hidden");
    camStream?.getTracks().forEach(t => t.stop());
    $("camWrap").classList.add("hidden");
    $("recBtn").classList.add("hidden");
    $("camBtn").classList.remove("hidden");
    $("analyzeBtn").disabled = false;
    detectedFps = null; samplesInfo = null; $("fpsInfo").textContent = "";
    status(`Recording ready (${fps} fps webm). Press Analyze. Keep clips short (3–10 s is ideal).`);
  };
  rec.start();
  status("● Recording… perform the rep(s), then press Stop.");
  $("recBtn").textContent = "⏹ Stop recording";
  /* The button is a two-state control, so the next press must be wired to the NEXT
     recorder, not this one. It used to be left pointing at stopOnce over an already
     stopped recorder: record → stop → open the camera again → press Record, and the
     press hit `rec.state !== "recording"` and did nothing, silently, for the rest of
     the page's life. camBtn's click restores this handler for the same reason. */
  $("recBtn").onclick = () => { if (rec.state === "recording") rec.stop(); };
}
$("recBtn").onclick = startRecording;

/* =========================================================
   MODEL
========================================================= */
let delegateInUse = null;

async function ensureModel() {
  if (landmarker) return;
  setProgress(0, "Loading AI pose model (~10 MB, one-time)…");
  const vision = await FilesetResolver.forVisionTasks(CDN_WASM);
  /* GPU is several times faster but needs a working WebGL2 context. Blocked GPUs,
     old drivers, remote desktops and headless browsers fail it — and until now that
     failure surfaced as a generic "try reloading". Try GPU, fall back to CPU. */
  let lastErr = null;
  for (const delegate of ["GPU", "CPU"]) {
    try {
      landmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: "VIDEO", numPoses: 1
      });
      delegateInUse = delegate;
      /* Warm the GPU pipeline BEFORE anything is timed. The first inferences
         compile shaders and can cost ~1 s each; those cold-start seconds were
         landing inside the pace estimate of the anti-hang guard, so the very
         first analysis always projected hopeless and stopped early — while
         every re-run of the same clip finished fine. Three blank-frame
         detections make the later timing honest. */
      try {
        const warm = document.createElement("canvas");
        warm.width = warm.height = 320;
        for (let i = 1; i <= 3; i++) landmarker.detectForVideo(warm, mpTs += 33);
      } catch { /* warm-up failing is not fatal — the real pass will report itself */ }
      if (delegate === "CPU") status("Pose model is running on the CPU (no usable GPU) — expect slower analysis.", true);
      return;
    } catch (e) {
      lastErr = e;
      landmarker = null;
    }
  }
  throw "The pose model could not start on this browser (" +
        String(lastErr?.message || lastErr).slice(0, 160) +
        "). Check your internet connection (the model downloads from a CDN) and that hardware acceleration is enabled in the browser.";
}

/* =========================================================
   FRAME SAMPLING
   A video file only holds the frames the camera actually recorded. We read the
   file's real frame rate first (requestVideoFrameCallback gives us the decoder's
   presentation timestamps) and cap sampling at it: asking for 120 fps from a
   30 fps clip would just run the model on the same decoded frame four times —
   slower, with no extra information.
========================================================= */
const waitEvent = (el, ev) => new Promise(r => el.addEventListener(ev, () => r(), { once: true }));
const nextFrame = v => v.requestVideoFrameCallback
  ? new Promise(r => v.requestVideoFrameCallback(r))    // resolves with (now, metadata)
  : new Promise(r => requestAnimationFrame(r));

const MAX_SAMPLES = 2600;   // cap on pose detections per clip (time budget)
/* One definition of "bottom of a push-up", shared by the trimmer and the analyzer.
   They used to disagree (115° vs 110°): the trimmer would find reps in a window the
   analyzer then declared empty, and the clip failed with "No push-up reps detected". */
const PUSHUP_BOTTOM_DEG = 110;
/* Longest stretch we sample. Not a technical limit — sampling is now one forward
   playthrough, so a 3-minute clip would simply take 3 minutes and mostly be
   standing around. Say so instead of truncating in silence. */
const MAX_CLIP = 30;
const STD_RATES = [23.98, 24, 25, 30, 48, 50, 60, 90, 100, 120, 150, 200, 240];
const roundFps = f => STD_RATES.find(x => Math.abs(f - x) < x * 0.06) ?? Math.round(f);

let detectedFps = null;     // real frame rate of the loaded file
let samplesInfo = null;     // what we actually ended up sampling

/* MediaPipe requires STRICTLY increasing timestamps for the entire lifetime of the
   landmarker. Seeding a fresh performance.now() per pass goes backwards relative to
   a counter the previous pass already advanced (the coarse scan ticks +1 ms per
   frame, which outruns the clock on fast seeks), and the graph dies with
   "Packet timestamp mismatch". One shared, never-reset counter fixes it. */
let mpTs = Math.round(performance.now());

/* Learn the file's frame rate by counting real decoded frames over ~0.7 s. */
async function probeSourceFps() {
  const v = srcVideo;
  if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) return null;
  await new Promise(r => v.readyState >= 2 ? r() : waitEvent(v, "canplay").then(r));
  const t0 = v.currentTime;
  return new Promise(resolve => {
    const times = [];
    const wall0 = performance.now();
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      v.pause();
      v.currentTime = t0;
      const span = times.length > 1 ? times[times.length - 1] - times[0] : 0;
      resolve(times.length > 1 && span > 0.04 ? roundFps((times.length - 1) / span) : null);
    };
    const tick = (now, meta) => {
      times.push(meta.mediaTime);
      if (performance.now() - wall0 > 700 || v.ended) return finish();
      v.requestVideoFrameCallback(tick);
    };
    v.requestVideoFrameCallback(tick);
    v.play().catch(finish);
    setTimeout(finish, 3000);            // never leave the UI waiting
  });
}

/* Race a promise against a deadline, so one stalled frame cannot hang the run. */
const withTimeout = (p, ms, what) => Promise.race([
  p,
  new Promise((_, rej) => setTimeout(() => {
    const e = new Error(`${what} timed out after ${ms / 1000}s`);
    e.timeout = true;
    rej(e);
  }, ms))
]);

let cancelRequested = false;
let budgetHit = false;

/* ── Sampling by continuous playback ──────────────────────────────────────
   Teleporting the playhead (currentTime = t, wait for "seeked") looks simple,
   but it is the least reliable thing you can ask a browser to do: every seek
   tears down and restarts the decoder, and when the decoder fails to deliver,
   "seeked" never fires and the loop waits forever. That is why a 13-second clip
   ran for half an hour on real footage.

   Measured on a real 12.85 s 1080p HEVC clip in Chrome:
     • playing forward delivers all 385 frames in 12.9 s, 0 dropped, and every
       frame the decoder presents is a genuine source frame with its own
       presentation timestamp;
     • one paused seek issued after the clip had been played delivered nothing
       in 8 s (and the old loop would have waited on it indefinitely).
   So we play the file once and take the frames Chrome presents. The cost is
   bounded by the clip's own length — no hangs, no wasted decode. */
const STALL_MS = 4000;

const nextFrameMeta = v => new Promise(res => {
  v.requestVideoFrameCallback((now, meta) => res(meta));
});

/* One seek, with an escape hatch: if the browser will not complete it, rebuild
   the media pipeline and try again rather than waiting on "seeked". */
async function seekTo(t) {
  const v = srcVideo;
  if (Math.abs(v.currentTime - t) < 0.02) return true;
  v.pause();
  v.currentTime = t;
  try { await withTimeout(waitEvent(v, "seeked"), STALL_MS, "Seek"); return true; }
  catch (e) {
    try { v.load(); await withTimeout(waitEvent(v, "loadedmetadata"), 8000, "Reload"); } catch (ignored) { /* still try */ }
    v.currentTime = t;
    try { await withTimeout(waitEvent(v, "seeked"), STALL_MS, "Seek after reload"); return true; }
    catch (ignored) { return false; }
  }
}

/* Advance exactly one frame at a time: play, wait for the next frame the decoder
   presents, pause, run the model on that frame. Decoupling from real time is the
   whole point — a slow machine then takes longer instead of silently dropping
   frames. (Measured on the continuous-playback version: a 12.85 s 30 fps clip
   yielded only 42 of its 385 frames because the model cost more than 33 ms, and
   the analysis of those 42 frames reported a 10 s flight time and a 111 mph
   takeoff velocity. Frame stepping analyzed every frame at 24-55 ms each.)
   `stride` applies the requested sample rate by skipping detections, never by
   inventing frames the camera never recorded. */
async function collectSamples({ stride = 1, from = 0, to, label = "Tracking pose", budgetMs = 150000 }) {
  const v = srcVideo;
  const out = [];
  const span = Math.max(0.01, to - from);
  const wallStart = performance.now();
  budgetHit = false;
  let n = 0, stalls = 0, tsBase = null, lastT = -1;
  let pxW = null, pxH = null;   // video size the already-tracked pts are expressed in
  /* Per-frame paces, so the budget projection uses the machine's CURRENT speed
     (median of the recent frames), not an average contaminated by model
     warm-up, the opening seek, or a mid-pass stall. */
  const frameDt = [];
  let tTick = performance.now();

  await seekTo(from);

  while (true) {
    if (cancelRequested) { status(`Cancelled after ${out.length} poses.`, true); break; }
    const elapsed = performance.now() - wallStart;
    if (elapsed > budgetMs) {
      budgetHit = true;
      status(`Stopped after ${Math.round(elapsed / 1000)}s — showing results for the ${out.length} frames it reached.`, true);
      break;
    }

    /* One step forward. If the decoder stops cooperating, nudge the playhead and
       try again; three dead steps in a row ends the pass instead of hanging it. */
    let meta = null;
    try {
      await v.play().catch(() => {});
      meta = await withTimeout(nextFrameMeta(v), STALL_MS, "Frame delivery");
      v.pause();
      stalls = 0;
    } catch (err) {
      v.pause();
      if (v.ended) break;
      stalls++;
      if (stalls >= 3) { budgetHit = true; status(`The decoder stopped delivering frames at ${v.currentTime.toFixed(1)} s — analyzing the ${out.length} frames captured before that.`, true); break; }
      setProgress((v.currentTime - from) / span, `${label} decoder stalled, nudging forward (${stalls})…`);
      await seekTo(Math.min(to - 0.05, Math.max(from, v.currentTime + 0.4)));
      continue;
    }

    const t = Number.isFinite(meta.mediaTime) ? meta.mediaTime : v.currentTime;
    if (t > to + 1e-3 || v.ended) break;
    if (t <= lastT + 1e-4) {                      // the decoder offered the same frame twice
      if (++stalls > 6) { budgetHit = true; status(`Frame delivery looped at ${t.toFixed(2)} s — analyzing the ${out.length} frames captured so far.`, true); break; }
      continue;
    }
    lastT = t;
    if (t < from - 0.05) continue;                // the seek landed a little early

    const frac = (t - from) / span;
    frameDt.push(performance.now() - tTick); tTick = performance.now();
    const eta = frac > 0.03 ? Math.max(0, Math.round(elapsed / frac * (1 - frac) / 1000)) : null;
    setProgress(frac, `${label} ${Math.round(100 * frac)}% · frame ${out.length} · ${Math.round(elapsed / 1000)}s${eta !== null ? ` · ~${eta}s left` : ""}`);

    /* Fail fast, and say why — but judge the pace by the RECENT median frame
       time, projected over the frames still to come. The old estimate averaged
       the whole pass from frame one, which counted the model's cold-start and
       the opening seek: the first analysis of a session always projected past
       the budget and stopped half-finished, while re-runs of the same clip
       sailed through. Warm-up is now paid before timing starts, and one early
       slow frame can no longer sink a pass that is actually keeping pace. */
    if (frac > 0.12 && frameDt.length > 15) {
      const per = med(frameDt.slice(-40));
      const proj = elapsed + per * Math.max(0, n / frac - n);
      if (proj > budgetMs) {
        budgetHit = true;
        status(`This machine is currently tracking about ${(1000 / per).toFixed(0)} frames/s — the remaining ${(span - (t - from)).toFixed(1)} s of clip would need ~${Math.round(proj / 1000)}s, over the ${Math.round(budgetMs / 1000)}s limit. Stopped with ${out.length} frames analyzed; pick a lower sample rate to cover the clip in one pass.`, true);
        break;
      }
    }

    if (n++ % stride) continue;

    /* Real presentation timestamps, shifted so the sequence continues after the
       previous pass: strictly increasing (MediaPipe's hard requirement) while
       still carrying the true inter-frame spacing it uses to smooth landmarks. */
    const tMs = Math.round(t * 1000);
    if (tsBase === null) tsBase = mpTs + 1 - tMs;
    mpTs = Math.max(tsBase + tMs, mpTs + 1);

    /* The video's reported size can CHANGE mid-file: phone clips carry rotation
       metadata the browser applies only when the first real frame decodes (the
       coded 1920×1080 becomes the displayed 1080×1920). Landmarks are stored in
       pixel space, so a mid-pass flip bakes two different coordinate systems into
       one pass — the overlay then paints the skeleton off the athlete until the
       whole clip is re-run. Detect the flip and rescale everything tracked under
       the old size, so one pass is always internally consistent. */
    const vw = v.videoWidth, vh = v.videoHeight;
    if (pxW && vw && (vw !== pxW || vh !== pxH)) {
      const kx = vw / pxW, ky = vh / pxH;
      for (const s of out) for (const p of s.pts) { p.x *= kx; p.y *= ky; }
      fitPlayer();   // the wrapper's aspect was set from the pre-rotation size
    }
    if (vw && vh) { pxW = vw; pxH = vh; }

    const res = landmarker.detectForVideo(v, mpTs);
    if (res.landmarks?.length) {
      const lm = res.landmarks[0];
      if ((lm[LM.L_HIP].visibility ?? 1) > 0.3 || (lm[LM.R_HIP].visibility ?? 1) > 0.3) {
        out.push({ t, pts: toPixels(lm, v), world: res.worldLandmarks?.[0] });
      }
    }
  }

  v.pause();
  return out;
}

/* Where is the rep? Scan the whole clip at a low rate, then keep the movement
   plus a short tail. That tail is not dead time: the floor line, the standing
   baseline hip height and the start of the countermovement all come from it. */
function findWindow(sims, mode, dur) {
  const n = sims.length;
  if (n < 8) return null;
  const times = sims.map(s => s.t);
  /* scale = ankle-mid to shoulder-mid ≈ 0.8 of standing height; every threshold
     below is a fraction of that, so it behaves the same for a 5 ft and a 6'8" athlete */
  const bodyPx = med(sims.map(s => dist(
    mid(s.pts[LM.L_ANK], s.pts[LM.R_ANK]), mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO])) + 1)) || 100;

  let tA = null, tB = null, how = "";

  if (mode === "pushup") {
    /* A push-up window is where an arm folds — or, when the wrists are lost (which is what
       floor work does to that landmark), where the shoulders keep coming back down. The
       old test averaged the two arms: from the side the far arm hides behind the torso, so
       an honest set of reps could read as one straight arm and the clip trimmed to
       nothing. The method answers that occlusion by measuring ONE side; the window takes
       the other half of the same lesson and counts EITHER arm folding. */
    const armFold = (p, a, b, c) => (p[a]?.v > 0.3 && p[b]?.v > 0.3 && p[c]?.v > 0.3)
      ? ang(p[a], p[b], p[c]) : NaN;
    const rawEl = sims.map(s => {
      const L = armFold(s.pts, LM.L_SHO, LM.L_ELB, LM.L_WRI), R = armFold(s.pts, LM.R_SHO, LM.R_ELB, LM.R_WRI);
      return Number.isFinite(L) && Number.isFinite(R) ? Math.min(L, R) : (Number.isFinite(L) ? L : R);
    });
    const seenEl = rawEl.filter(Number.isFinite);
    const gapVal = seenEl.length ? med(seenEl) : NaN;      // NaN when NO arm is readable anywhere
    const el = smooth(rawEl.map(v => Number.isFinite(v) ? v : (Number.isFinite(gapVal) ? gapVal : 180)), 3);
    /* Distinct folds, counted the way a coach counts them: the arm goes down past the bottom
       line and comes back up past the gate before it can be counted again. Landmark jitter
       crossing the 110° line while the arm is down there does not start a second fold, and
       neither does a second wiggle inside the same descent — both of which the raw low-frame
       count reported as "3 arm-folds found" on a clip with one rep in it, a number the viewer
       could not check against their own video. */
    const lows = [];
    const straight = Math.max(PUSHUP_BOTTOM_DEG + 25, 140);   // where the arm reads as back out straight
    let folded = false, deep = -1;
    for (let i = 0; i < n; i++) {
      if (!folded) { if (el[i] < PUSHUP_BOTTOM_DEG) { folded = true; deep = i; } }
      else {
        if (el[i] < el[deep]) deep = i;                      // keep this fold's deepest frame
        if (el[i] >= straight) { lows.push(deep); folded = false; }
      }
    }
    if (folded) lows.push(deep);                             // the clip ended mid-rep
    /* The window is the REPS, not the instants at the bottom of them. Marking only the low
       frames cut a slow-tempo set (down over 2.5 s, up over 2.5 s, which is what push-up
       coaching asks for) to the bottom 1.5 s of one rep: inside that fragment the arm never
       looks like it folded and the shoulder barely moves, and the report blamed the filming
       for a window that was ours. So each end is extended out to where the arm is straight
       again, which is where a rep begins and ends. */
    if (lows.length) {
      let a = lows[0], b = lows.at(-1);
      while (a > 0 && el[a] < straight) a--;
      while (b < n - 1 && el[b] < straight) b++;
      tA = times[a]; tB = times[b]; how = `${lows.length} arm-fold${lows.length > 1 ? "s" : ""} found`;
    }
    else {
      /* No readable fold anywhere: the shoulder's own travel, the signal the rating itself
         places its reps on. Two clean down-and-back-up moves are enough to call a window, and
         "down and back up" is measured the way the rating measures it (shoulderDips: the drop
         from the top the body came down from). The fixed ±0.4 s test this replaces could not
         see a slow dip at all — its whole window is inside the dip — so a slow set with lost
         wrists produced no window, fell through to the generic motion fallback, and was left
         untrimmed or trimmed to the wrong thing. Using the same measure twice also means the
         window and the reps can never disagree about what a rep is. */
      const shY = smooth(sims.map(s => mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]).y), 3);
      const dtS = (times[1] - times[0]) || 0.033;
      const thr = Math.max(4, 0.02 * bodyPx);
      /* one entry per dip: a plateau or a shoulder held at the bottom scores as several
         consecutive maxima, and counting those as reps would say "7 shoulder travels" for two */
      const dips = [];
      for (const d of shoulderDips(shY, dtS))
        if (d.prom >= thr && (!dips.length || d.i - dips.at(-1).i > Math.round(0.5 / dtS))) dips.push(d);
      if (dips.length >= 2) {
        tA = times[dips[0].from]; tB = times[dips.at(-1).to];
        how = `${dips.length} shoulder travels found`;
      }
    }
  } else if (mode === "squat") {
    /* A squat window is where the HIP DIPS, not where the feet leave the floor:
       on a clip containing both a jump and squats, a flight-based window would
       lock onto the jump and cut the actual squat set away. The standing frames
       the padding below keeps are what the squat baseline calibrates from. */
    const drops = smooth(sims.map(s => mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]).y), 3);
    const standY = [...drops].sort((a, b) => a - b)[Math.floor(n * 0.15)];   // smallest dips = standing
    let a = -1, b = -1, dips = 0;
    for (let i = 0; i < n; i++)
      if (drops[i] - standY > 0.09 * bodyPx) { if (a < 0) a = i; b = i; dips++; }
    if (a >= 0) { tA = times[a]; tB = times[b]; how = `hip-dip activity (${dips} frames)`; }
  } else if (mode === "burpee") {
    /* The burpee window spans the first floor phase or flight to the last of either —
       the whole chain, because the transitions ARE the exercise. */
    const loYb = sims.map(s => footLowY(s.pts));
    const floorYb = med(loYb);
    const clearb = loYb.map(y => (floorYb - y) / bodyPx);
    const tiltb = smooth(sims.map(s => {
      const sh = mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]), hp = mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]);
      return Math.atan2(Math.abs(sh.x - hp.x), Math.max(1e-6, hp.y - sh.y)) * 180 / Math.PI;
    }), 5);
    let a = -1, b = -1, ev = 0;
    for (let i = 0; i < n; i++)
      if (tiltb[i] > 60 || clearb[i] > 0.05) { if (a < 0) a = i; b = i; ev++; }
    if (a >= 0 && ev > 3) { tA = times[a]; tB = times[b]; how = `burpee chain (${ev} floor/air event frames)`; }
  } else {
    const loY = sims.map(s => footLowY(s.pts));
    const up = loY.map(y => (med(loY) - y) / bodyPx);           // body-lengths above the floor
    const runs = [];
    for (let i = 0; i < n; i++) {
      if (up[i] > 0.06) {                                        // ≈ 8 cm off the floor
        if (runs.length && i - runs.at(-1).b <= 2) runs.at(-1).b = i;
        else runs.push({ a: i, b: i });
      }
    }
    const best = runs.length ? runs.map(r => ({ ...r, peak: Math.max(...up.slice(r.a, r.b + 1)) }))
                                    .sort((x, y) => y.peak - x.peak)[0] : null;
    if (best && best.peak > 0.12) { tA = times[best.a]; tB = times[best.b]; how = "feet-off-floor run"; }   // ≈ 17 cm: real height, not jitter
  }

  if (tA === null) {
    // generic fallback: motion energy of the big joints
    const e = [0];
    for (let i = 1; i < n; i++) {
      const dt = Math.max(1e-3, times[i] - times[i - 1]);
      let m = 0;
      for (const k of [LM.L_HIP, LM.R_HIP, LM.L_KNE, LM.R_KNE, LM.L_SHO, LM.R_SHO, LM.L_WRI, LM.R_WRI])
        m += dist(sims[i].pts[k], sims[i - 1].pts[k]);
      e.push(m / 8 / bodyPx / dt);                              // body-lengths per second
    }
    const sm = smooth(e, 5);
    const peak = Math.max(...sm);
    /* Level is set from the clip's TYPICAL activity, not its max: one bad frame
       (a limb swap, a cut, a spectator crossing by) would otherwise set the bar
       so high that the real movement falls under it. */
    if (peak < 0.25) return null;                               // nothing moving: don't trim
    const lvl = Math.max(0.25, med(sm) * 1.25);
    const hot = sm.map((v, i) => v > lvl ? i : -1).filter(i => i >= 0);
    if (!hot.length) return null;
    /* Only trust the window if it is clearly more active than the rest of the
       clip — uniform landmark jitter has no live/dead contrast and must not trim. */
    const a = hot[0], b = hot.at(-1);
    const meanIn = avg(sm.slice(a, b + 1));
    const outside = [...sm.slice(0, a), ...sm.slice(b + 1)];
    if (outside.length < 3 || meanIn < avg(outside) * 2 + 0.15) return null;
    tA = times[a]; tB = times[b]; how = "motion detected";
  }

  const pre = mode === "pushup" ? 0.6 : 1.2, post = 0.6;
  const from = Math.max(0, tA - pre);
  const to = Math.min(dur, Math.max(tB + post, from + 1.5));
  if (to - from > dur * 0.85) return null;                      // not enough dead time to bother
  return { from, to, how };
}

/* Where does each exercise start and end? The torso answers it: the shoulder-mid →
   hip-mid line points nearly straight up for standing work (jump squats, squats)
   and lies flat for floor work (push-ups). Classify every frame with hysteresis
   (the in-between angles of a walk-out or a drop-to-floor keep the previous
   posture, so transitions don't fragment the clip), then group into runs of at
   least a second. */
function postureSegments(sims) {
  const tilt = smooth(sims.map(s => {
    const sh = mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]), hp = mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]);
    return Math.atan2(Math.abs(sh.x - hp.x), Math.max(1e-6, hp.y - sh.y)) * 180 / Math.PI;
  }), 5);
  const segs = [];
  for (let i = 0; i < sims.length; i++) {
    const p = tilt[i] < 40 ? "upright" : tilt[i] > 60 ? "floor" : segs.length ? segs.at(-1).pose : "upright";
    if (!segs.length || segs.at(-1).pose !== p) segs.push({ pose: p, t0: sims[i].t, t1: sims[i].t });
    else segs.at(-1).t1 = sims[i].t;
  }
  return segs.filter(g => g.t1 - g.t0 >= 1.0);
}

async function sampleVideo(fpsReq, mode, doTrim) {
  const v = srcVideo;
  await new Promise(r => v.readyState >= 1 ? r() : waitEvent(v, "loadedmetadata"));
  const dur = Math.min(v.duration, MAX_CLIP);
  const truncated = Math.max(0, v.duration - MAX_CLIP);
  if (!detectedFps) detectedFps = await probeSourceFps();
  const srcFps = detectedFps;
  const capped = !!srcFps && fpsReq > srcFps * 1.05;

  /* The requested rate becomes a stride over the frames the decoder presents:
     sampling faster than the file's own rate would only run the model twice on
     one frame, so 120 fps on a 30 fps clip means "every frame". */
  const base = srcFps || 30;
  let stride = Math.max(1, Math.round(base / fpsReq));
  let rate = base / stride;
  if (dur * rate > MAX_SAMPLES) { stride = Math.max(1, Math.ceil(dur * base / MAX_SAMPLES)); rate = base / stride; }

  /* Sampling is now one frame at a time, so the time it needs depends on the
     machine, not the clip length: ~20 ms/frame on a GPU, ~150 ms on a CPU. This is
     the anti-hang guard — the 30-minute stall we are eliminating. It is deliberately
     tighter than "worst case ever": if the first 12% of the pass already projects
     past the budget, we stop now and say so, because grinding on is what looks like
     a crash. Lowering the sample rate is the user's lever from there. */
  const budgetMs = Math.min(300000, Math.max(45000, dur * 4000));
  const wall0 = performance.now();
  const all = await collectSamples({ stride, from: 0, to: dur, label: "Tracking pose…", budgetMs });
  /* Wall time of the landmarking pass itself, kept for the exported record
     (workbook TODO[ENG-04]): processing time per device class is only publishable
     if every trial writes it down while it is being measured. */
  const trackMs = Math.round(performance.now() - wall0);
  if (cancelRequested) return [];

  /* One forward playthrough gives us both the frames and the map of where the rep
     is, so dead time is cut by choosing which frames to score — no second pass and
     no second trip through the decoder. The pre-roll and tail the window keeps are
     what the floor line and standing baseline are calibrated from. */
  /* EXERCISE SEGMENTATION first: if the clip contains BOTH standing work and
     floor work, the tab's own posture survives and the other exercise is cut
     away with its skipped time reported. Without this, the push-up tail of a
     "jump squat then push-ups" clip is measured as if it were jump squats —
     the walk-out reads as activity, the drop-to-floor feet read as a huge
     fake flight — which is exactly why a whole-video grade came out lower
     than the cut video's. Analysis now STOPS where the exercise stops. */
  let out = all, trim = null, seg = null;
  if (mode !== "burpee" && all.length > 20 && !budgetHit) {
    const segs = postureSegments(all);
    const want = mode === "pushup" ? "floor" : "upright";
    const match = segs.filter(g => g.pose === want);
    const other = segs.filter(g => g.pose !== want);
    if (match.length && other.length) {
      const best = match.reduce((x, y) => y.t1 - y.t0 > x.t1 - x.t0 ? y : x);   // the biggest set of THIS exercise
      const t0 = Math.max(0, best.t0 - (mode === "pushup" ? 0.6 : 1.2));
      const t1 = Math.min(dur, best.t1 + 0.6);
      const kept = all.filter(s => s.t >= t0 && s.t <= t1);
      if (kept.length > 15) {
        out = kept;
        seg = { from: t0, to: t1, kind: want, skipped: +other.reduce((t, g) => t + (g.t1 - g.t0), 0).toFixed(1) };
      }
    }
  }
  if (doTrim && dur > 4 && out.length > 8 && !budgetHit) {
    const w = findWindow(out, mode, out.length ? out.at(-1).t : dur);
    if (w) {
      const kept = out.filter(s => s.t >= w.from && s.t <= w.to);
      if (kept.length > 8) {
        const spanBefore = out.at(-1).t - out[0].t;
        out = kept;
        trim = { from: w.from, to: w.to, trimmed: spanBefore - (w.to - w.from), how: w.how, rate };
        if (seg) trim.skippedOther = seg;                       // both cuts disclosed together
      }
    }
  }

  const realFps = out.length > 1 ? (out.length - 1) / (out.at(-1).t - out[0].t) : 0;
  samplesInfo = {
    requested: fpsReq, source: srcFps, capped, budgetHit, truncated,
    effective: realFps ? Math.round(realFps) : 0,
    frames: out.length, scanned: all.length, trim, seg,
    /* Where the landmarking pass actually got to, in clip seconds, against where it was
       asked to go. Auto-trimming a clip later is a disclosed choice; a pass that never
       reached the end of the clip is a hole in the measurement, and a report that does not
       say so can read as a verdict on a whole set when it describes the first two seconds. */
    passFrom: all.length ? all[0].t : 0, passTo: all.length ? all.at(-1).t : 0, passTarget: dur,
    budgetMs,
    trackMs,   // wall seconds the landmarking pass took on THIS machine — travels into the session CSV (ENG-04)
  };
  return out;
}

/* Did the pose pass cover the clip, or stop part-way? Null when it got to the end —
   including a clip that was later auto-trimmed, which is a disclosed cut, not a hole. */
function passCoverage() {
  const si = samplesInfo;
  if (!si || !Number.isFinite(si.passTarget) || !si.scanned) return null;
  const reached = Math.max(0, si.passTo - si.passFrom);
  if (reached >= si.passTarget * 0.9) return null;
  return {
    reached, target: si.passTarget, scanned: si.scanned,
    hardStop: !!si.budgetHit, frac: si.passTarget > 0 ? reached / si.passTarget : 0
  };
}

const trimMetrics = () => {
  const rows = [];
  const cov = passCoverage();
  if (cov) rows.push([
    "Analysis window", `the pass reached ${cov.reached.toFixed(2)} s of ${cov.target.toFixed(1)} s`,
    (cov.hardStop
      ? `the pose pass stopped at its own time limit after ${cov.scanned} frames — a guard against a hang, not a judgement on the clip `
      : `the pass landed ${cov.scanned} frames and the decoder stopped delivering the rest `) +
    `· EVERYTHING BELOW DESCRIBES THAT PART ONLY. Lower the Sample rate (15 fps covers a long clip on any machine) or record a shorter set, then run it again.`
  ]);
  if (samplesInfo?.seg) {
    const s = samplesInfo.seg;
    rows.push(["Exercise segment", `${s.from.toFixed(1)}–${s.to.toFixed(1)} s`,
      `kept the ${s.kind === "upright" ? "standing" : "floor"} work · skipped ${s.skipped} s of ${s.kind === "upright" ? "floor" : "standing"} exercise — analysis stopped where this exercise ends`]);
  }
  if (samplesInfo?.trim) rows.push([
    "Clip window", `${samplesInfo.trim.from.toFixed(2)}–${samplesInfo.trim.to.toFixed(2)} s`,
    `cut ${samplesInfo.trim.trimmed.toFixed(1)} s of dead time · ${samplesInfo.trim.how} · analyzed at ${samplesInfo.trim.rate.toFixed(0)} fps`
  ]);
  return rows;
};

function toPixels(lm, v) {
  return lm.map(p => ({ x: p.x * v.videoWidth, y: p.y * v.videoHeight, v: p.visibility ?? 1 }));
}

/* =========================================================
   GEOMETRY HELPERS
========================================================= */
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, v: Math.min(a.v, b.v) });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/* The lowest visible point of either foot. This matters more than it looks: the
   ankle is a poor floor proxy, because driving up onto the toes lifts the ankle
   roughly 10 cm while the foot is still planted. Timing flight from the ankle then
   starts takeoff early and ends landing late — a real clip measured a 1611 ms
   "flight" for a body that only rose about half a metre, which no jump can do.
   The heel and the toes are what actually leave the ground last and land first. */
const FOOT_PTS = [LM.L_ANK, LM.R_ANK, LM.L_HEE, LM.R_HEE, LM.L_FOO, LM.R_FOO];
function footLowY(pts) {
  let y = -Infinity;
  for (const i of FOOT_PTS) {
    const p = pts[i];
    if (p && p.v > 0.5 && p.y > y) y = p.y;
  }
  return Number.isFinite(y) ? y : Math.max(pts[LM.L_ANK].y, pts[LM.R_ANK].y);
}
function ang(a, b, c) { // angle at vertex b, degrees
  const v1x = a.x - b.x, v1y = a.y - b.y, v2x = c.x - b.x, v2y = c.y - b.y;
  const d = (v1x * v2x + v1y * v2y) / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) + 1e-9);
  return Math.acos(Math.min(1, Math.max(-1, d))) * 180 / Math.PI;
}
const avg = a => a.reduce((s, x) => s + x, 0) / (a.length || 1);
const med = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1] ?? 0; };
function smooth(a, w = 5) {
  const h = w >> 1, out = [];
  for (let i = 0; i < a.length; i++) {
    let s = 0, n = 0;
    for (let j = i - h; j <= i + h; j++) if (a[j] !== undefined) { s += a[j]; n++; }
    out.push(s / n);
  }
  return out;
}
function perFrame(samples, fn) { return samples.map(s => fn(s.pts)); }

/* body scale: pixels-per-meter from user's real height */
function bodyScale(samples, heightCm) {
  const px = samples.map(s => {
    const ankleMid = mid(s.pts[LM.L_ANK], s.pts[LM.R_ANK]);
    const shMid = mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]);
    return dist(s.pts[LM.NOSE], shMid) + dist(shMid, ankleMid);
  });
  const bodyPx = med(px.filter(p => p > 10)) || 1;
  return bodyPx / (heightCm / 100); // px per meter
}

/* =========================================================
   RECORDING-QUALITY GATE (workbook Task 3)
   Runs BEFORE anything is scored. It blocks only clips that cannot
   be measured at all — every blocker carries a concrete retake
   instruction. Everything else degrades to warnings, and every
   measurement that becomes unavailable gets its reason recorded,
   so an unsupported number never appears silently.
========================================================= */
function qualityGate(samples, cfg, mode) {
  const n = samples.length;
  const blockers = [], warns = [], unavailable = [];
  const ppm = bodyScale(samples, cfg.heightCm);
  const vis = i => med(samples.map(s => s.pts[i]?.v ?? 1));
  const shoW = med(samples.map(s => dist(s.pts[LM.L_SHO], s.pts[LM.R_SHO])));
  /* Subject size uses the EXTENDED posture, not the median: the shoulder→ankle
     span folds with a deep squat, a plank, or a tucked jump, and judging frame
     fill from a folded frame would tell an athlete who fills the screen to move
     the camera closer. The upper quartile of the span is the straightest pose
     the clip contains — that is the number the framing advice should use. */
  const spanPx = samples.map(s => dist(mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]), mid(s.pts[LM.L_ANK], s.pts[LM.R_ANK])) + 1).sort((a, b) => a - b);
  const bodyPx = spanPx[Math.min(spanPx.length - 1, Math.floor(spanPx.length * 0.75))];

  /* ---- 1. required joints, named, with reasons ----
     Bilateral joints are judged by the BETTER side: from a true side view the
     far arm and far leg are behind the body, and the model honestly reports
     them as hard to see. Demanding BOTH sides visible would flag every correct
     side-view filming as bad data — the measurements read the visible side,
     so that is the side that counts. */
  const req = mode === "pushup"
    ? { shoulders: [LM.L_SHO, LM.R_SHO], elbows: [LM.L_ELB, LM.R_ELB], hands: [LM.L_WRI, LM.R_WRI], hips: [LM.L_HIP, LM.R_HIP] }
    : mode === "burpee"
    ? { shoulders: [LM.L_SHO, LM.R_SHO], elbows: [LM.L_ELB, LM.R_ELB], wrists: [LM.L_WRI, LM.R_WRI],
        hips: [LM.L_HIP, LM.R_HIP], knees: [LM.L_KNE, LM.R_KNE], ankles: [LM.L_ANK, LM.R_ANK] }   // both halves of the chain
    : { head: [LM.NOSE], shoulders: [LM.L_SHO, LM.R_SHO], hips: [LM.L_HIP, LM.R_HIP], knees: [LM.L_KNE, LM.R_KNE],
        ankles: [LM.L_ANK, LM.R_ANK], wrists: [LM.L_WRI, LM.R_WRI] };
  for (const [name, ids] of Object.entries(req)) {
    const v = ids.length === 1 ? vis(ids[0])
      : med(samples.map(s => Math.max(s.pts[ids[0]]?.v ?? 0, s.pts[ids[1]]?.v ?? 0)));   // better of the two sides
    if (v < 0.25) {
      const msg = `${name} were only ${(v * 100).toFixed(0)}% visible on even the clear side`;
      if (mode === "pushup" && (name === "hands" || name === "elbows"))
        blockers.push(`Cannot measure: ${msg} — push-up reps and depth are read from the arms. Retake: film from the side at floor height so both arms and the whole body stay in frame.`);
      else unavailable.push(`${msg} — anything measured across them is excluded`);
    } else if (v < 0.55) unavailable.push(`${name} only ${(v * 100).toFixed(0)}% visible — their readings are low-confidence`);
  }

  /* ---- 2. camera view: detect it and compare with what the profile says ---- */
  let viewDetected = null;
  if (mode !== "pushup") {
    // Front view shows shoulders side by side (~0.25–0.35 body-spans apart);
    // side view stacks them (< ~0.15). Ambiguity in between is stated, not guessed.
    const ratio = shoW / (bodyPx + 1);
    viewDetected = Math.min(vis(LM.L_SHO), vis(LM.R_SHO)) > 0.5 ? (ratio > 0.2 ? "front" : ratio < 0.11 ? "side" : "ambiguous") : "ambiguous";
    if (viewDetected === "ambiguous")
      warns.push("Camera view is ambiguous — the shoulders read neither clearly side-by-side nor stacked, so the clip sits between front and side. Trunk-lean and depth readings assume your selected view; film straight-on or straight-from-the-side if unsure.");
    else if (viewDetected !== cfg.view)
      warns.push(`Your profile says “${cfg.view}” view but the clip reads as ${viewDetected}. Angles like trunk lean and squat depth are only valid from a true side view — ${viewDetected === "front" ? "either re-film from the side, or expect view-dependent metrics to be flagged." : "check the camera position or update the profile."}`);
  } else {
    const upright = med(samples.map(s => Math.abs(mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]).y - mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]).y) / ppm));
    /* "The body never lies down" is a claim about the frames that were landmarked. If the
       pose pass stopped a couple of seconds in, the plank may well be later in the file, so
       the blocker says how far the pass actually got instead of pronouncing on the clip. */
    const cov = passCoverage();
    const covTail = cov ? ` What was read here covers only the first ${cov.reached.toFixed(1)} s of the ${cov.target.toFixed(1)} s this run was asked to look at, so the floor work may well be further in — lower the Sample rate and try again before re-filming.` : "";
    if (upright > 0.35)
      blockers.push(`Cannot measure: no horizontal (plank) position appears in this clip — the body stays upright, so it does not contain a push-up set. Retake: start recording once you are already on the floor, camera at floor height from the side, whole body in frame.${covTail}`);
  }
  if (mode === "burpee") {
    const loYg = samples.map(s => footLowY(s.pts));
    const loG = [...loYg].sort((a, b) => a - b);
    /* the SAME 80th-percentile floor line the analyzer scores against — a warning that
       "the feet never left the floor" must not be judging against a different floor
       than the one the report says it timed the jump from */
    const maxClear = Math.max(...loYg.map(y => (loG[Math.floor(0.8 * (loG.length - 1))] - y) / ppm));
    const floorFrac = samples.map(s => {
      const sh = mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]), hp = mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]);
      return Math.atan2(Math.abs(sh.x - hp.x), Math.max(1e-6, hp.y - sh.y)) * 180 / Math.PI > 60;
    }).filter(Boolean).length / n;
    if (floorFrac < 0.02 && maxClear < 0.02)
      blockers.push("Cannot measure: no burpee chain appears in this clip — there is neither a floor (plank) position nor a feet-off-floor jump. Retake: camera at mid height from the side, whole body in frame, perform full burpees (push-up → feet recover → jump).");
    if (floorFrac < 0.02) warns.push("No floor (plank) position was seen — the push-up half of the chain cannot be graded from this clip.");
    if (maxClear < 0.02) warns.push("The feet never left the floor — the jump half of the chain cannot be graded from this clip.");
  }

  /* ---- 3. stable framing: zoom, pan, drifting subject ----
     This measures the apparent length of BONES — upper arm, thigh, head-neck —
     because bones do not change length with the pose. The previous version
     measured the shoulder→ankle straight line, which folds with the movement:
     a deep squat, a tucked jump, or a burpee legitimately shortens that line
     by half, and a locked-off camera was being accused of a 58% zoom. Only a
     zoom, a crop, or a real change in subject-to-camera distance changes how
     long an arm looks. If too few frames show clear limb segments, the check
     says it cannot verify — it does not guess. */
  const boneScale = s => {
    const p = s.pts, segs = [];
    const seg = (i, j) => { if ((p[i]?.v ?? 1) > 0.5 && (p[j]?.v ?? 1) > 0.5) segs.push(dist(p[i], p[j])); };
    seg(LM.L_SHO, LM.L_ELB); seg(LM.R_SHO, LM.R_ELB);
    seg(LM.L_HIP, LM.L_KNE); seg(LM.R_HIP, LM.R_KNE);
    seg(LM.L_ELB, LM.L_WRI); seg(LM.R_ELB, LM.R_WRI);
    return segs.length >= 2 ? med(segs) : NaN;
  };
  const win = Math.max(3, Math.floor(n / 5));
  const scales = [];
  for (let a = 0; a + win <= n; a += win) {
    const f = samples.slice(a, a + win).map(boneScale).filter(Number.isFinite);
    if (f.length >= Math.max(2, Math.floor(win / 3))) scales.push(med(f));
  }
  if (scales.length >= 2) {
    const zoom = Math.max(...scales) / Math.min(...scales);
    if (zoom > 1.25)
      warns.push(`The apparent length of the arm and thigh bones changes ${((zoom - 1) * 100).toFixed(0)}% across the clip — that is a zoom, a crop, or the athlete genuinely moving closer to or farther from the lens (bone length cannot fold with the pose, unlike body span). The pixel scale is not constant, so absolute distances (heights, depths, cm/in) are unreliable from this clip.`);
  } else unavailable.push("Framing stability could not be verified — too few frames show clearly visible limb segments");
  const shX = samples.map(s => mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]).x);
  if (Math.abs(med(shX.slice(-win)) - med(shX.slice(0, win))) > 0.6 * bodyPx)
    warns.push("The athlete crossed more than half a body-length in frame — camera pan or drifting subject. Lock the camera off and keep the athlete centered.");

  /* ---- 3b. the subject stays INSIDE the frame — the "jumped out of shot" check.
     When a body leaves the shot, the model keeps guessing: key-joint visibility
     collapses and landmarks pin against the frame edge. That signature is
     measured, the lost time ranges are named, and if the scored event (the jump,
     the push-up bottom) falls inside the lost stretch, the clip is BLOCKED with
     the exact retake instruction — the money moment is the missing piece, so no
     number is invented over the gap. */
  const vw = srcVideo.videoWidth || 0, vh = srcVideo.videoHeight || 0;
  if (vw && vh) {
    const KEY = [LM.NOSE, LM.L_SHO, LM.R_SHO, LM.L_HIP, LM.R_HIP, LM.L_ANK, LM.R_ANK];
    const visKey = samples.map(s => avg(KEY.map(j => s.pts[j]?.v ?? 0)));
    const base = med(visKey);
    if (base > 0.5) {                                            // globally poor visibility is section 1's job
      const pin = s => KEY.filter(j => { const p = s.pts[j]; return p && (p.x <= vw * 0.015 || p.x >= vw * 0.985 || p.y <= vh * 0.015 || p.y >= vh * 0.985); }).length;
      const bad = samples.map((s, i) => visKey[i] < Math.min(0.5, base * 0.55) || pin(s) >= 3);
      const runs = [];
      bad.forEach((b, i) => {
        if (!b) return;
        if (runs.length && i - runs.at(-1).b <= 2) runs.at(-1).b = i;
        else runs.push({ a: i, b: i });
      });
      const dt = n > 1 ? (samples.at(-1).t - samples[0].t) / (n - 1) : 1 / 30;
      const lost = runs.filter(r => (r.b - r.a + 1) * dt >= 0.12);   // ≥ ~0.12 s of subject-out-of-frame
      const lostFrac = lost.reduce((f, r) => f + (r.b - r.a + 1), 0) / n;
      const when = lost.map(r => `${samples[r.a].t.toFixed(1)}–${samples[r.b].t.toFixed(1)} s`).join(", ");
      /* is the scored event inside the lost stretch? */
      const loY3 = samples.map(s => footLowY(s.pts));
      const fl3 = med(loY3);
      const inLost = i => lost.some(r => i >= r.a && i <= r.b);
      let evt = [], evtName = "";
      if (mode === "pushup") {
        evt = samples.map((s, i) => ((ang(s.pts[LM.L_SHO], s.pts[LM.L_ELB], s.pts[LM.L_WRI]) + ang(s.pts[LM.R_SHO], s.pts[LM.R_ELB], s.pts[LM.R_WRI])) / 2 < 100 ? i : -1)).filter(i => i >= 0);
        evtName = "the bottom of the push-ups";
      } else {
        evt = samples.map((s, i) => (fl3 - footLowY(s.pts)) / ppm > 0.05 ? i : -1).filter(i => i >= 0);
        evtName = mode === "burpee" ? "the jumps and floor phases" : "the jump itself";
      }
      const evtLost = evt.length ? evt.filter(inLost).length / evt.length : 0;
      const retake = " Retake: frame so the WHOLE body stays inside the shot at the highest point of the jump — leave a hand's width of empty space above the head; move the camera back rather than zooming, side-on at hip height.";
      if (evt.length && evtLost > 0.4)
        blockers.push(`Cannot measure: the athlete left the camera frame at ${when} — and ${Math.round(evtLost * 100)}% of ${evtName} happened inside that gap. The part that was lost is the part that gets scored, so no height is invented over it.${retake}`);
      else if (lostFrac > 0.2)
        blockers.push(`Cannot measure: the athlete was out of frame for ${Math.round(lostFrac * 100)}% of the clip (${when}).${retake}`);
      else if (lost.length)
        warns.push(`The athlete partly left the frame at ${when} — measurements from those moments are unreliable. Keep a hand's width of space above the head when framing the retest.`);
    }
  }

  /* ---- 4. complete repetition actually recorded ---- */
  if (mode !== "pushup" && mode !== "burpee") {
    const loYs = samples.map(s => footLowY(s.pts));
    const fl = med(loYs);
    const tail = samples.slice(Math.floor(n * 0.9));
    if (tail.length && Math.max(...tail.map(s => footLowY(s.pts))) < fl - 0.05 * ppm)
      warns.push("The clip ends while the feet are still off the floor — the landing was not recorded, so flight time may be cut short. Record about half a second past the landing next time.");
  } else {
    const el = samples.map(s => (ang(s.pts[LM.L_SHO], s.pts[LM.L_ELB], s.pts[LM.L_WRI]) + ang(s.pts[LM.R_SHO], s.pts[LM.R_ELB], s.pts[LM.R_WRI])) / 2);
    if (Math.min(...el) > 120)
      warns.push("The elbows never read below ~120° — no full lowering is visible, so reps will be rejected. Lower until the chest is a fist off the floor for the retest.");
  }

  /* ---- 5. subject large enough for usable landmarks ---- */
  if (srcVideo.videoHeight && bodyPx / srcVideo.videoHeight < 0.12)
    warns.push(`The athlete fills only ${((bodyPx / srcVideo.videoHeight) * 100).toFixed(0)}% of the frame height — landmark precision is coarse at this distance. Move the camera closer (or crop in) for the retest.`);

  return { blockers, warns, unavailable, view: viewDetected };
}

/* =========================================================
   JUMP SQUAT / GAME FOOTAGE ANALYSIS
========================================================= */
const SPORT_BENCH = {
  general:      { elite: 75, comp: 62 },
  basketball:   { elite: 85, comp: 70 },
  volleyball:   { elite: 85, comp: 68 },
  soccer:       { elite: 72, comp: 58 },
  running:      { elite: 65, comp: 52 },
  weightlifting:{ elite: 80, comp: 65 }
};

/* Workbook Task 1 — ONE shared sub-frame event timer. Takeoff/landing (and any
   threshold crossing of a sampled trace) are interpolated between frames with the
   same linear model everywhere that times an event, so the same clip cannot yield
   different event times in two modes because one rounded to frames. `trace` is a
   per-sample series; the edge being timed lies between samples a and b. */
function subFrameEdge(samples, trace, a, b, level) {
  const ta = samples[Math.max(0, Math.min(samples.length - 1, a))].t;
  const tb = samples[Math.max(0, Math.min(samples.length - 1, b))].t;
  const d = trace[b] - trace[a];
  if (!Number.isFinite(d) || Math.abs(d) < 1e-6) return tb;
  const f = Math.max(0, Math.min(1, (level - trace[a]) / d));
  return ta + f * (tb - ta);
}

/* ── Workbook Task 1, finished: ONE flight-time model ─────────────────────────
   h = g·t²/8 used to be re-typed in the Jump tab (three copies), the Burpee tab (two
   more, with 9.81 hard-coded) and the graph template — the same shape of bug the
   manuscript reports in the published apps, where the Jump mode and the jump mode of
   Squat disagreed because each kept its own arithmetic and its own constant. One
   constant and one function now, and tests/height.test.mjs fails if a bare
   `9.81 … / 8` reappears anywhere in the file. */
const GRAV = 9.81;                                   // m/s² — the only gravity in the app
/* The line the airborne clock waits for: the lowest visible point of either foot has
   to clear this much of the detected floor line before a frame counts as airborne.
   Scaled to the athlete's own height, so a tall athlete on a small camera is not held
   to a taller requirement. Shared so both tabs time the SAME edge on the same clip. */
const flightThrM = heightCm => Math.max(0.05, 0.045 * (heightCm / 100));
/* Apex height of the centre of mass implied by a flight time, under constant g.
   Returns null for a missing or non-positive flight, so "not measured" can never turn
   into a zero-height jump in somebody's history. */
function flightHeightM(tFlightSec) {
  return Number.isFinite(tFlightSec) && tFlightSec > 0 ? GRAV * tFlightSec * tFlightSec / 8 : null;
}
/* What the clearance line costs — and, since v0.9.20 on the Jump tab, pays back.
   The airborne clock starts when the feet cross a line c above the floor and stops when
   they fall back through it. If the feet leave and land at the floor line and travel
   rigidly with the body, the foot's height above the floor is a parabola that reads
   exactly c at both crossings of the detected window, so the detected duration obeys
   t_d = √(T² − 8c/g). Inverting it — the closed form the verification workbook
   reproduces line by line — gives
       T = √(t_d² + 8c/g)      and      h = g·T²/8 = g·t_d²/8 + c
   The uncorrected height is low by EXACTLY the clearance: no jump-height term, no
   frame-rate term. That exactness is why the Jump tab now APPLIES the correction rather
   than only reporting it. The old release-notes reason against applying it ("a model
   estimate could damage the session history") is what RULES_VERSION exists for: scores
   stamped rules-0.9.5 stay comparable to each other and simply do not mix with
   rules-0.9.6.
   Assumptions, printed in the report row too: SYMMETRIC CROSSING (the foot leaves and
   lands at the same height — a forefoot landing with the heel low shrinks the true gap)
   and a RIGID FOOT (a foot that flexes after toe-off shrinks it too). Both miss the same
   way: after the correction any residue is a slight OVERSHOOT, and the Height A/B
   hip-rise cross-check is the guard that catches a clip where the residue is not small.
   Because the corrected height is the better estimate of the centre's rise, it is also
   the figure the A/B check now compares against the measured hip rise — comparing a
   deliberately-low number to a true one was never the fair test.
   ── The deliberate exception, stated so it is not mistaken for an oversight ──
   The BURPEE tab still only REPORTS this figure and does not apply it. Not because the
   physics differ — the threshold and the height function are the same code — but because
   two of that tab's calibrations were tuned against the uncorrected number: the
   flight/hip-rise agreement gate that withholds a jump sub-score (v0.9.17), and the inch
   ramp anchors that turn a height into a score (also re-pinned in v0.9.17). Adding a
   clearance to heights those two read would move burpee scores as a side effect of a
   physics fix, which is exactly the kind of unlabelled scoring change this app's rules
   stamp is meant to prevent. Re-deriving the gate tolerance and the ramp anchors is its
   own rules change, done deliberately, not smuggled in here. Consequence, printed in the
   Burpee report as well: a Jump-tab height and a Burpee flight-time height for the same
   athlete are NOT the same ruler until that recalibration lands. */
function correctedFlightSec(tDetSec, clearanceM) {
  if (!(tDetSec > 0)) return null;
  return clearanceM > 0 ? Math.sqrt(tDetSec * tDetSec + 8 * clearanceM / GRAV) : tDetSec;
}
/* The exact height cost of the clearance line under the model above: one clearance,
   independent of the flight time. Null when either input is missing — a bias figure is
   never a confident zero for a flight that was not measured. */
function clearanceBiasM(thrM, tFlightSec) {
  if (!(thrM > 0) || !(tFlightSec > 0)) return null;
  return thrM;
}


function analyzeJump(samples, cfg) {
  const n = samples.length;
  if (n < 15) throw "Not enough pose data — use a clip where the full body is visible for at least ~1 s.";
  const ppm = bodyScale(samples, cfg.heightCm);
  const g = GRAV;                                     // one constant for the whole app

  /* Floor line and standing baseline come from the QUIET frames (feet on the
     floor), not from a fixed opening slice — the window we analyze is now
     auto-trimmed to the rep, so the first 25% isn't guaranteed to be standing. */
  const loYs = samples.map(s => footLowY(s.pts));
  const quiet = loYs.map((y, i) => Math.abs(y - med(loYs)) < 0.06 * ppm ? i : -1).filter(i => i >= 0);
  const stand = quiet.length >= 5 ? quiet
    : Array.from({ length: Math.max(5, Math.floor(n * 0.25)) }, (_, i) => i);
  const floorY = med(stand.map(i => loYs[i]));
  const hipHm = samples.map(s => (floorY - mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]).y) / ppm);
  const hip = smooth(hipHm, 5);
  const base = med(stand.map(i => hip[i]));

  /* feet-off-floor signal: whole foot, not the ankle */
  const footUp = samples.map(s => (floorY - footLowY(s.pts)) / ppm);

  // apex of hip
  let apex = 0; hip.forEach((h, i) => { if (h > hip[apex]) apex = i; });
  if (apex < 3 || apex > n - 4) throw "Couldn't find a clear jump — start the clip with the athlete standing, then perform the jump squat.";

  // flight window around apex (both feet off floor). Takeoff and landing are
  // interpolated BETWEEN frames, so flight time is not limited to whole frames.
  const thr = flightThrM(cfg.heightCm);               // one threshold formula, shared with the burpee tab
  let i0 = apex, i1 = apex;
  while (i0 > 0 && footUp[i0] > thr) i0--;
  while (i1 < n - 1 && footUp[i1] > thr) i1++;
  // Task 1: the shared sub-frame timer — identical math in every mode that times events
  let tTakeoff = subFrameEdge(samples, footUp, i0, i0 + 1, thr);
  let tLand = subFrameEdge(samples, footUp, i1 - 1 < i0 ? i0 : i1 - 1, i1, thr);
  /* slow-mo files are time-stretched: kT = real seconds per file second */
  const kT = cfg.timeScale || 1;
  let tFlight = Math.max(0, tLand - tTakeoff) * kT;
  /* Is the flight reading trustworthy? A threshold on foot height is not enough on
     its own: while walking, the feet clear 8 cm on every step, so the "airborne" run
     can cover most of the clip — a real clip reported 1683 ms and then 7814 ms of
     "flight" for a body that rose about half a metre. Flight time implies a height
     (h = g·t²/8) that has to agree with how far the hips actually went. When the two
     disagree, flight time is the liar — and since it drives height, velocity, power
     and the explosiveness score, it must be rejected, not merely reported.
     Also: at 3 fps a 0.3 s flight is one frame, so a low frame rate cannot time it. */
  const hipRise = Math.max(0, hip[apex] - base);
  const fpsEff = samples.length > 1 ? (samples.length - 1) / (samples.at(-1).t - samples[0].t) : 0;
  const airborneFrac = footUp.filter(h => h > thr).length / n;
  let hDet = flightHeightM(tFlight) ?? 0;                                     // the DETECTED flight above the line, uncorrected
  let hFromFlight = flightHeightM(correctedFlightSec(tFlight, thr)) ?? hDet;  // + the closed-form clearance ends
  /* The A/B cross-check compares the CORRECTED height to the measured hip rise: both
     now estimate the centre's rise, which is the fair test the guard was for. */
  const agrees = hipRise > 0.02 && hFromFlight > hipRise * 0.45 && hFromFlight < hipRise * 2.2;
  /* ── Athlete-confirmed frames (Review-the-frames panel) ───────────────────
     Broadcast and gym footage defeats the foot-height detector: strides,
     occlusion and a camera that zooms or pans bury the signal. A human who
     scrubbed the frames cannot be fooled that way, so a confirmed takeoff and
     first landing contact OUTRANK the detected ones. A height from a confirmed
     flight time needs no pixel scale at all — a shaky zoom camera cannot
     inflate it. The confirmed timestamps flow into every number, graph, clip
     export and PDF, because ev and the metrics below are built from them.
     Times are file seconds; kT converts as always. */
  let manualConfirm = false, plantT = null;
  if (cfg.manual && Number.isFinite(cfg.manual.takeoffT) && Number.isFinite(cfg.manual.landT) && cfg.manual.landT > cfg.manual.takeoffT + 0.02) {
    manualConfirm = true;
    tTakeoff = cfg.manual.takeoffT; tLand = cfg.manual.landT;
    if (Number.isFinite(cfg.manual.plantT) && cfg.manual.plantT < tTakeoff) plantT = cfg.manual.plantT;
    i0 = 0; i1 = n - 1;
    samples.forEach((s, k) => { if (s.t <= tTakeoff) i0 = k; if (s.t < tLand) i1 = k; });
    let a2 = i0; for (let k = i0; k <= i1; k++) if (hip[k] > hip[a2]) a2 = k;
    apex = a2;
    tFlight = Math.max(0, tLand - tTakeoff) * kT;
    hFromFlight = hDet;   // a human marked the contact frames - there is no clearance line to correct for
  }
  /* A confirmed flight skips the hip-rise cross-check (a human verified the
     feet left the floor) but keeps the plausibility guards — an unconverted
     slow-motion file still cannot pass as a two-second flight. */
  const flightValid = manualConfirm
    ? (tFlight >= 0.10 && tFlight <= 1.2 && fpsEff >= 8)
    : (tFlight >= 0.10 && tFlight <= 1.2 && fpsEff >= 12 && agrees);
    let jumpH, method, tFlightTrue = null;
  if (flightValid) {
    /* The graded flight is the detected one plus the closed-form clearance ends - except
       on athlete-confirmed times, where the human read the contacts directly. */
    tFlightTrue = manualConfirm ? tFlight : (correctedFlightSec(tFlight, thr) ?? tFlight);
    jumpH = flightHeightM(tFlightTrue) ?? 0;
    method = manualConfirm ? "flight time (athlete-confirmed takeoff & landing)" : "flight time (sub-frame, clearance-corrected)";
  }
  else { /* Fallback: how far the hips rose above the STANDING baseline. Measuring from
            the crouch bottom instead adds the whole countermovement depth to the
            "jump height" — a real clip reported 43.8 in when the hips only rose 21 in
            above standing. Approximate by nature: without flight we cannot know the
            feet actually left the floor. */
    jumpH = hipRise; method = "hip displacement (approx.)"; }
  const jumpCm = jumpH * 100;

  // crouch (deepest hip before apex)
  let crouch = 0; hip.forEach((h, i) => { if (i <= apex && h < hip[crouch]) crouch = i; });
  const depthCm = (base - hip[crouch]) * 100;
  const parallaxOK = depthCm > 8;

  const at = i => samples[Math.max(0, Math.min(n - 1, i))].pts;
  const cP = at(crouch), tP = at(Math.max(0, i0 - 1)), aP = at(apex);
  /* landing absorption + how visible the takeoff/landing frames even were —
     game footage often crops exactly the phase a cue would be about, and a
     cue about an unseen phase must say OUT OF VIEW instead of guessing. */
  const lP = at(Math.min(n - 1, i1 + 1));
  /* v0.9.21: per-side knee flexion and the left-right difference. Reported, never scored -
     the revamp plan’s boundary: landing screening on 2-D video is exploratory measurement.
     Two honesty rules ride on these numbers. (1) A side is read only when THAT side’s
     landmarks were visible; the old gate checked only the LEFT leg’s visibility, so a clip
     where only the right leg was visible printed a confident verdict about an invisible
     average - fixed here, and pinned by a test that fails if it returns. (2) The L-R
     difference prints only in a clear frontal view: from the side the two knees overlap in
     projection, so any difference the camera reports there is an artifact of the view, not
     of the athlete - frontal-plane measures being the weakest evidence tier that markerless
     2-D video produces at all (the same ordering the paper’s trust tiers rest on). */
  const landKneeL = ang(lP[LM.L_ANK], lP[LM.L_KNE], lP[LM.L_HIP]);
  const landKneeR = ang(lP[LM.R_ANK], lP[LM.R_KNE], lP[LM.R_HIP]);
  const landKnee = avg([landKneeL, landKneeR]);
  const landVisL = Math.min(lP[LM.L_KNE].v ?? 1, lP[LM.L_ANK].v ?? 1, lP[LM.L_HIP].v ?? 1);
  const landVisR = Math.min(lP[LM.R_KNE].v ?? 1, lP[LM.R_ANK].v ?? 1, lP[LM.R_HIP].v ?? 1);
  const landVis = Math.min(landVisL, landVisR);
  const landView = cfg.viewDetected && cfg.viewDetected !== "ambiguous" ? cfg.viewDetected : (cfg.view || "side");
  const landLRok = landView === "front" && landVisL >= 0.5 && landVisR >= 0.5;
  const landAsymDeg = landLRok ? Math.abs(landKneeL - landKneeR) : null;
  const takeoffVis = Math.min(tP[LM.L_KNE].v ?? 1, tP[LM.L_ANK].v ?? 1, tP[LM.L_HIP].v ?? 1);
  const kneeL = ang(cP[LM.L_ANK], cP[LM.L_KNE], cP[LM.L_HIP]);
  const kneeR = ang(cP[LM.R_ANK], cP[LM.R_KNE], cP[LM.R_HIP]);
  const knee = avg([kneeL, kneeR]);
  const hipAng = ang(cP[LM.L_SHO], cP[LM.L_HIP], cP[LM.L_KNE]);
  const stanceCm = Math.abs(cP[LM.L_ANK].x - cP[LM.R_ANK].x) / ppm * 100;
  const shW = dist(cP[LM.L_SHO], cP[LM.R_SHO]) / ppm * 100;

  // trunk lean & head at takeoff: shoulder-mid vs hip-mid, off vertical
  const trunkLean = i => {
    const p = at(i), sh = mid(p[LM.L_SHO], p[LM.R_SHO]), hp = mid(p[LM.L_HIP], p[LM.R_HIP]);
    return Math.atan2(sh.x - hp.x, hp.y - sh.y) * 180 / Math.PI;
  };
  const leanTakeoff = trunkLean(Math.max(0, i0 - 1)), leanApex = trunkLean(apex);
  // head tilt: ear-mid vs shoulder-mid off vertical (neutral head = small value)
  const headTilt = (() => {
    const p = aP, e = mid(p[LM.L_EAR], p[LM.R_EAR]), sh = mid(p[LM.L_SHO], p[LM.R_SHO]);
    if (e.v < 0.3) return null;
    return Math.abs(Math.atan2(e.x - sh.x, sh.y - e.y) * 180 / Math.PI);
  })();

  // extension at apex (shoulder-hip-knee and hip-knee-ankle)
  const extHip = ang(aP[LM.L_SHO], aP[LM.L_HIP], aP[LM.L_KNE]);
  const extKnee = ang(aP[LM.L_HIP], aP[LM.L_KNE], aP[LM.L_ANK]);

  // arm drive: wrist vertical travel from crouch→takeoff and symmetry
  const wr0 = at(Math.max(0, crouch - 3)), wr1 = at(Math.max(0, i0 - 1));
  const armL = (wr0[LM.L_WRI].y - wr1[LM.L_WRI].y) / ppm * 100;
  const armR = (wr0[LM.R_WRI].y - wr1[LM.R_WRI].y) / ppm * 100;
  const armSym = 100 - Math.min(100, Math.abs(armL - armR) / Math.max(1, Math.max(armL, armR)) * 100);
  const armOverHead = aP[LM.L_WRI].y < aP[LM.L_SHO].y && aP[LM.R_WRI].y < aP[LM.R_SHO].y;

  // leg symmetry across whole rep: difference in ankle rise
  const ankleRiseL = med(samples.slice(crouch, i1 + 1).map(s => (floorY - s.pts[LM.L_ANK].y) / ppm));
  const ankleRiseR = med(samples.slice(crouch, i1 + 1).map(s => (floorY - s.pts[LM.R_ANK].y) / ppm));
  const legSym = 100 - Math.min(100, Math.abs(ankleRiseL - ankleRiseR) / Math.max(0.05, Math.max(ankleRiseL, ankleRiseR)) * 100);

  /* Physics. Never let an rejected flight time leak into velocity or power —
     they scale with it, so one bad frame search turns into a 36 kW "athlete". */
  const mass = cfg.bodyweightKg + cfg.loadKg;
  const jumpSanity = jumpH > 0 && jumpH < 1.2;             // >1.2 m of CoM rise is not a jump
  const v0 = flightValid && jumpSanity ? g * tFlightTrue / 2 : Math.sqrt(2 * g * Math.max(0, Math.min(jumpH, 1.2)));
  const powerW = mass * g * v0;                  // mean propulsive power estimate
  const wattsPerKg = powerW / cfg.bodyweightKg;
  const rateRPE = jumpCm > 0 ? (cfg.loadKg > 0 ? "loaded" : "bodyweight") : "n/a";

  /* ---------- scoring ---------- */
  const bench = SPORT_BENCH[cfg.sport] || SPORT_BENCH.general;
  const levelExp = { beginner: 30, recreational: 42, advanced: 55, elite: 68 }[cfg.level];
  const loadPenalty = cfg.loadKg > 0 ? Math.min(15, cfg.loadKg / mass * 40) : 0; // loaded jumps are lower — normalize expectation
  const heightScore = clamp01(jumpCm / (levelExp + loadPenalty + 8)) * 100;

  const depthScore = depthCm < 5 ? 10 : ramp(knee, [[50, 68], [62, 84], [80, 98], [95, 100], [110, 99], [122, 80], [132, 48], [146, 28]]);
  const extScore = clamp01(((extHip + extKnee) / 2 - 140) / 35) * 100;
  const trunkScore = ramp(Math.abs(leanTakeoff), [[0, 72], [7, 88], [14, 100], [42, 100], [52, 80], [70, 58]]);
  const headScore = headTilt === null ? null : ramp(headTilt, [[0, 100], [15, 97], [26, 80], [42, 58], [60, 45]]);
  const stanceScore = ramp(Math.abs(stanceCm - shW), [[0, 100], [9, 93], [15, 72], [26, 55], [40, 45]]);

  /* What the camera could not see must not score. These visibility medians decide
     whether the arms and legs were readable enough to judge at all; a landmark
     with no `.v` reported no confidence and is treated as visible. */
  const wristVis = med(samples.map(s => Math.max(s.pts[LM.L_WRI].v ?? 1, s.pts[LM.R_WRI].v ?? 1)));
  const ankleVis = med(samples.map(s => Math.min(s.pts[LM.L_ANK].v ?? 1, s.pts[LM.R_ANK].v ?? 1)));

  const subs = {
    "Explosiveness / jump height": Math.round(heightScore),
    "Squat depth": Math.round(depthScore),
    "Full extension at takeoff": Math.round(extScore),
    /* A feature the clip cannot support becomes n/a with a stated reason (subNotes),
       never a padded number: head unseen scores the trunk alone, and wrists or ankles
       too occluded to read take their sub-score out of the composite entirely. */
    "Trunk & head position": headTilt === null ? Math.round(trunkScore) : Math.round((trunkScore + headScore) / 2),
    "Arm drive & symmetry": wristVis < 0.5 ? null : Math.round((clamp01(Math.max(armL, armR) / 45) * 100 + armSym) / 2),
    "Leg symmetry": ankleVis < 0.5 ? null : Math.round(legSym),
    "Stance width": Math.round(stanceScore)
  };
  const subNotes = {};
  if (headTilt === null) subNotes["Trunk & head position"] = "head not visible in this clip — scored on trunk position alone";
  if (wristVis < 0.5) subNotes["Arm drive & symmetry"] = `wrists only ${(wristVis * 100).toFixed(0)}% visible — arm swing unreadable`;
  if (ankleVis < 0.5) subNotes["Leg symmetry"] = `ankles only ${(ankleVis * 100).toFixed(0)}% visible — leg drive unreadable`;
  const weights = { 0: .28, 1: .15, 2: .15, 3: .12, 4: .12, 5: .12, 6: .06 };
  /* A sub-score that CANNOT be measured in this clip is null, not zero: it is
     dropped from the composite and its weight folded into the sub-scores that
     did measure — "not measured" must neither punish nor silently vanish. */
  function foldScore(s) {
    let sum = 0, wsum = 0, wi = 0;
    for (const k in s) { const w = weights[wi++] ?? .1; if (s[k] != null) { sum += s[k] * w; wsum += w; } }
    return wsum ? sum / wsum : 0;
  }
  let score = foldScore(subs);

  /* ---------- is this measurement trustworthy at all? ───────────────────────
     Without a flight phase the height is hip displacement only, which a zooming
     or panning camera, an athlete stepping toward the lens, or feet cropped by the
     bottom of the frame can inflate freely. A real run reported 43.8 in of jump
     and an "S — Elite" grade while never detecting a flight phase. Angles still
     measure fine, so the mechanics stay reported — but the score must not pretend
     to be a verdict on explosiveness. */
  const riseMax = Math.max(...footUp);
  /* Naming the real reason beats a generic "could not measure". */
  const walking = airborneFrac > 0.45;
  const whyNoFlight = flightValid ? "" : manualConfirm ? (
    tFlight > 1.2 ? `the two frames you confirmed span ${(tFlight * 1000).toFixed(0)} ms, which implies ${showCm(hFromFlight * 100, 0)} of rise — not human: if this is slow-motion footage, set "Clip speed" first and mark the frames again; if it is not slow motion, one of the two marks is on the wrong frame` :
    tFlight < 0.10 ? "the two frames you confirmed are less than 100 ms apart — no jump keeps its feet off the floor that briefly" :
    `only ${fpsEff.toFixed(0)} frames/s reached this clip — too few frames to check the confirmed events against the footage`) :
    fpsEff < 12 ? `only ${fpsEff.toFixed(0)} frames/s reached this clip, and a flight phase needs at least 12 to be timed at all` :
    riseMax <= 0.02 ? "the tracked feet never rose above the floor line at all" :
    riseMax <= thr ? `the feet rose at most ${(riseMax * 100).toFixed(1)} cm, under the ${(thr * 100).toFixed(1)} cm needed to count as airborne` :
    walking ? `${(airborneFrac * 100).toFixed(0)}% of the analyzed frames read as airborne, which is walking, not flying — every step clears the threshold` :
    !agrees ? `the feet read as off the floor for ${(tFlight * 1000).toFixed(0)} ms, which would be a ${showCm(hFromFlight * 100, 0)} jump, but the hips only rose ${showCm(hipRise * 100, 0)} — both cannot be true, so the timing is wrong` :
    "the flight window was implausibly short";
  /* The two causes worth being blunt about, because each has a different fix. */
  const hint = !flightValid && walking ? " Fix: analyze a window that contains the jump itself rather than the walk-up, or turn off the parts where the athlete is strolling." :
    !flightValid && tFlight > 1.2 && kT === 1
      ? ` Fix: if this is slow-motion footage, set "Clip speed" to ${tFlight > 3 ? "\u215b" : "\u00bc"} — until you do, the app times the flight in the file's stretched seconds.` : "";
  const heightTrusted = flightValid || (!walking && hipRise > 0.02 && hipRise <= 0.7);
  const caveat = heightTrusted ? "" :
    `Height could not be measured: no usable flight phase (${whyNoFlight}).` + hint +
    (ankleVis < 0.5 ? ` The ankles were only ${(ankleVis * 100).toFixed(0)}% visible.` : "") +
    ` The ${showIn(jumpCm)} figure is hip displacement only, which camera zoom, camera pan, or the athlete moving toward the lens inflates easily` +
    ` — keep the camera still and framed so the feet stay inside the shot.` +
    ` Angle and symmetry results are still valid; the overall grade is WITHHELD while jump height is unavailable — scrub the takeoff and landing frames in the Review-the-frames panel under the video (or re-shoot with the camera locked off) to recover it.`;
  if (!heightTrusted) {
    /* A capped number still reads as a verdict — "62/C" was once handed out on
       a clip where ZERO flights passed validation. The explosiveness sub-score
       goes n/a, its weight folds into what was actually measured, and the
       composite (rep.score) is withheld entirely: no grade on an unverified
       jump, only the mechanics this clip can genuinely support. */
    subs["Explosiveness / jump height"] = null;
    subNotes["Explosiveness / jump height"] = "no validated flight phase — see the height caveat above the score";
    score = foldScore(subs);
  }

  /* Task 7 — every feet-off-floor run in the clip is listed and judged on its
     own; the best valid flight is what the score above used. Rejected flights
     stay visible with their reason instead of being quietly discarded. */
  const flights = [];
  for (let i = 0; i < n; i++) {
    if (footUp[i] > thr) {
      if (flights.length && i - flights.at(-1).b <= 2) flights.at(-1).b = i;
      else flights.push({ a: i, b: i });
    }
  }
  const jumpReps = flights.map(r => {
    const i0 = r.a, i1 = r.b;
    const tT = subFrameEdge(samples, footUp, i0, i0 + 1, thr), tL = subFrameEdge(samples, footUp, i1 - 1 < i0 ? i0 : i1 - 1, i1, thr);
    const tf = Math.max(0, tL - tT) * kT;
    const hF = flightHeightM(correctedFlightSec(tf, thr)) ?? 0;   // same correction as the scored flight - breakdown and score cannot disagree
    const rise = Math.max(...hip.slice(i0, i1 + 1)) - base;
    const bad = [];
    if (tf < 0.10) bad.push("flight too short to time");
    else if (tf > 1.2) bad.push("flight implausibly long");
    if (fpsEff < 12) bad.push("frame rate too low to time flight");
    if (!(rise > 0.02 && hF > rise * 0.45 && hF < rise * 2.2)) bad.push("flight time and hip rise disagree");
    if (hF >= 1.2) bad.push("implied height not human");
    return { t: tT, scored: i0 <= apex && apex <= i1,
             cells: [`flight ${(tf * 1000).toFixed(0)} ms`, `height ${showIn(hF * 100)}`, `hip rise ${showIn(rise * 100, 1)}`],
             compliant: !bad.length, why: bad.join(", ") };
  });
  /* A confirmed flight counts as a passed rep even where the foot-height
     detector never saw it — and if it detected none, the confirmed window is
     still listed, so the breakdown and the score can never disagree. */
  if (manualConfirm && flightValid) {
    let hit = false;
    for (const x of jumpReps) if (x.t >= tTakeoff - 0.3 && x.t <= tLand) {
      x.scored = true; x.compliant = true; x.why = "athlete-confirmed takeoff & landing"; hit = true;
    }
    if (!hit) jumpReps.push({ t: tTakeoff, scored: true,
      cells: [`flight ${(tFlight * 1000).toFixed(0)} ms`, `height ${showIn(hFromFlight * 100)}`, "athlete-confirmed"],
      compliant: true, why: "athlete-confirmed takeoff & landing" });
  }

  const rep = {
    mode: cfg.sport === "general" ? "Jump squat" : `Jump analysis (${cfg.sport})`,
    score: heightTrusted ? Math.round(score) : null, subs, method, caveat,
    metrics: [
      ...trimMetrics(),
      ["Jump height (scored)", heightTrusted ? showIn(jumpCm) : "Unavailable — review takeoff & landing",
        heightTrusted ? `${showCm(jumpCm)} · via ${method}` : "no validated flight phase — every estimate that needs one (velocity, power, benchmark tier) is withheld until the frames are confirmed in the Review panel"],
      ["Flights detected", String(flights.length),
        `${jumpReps.filter(x => x.compliant).length} passed validation${manualConfirm ? " · athlete-confirmed takeoff & landing used for scoring" : " · the best valid flight was scored"}${flights.length > 1 ? " · others listed in the breakdown" : ""}`],
      /* Task 2 — the two estimates are different quantities; name and show both. */
            ["Height A — flight time", hFromFlight > 0.01 ? showIn(hFromFlight * 100) : "n/a",
        flightValid ? (manualConfirm
          ? `h = g·t²/8 from a ${(tFlight * 1000).toFixed(0)} ms flight whose contact frames you marked — no clearance correction applies to a human-confirmed clock`
          : `h = g·t²/8 from a ${(tFlightTrue * 1000).toFixed(0)} ms flight: ${(tFlight * 1000).toFixed(0)} ms detected above the clearance line + the closed-form ends, sub-frame interpolated @ ${samplesInfo ? samplesInfo.effective : fpsEff.toFixed(0)} fps`)
          : `flight read ${(tFlight * 1000).toFixed(0)} ms but was rejected — ${whyNoFlight}`],
["Height B — hip rise (standing→apex)", showIn(hipRise * 100), "context only — pixel-calibrated approximation, NOT the graded jump height; camera zoom/pan inflates it"],
      ["Height A/B agreement check", (hipRise > 0.02 && hFromFlight > 0.01) ? `${(Math.min(hFromFlight, hipRise) / Math.max(hFromFlight, hipRise) * 100).toFixed(0)}%` : "n/a",
        (hipRise > 0.02 && hFromFlight > 0.01) ? (agrees ? "methods agree — height is consistent" : "DISAGREE — the two estimates differ; scrub takeoff & landing to inspect") : "only one method had usable data"],
            /* Task 1's other half, answered where the height is shown rather than buried in the
         code. The flight clock starts when the feet CLEAR a line above the floor and stops
         when they fall back through it, not at floor contact. Under the rigid-foot model
         the true flight is longer by the closed form T = √(t² + 8c/g), which costs the
         height EXACTLY the clearance — so this tab applies it, prints the uncorrected
         figure beside it, and forbids the correction entirely on athlete-confirmed
         flights, where a human already read the contacts. Scores stamped rules-0.9.5 were
         the uncorrected ones; they do not mix, and the rules stamp says so. The Burpee tab
         is the one place that still reports the figure without applying it, and the row
         there says why. */
      ["Takeoff clearance line", flightValid
        ? (manualConfirm
          ? `${showCm(thr * 100)} above the floor line · correction NOT applied — contact frames were marked by the athlete`
          : `${showCm(thr * 100)} above the floor line · +${showIn(clearanceBiasM(thr, tFlight) * 100, 1)} APPLIED (uncorrected height would be ${showIn(hDet * 100, 1)})`)
        : showCm(thr * 100) + " above the floor line",
        flightValid && !manualConfirm
          ? `the airborne clock waits for the feet to cross this line and stops when they fall back through it; the closed form T = √(t² + 8c/g) puts back about ${Math.round(((tFlightTrue - tFlight) / 2) * 1000)} ms at each end, which under the model costs exactly the clearance — independent of jump height and frame rate — and the graded height above includes it. Model assumptions: the feet leave and land at the floor line and travel rigidly with the body; a forefoot landing or a foot that flexes mid-air makes the true gap smaller, so any residue is a slight OVER-correction, and the Height A/B check is the guard against a clip where it is not.${thr > hDet ? " Here the clearance exceeds the detected height itself — this flight is near the limit of what the method can resolve, so treat its height as soft." : ""}`
          : flightValid ? "a human read the takeoff and landing contacts directly, so the line the automatic clock waits for does not enter this measurement"
            : "no validated flight was timed, so there is nothing to correct — and nothing is corrected automatically"],
["Countermovement depth", showIn(depthCm, 1), `${showCm(depthCm)} · ${parallaxOK ? "clear dip" : "⚠ shallow/no crouch"}`],
      ["Knee angle at bottom", `${knee.toFixed(0)}°`, knee > 130 ? "shallow" : knee >= 80 ? "good" : "deep"],
      ["Trunk lean @ takeoff", `${leanTakeoff.toFixed(0)}°`, ""],
      ["Head tilt @ apex", headTilt === null ? "n/a" : `${headTilt.toFixed(0)}°`, ""],
      ["Extension @ apex (hip/knee)", `${extHip.toFixed(0)}° / ${extKnee.toFixed(0)}°`, ""],
      ["Stance width", showIn(stanceCm, 1), `shoulders ${showIn(shW, 1)}`],
      ["Arm swing travel (L/R)", `${showIn(armL, 1)} / ${showIn(armR, 1)}`, armOverHead ? "full follow-through" : "no overhead follow-through"],
      ...(heightTrusted ? [
        ["Est. takeoff velocity", `${(v0 * 2.23694).toFixed(1)} mph`, `${v0.toFixed(2)} m/s · from ${method}`],
        ["Est. mean power", `${powerW.toFixed(0)} W`, `${wattsPerKg.toFixed(1)} W/kg · ${showLb(cfg.bodyweightKg)} bodyweight`],
      ] : []),   // both SCALE with the flight time — withheld with it when rejected
      ["Leg symmetry", `${legSym.toFixed(0)}%`, ""],
      ["Landing knees (L/R)", landVis >= 0.5 ? `${landKneeL.toFixed(0)}\u00b0 / ${landKneeR.toFixed(0)}\u00b0` : "n/a",
        landVis >= 0.5 ? (landAsymDeg !== null ? `reads ${landAsymDeg.toFixed(0)}\u00b0 apart (L vs R) - recorded, not scored` : `both angles read; the L/R difference needs a front view, this clip reads ${landView}`) : "the landing was not visible"],
      ["Mass used for power", showLb(mass), `body ${showLb(cfg.bodyweightKg)} + load ${showLb(cfg.loadKg)}`],
      ["Load", cfg.loadKg > 0 ? showLb(cfg.loadKg) : showLb(0), rateRPE],
      ["Video frame rate", samplesInfo ? (samplesInfo.source ? `${samplesInfo.source} fps` : "unknown") : "n/a",
        samplesInfo ? `${samplesInfo.frames} poses analyzed` : ""],
      ["Clip time base", kT === 1 ? "real time" : `${kT.toFixed(2)}× (slow-mo corrected)`,
        kT === 1 ? "no correction applied" : "flight time converted to real seconds"]
    ]
  };

  /* Why there is no grade, in the report's own words, carried on the report so the
     saved session record can say the same thing the screen says. */
  rep.noGrade = heightTrusted ? null : whyNoFlight;
  rep.subNotes = subNotes;   // why each n/a sub-score is n/a, shown on screen, in the PDF and the txt export
  rep.perspective = jumpPerspective(jumpCm, cfg, bench, levelExp);
  /* The movement-curve graph has to be drawn on the SAME yardstick the score
     uses, or the picture and the numbers disagree: hipHm is hip height above
     the detected floor line (so a panning camera can't tilt it) and base is the
     quiet-stance median the depth and rise metrics are measured from. */
  rep.geom = { hipHm, base, ppm, floorY, apexIdx: apex, quietFrames: stand.length,
    flightValid, agrees, hipRise, hFromFlight };
  /* Task 5 — event times so each cue can link to the frame it is about. */
  const ev = rep.ev = { crouchT: samples[crouch].t, takeoffT: tTakeoff, landT: tLand, apexT: samples[apex].t };
  rep.thrCm = thr * 100;   // the clearance line this height was timed against — stamped into the session record
  /* The ENG todo asked for the raw quantities behind the score; the export carried them
     only as printed strings. These are the same numbers, AS numbers - corrected and
     uncorrected flight intervals, the clearance line, both height estimates - so a
     rater or a re-analysis never has to re-parse "14.2 in" off a report row. A
     manual-confirm flight has no clearance line to correct for, so its corrected
     interval is its detected one, exactly as the height chain treats it. */
  rep.numeric = { flightDetectedSec: Number.isFinite(tFlight) ? +tFlight.toFixed(4) : null,
    flightCorrectedSec: (s => Number.isFinite(s) ? +s.toFixed(4) : null)(manualConfirm ? tFlight : correctedFlightSec(tFlight, thr)),
    clearanceM: Number.isFinite(thr) ? +thr.toFixed(4) : null,
    heightFlightCorrectedM: Number.isFinite(hFromFlight) ? +hFromFlight.toFixed(4) : null,
    heightFlightUncorrectedM: Number.isFinite(hDet) ? +hDet.toFixed(4) : null,
    heightDisplacementM: Number.isFinite(hipRise) ? +hipRise.toFixed(4) : null,
    jumpCm: Number.isFinite(jumpCm) ? +jumpCm.toFixed(1) : null,
    landingAsymDeg: landAsymDeg === null ? null : +landAsymDeg.toFixed(1),
    manualConfirmed: !!manualConfirm };
  if (plantT !== null) ev.plantT = plantT;   // confirmed final plant — HUD/clip/PDF marker
  rep.manualUsed = manualConfirm ? { plantT, takeoffT: tTakeoff, landT: tLand } : null;
  if (!heightTrusted) {
    /* The benchmark comparisons are built from the height we just said we cannot
       trust, so they would contradict the warning a line above them. */
    rep.perspective = [
      { tier: "rule", txt: "Jump height unavailable · Review takeoff and landing — no composite grade is given until a flight phase is validated. Mark the frames in the Review-the-frames panel under the video, or re-shoot as directed below; the mechanics results stand on their own." },
      { tier: "warn", txt: caveat },
      { tier: "info", txt: "Filming fix: lock the camera down (no zoom, no pan), stand far enough back that the feet stay clear of the bottom edge of the frame, and shoot a straight side view. Once the feet are visibly leaving the floor, flight time — and therefore height, velocity and power — become measurable." },
      ...rep.perspective.filter(r => r.tier === "info" && /For the average person/.test(r.txt))
    ];
  }
  rep.feedback = jumpFeedback(subs, { knee, depthCm, leanTakeoff, headTilt, stanceCm, shW,
    armL, armR, armSym, armOverHead, extHip, extKnee, jumpCm, levelExp, cfg, legSym, cfg_sport: cfg.sport,
    heightTrusted, ev, flightValid, manualConfirm, plantT, landKnee, landKneeL, landKneeR, landAsymDeg, landVis, landVisL, landVisR, takeoffVis });
  /* Task 2: when the two height methods disagree, make it an inspectable cue,
     not a footnote — ▶ jumps to takeoff so the user can verify the event frames. */
  if (!flightValid && hipRise > 0.02 && hFromFlight > 0.01 && !agrees)
    rep.feedback.unshift({ level: "warn", area: "Measurement", t: tTakeoff,
      tip: `The two height methods disagree: flight time implies ${showIn(hFromFlight * 100, 1)}, but the hips only rose ${showIn(hipRise * 100, 1)} above standing. ▶ on this card jumps to the takeoff frame — scrub frame by frame; whichever event (takeoff or landing) the picture contradicts is where the timing went wrong.` });
  /* Task 5: attach each cue to the frame its area is about. */
  const AREA_T = { "Squat angle": ev.crouchT, "Foot position": ev.crouchT, "Arm distribution": ev.takeoffT, "Head/trunk": ev.apexT, "Extension": ev.takeoffT };
  rep.feedback.forEach(f => { if (f.t === undefined) f.t = AREA_T[f.area] ?? null; });
  rep.reps = jumpReps;
  return rep;
}

const clamp01 = x => Math.max(0, Math.min(1, x));

/* Scoring ramps instead of steps. A step function turns a one-pixel landmark
   wobble at a boundary into a visible score jump — the same video came out
   69 / 70 / 74 on three runs because a trunk or depth reading sat right on a
   band edge and jitter flipped it. A ramp makes the score only as jumpy as the
   data really is. Anchors are [x, score] pairs, linear between, clamped outside. */
function ramp(x, pts) {
  if (!Number.isFinite(x)) return pts[0][1];
  if (x <= pts[0][0]) return pts[0][1];
  const last = pts[pts.length - 1];
  if (x >= last[0]) return last[1];
  for (let i = 1; i < pts.length; i++)
    if (x <= pts[i][0]) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
      return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
    }
  return last[1];
}

function jumpPerspective(cm, cfg, bench, levelExp) {
  const rows = [];
  const pct = Math.round(clamp01(cm / 95) * 100);
  let tier, tierTxt;
  if (cm >= bench.elite)      { tier = "elite";    tierTxt = `Elite ${cfg.sport} level — you're clearing the pro/college benchmark (${cmToIn(bench.elite).toFixed(0)}+ in / ${bench.elite}+ cm).`; }
  else if (cm >= bench.comp)  { tier = "comp";     tierTxt = `Competitive ${cfg.sport} level (benchmark ${cmToIn(bench.comp).toFixed(0)}–${cmToIn(bench.elite).toFixed(0)} in).`; }
  else if (cm >= levelExp)    { tier = "level";    tierTxt = `At/above what's expected for a ${cfg.level} athlete of your profile (~${cmToIn(levelExp).toFixed(0)} in / ${levelExp} cm).`; }
  else if (cm >= levelExp*0.7){ tier = "near";     tierTxt = `Below the ${cfg.level} benchmark (~${cmToIn(levelExp).toFixed(0)} in) — within reach with 6–8 weeks of plyometric work.`; }
  else                        { tier = "develop";  tierTxt = `Development stage — biggest wins come from depth quality and arm drive right now.`; }
  rows.push({ tier, txt: tierTxt });
  rows.push({ tier: "info", txt: `Rough population scale (inches, cm in parentheses): average sedentary adult ~10–14 in (25–35 cm), regular gym-goer ~16–20 in (40–50 cm), competitive athlete ~22–28 in (55–70 cm), elite ${cfg.sport} players ~${cmToIn(bench.elite).toFixed(0)}+ in (${bench.elite}+ cm). Your ${showIn(cm, 1)} (${showCm(cm)}) ≈ top ${100 - pct}% of a 0–95 cm / 0–37 in scale.` });
  if (cfg.loadKg > 0) rows.push({ tier: "info", txt: `You jumped with ${showLb(cfg.loadKg)} (${cfg.loadKg.toFixed(1)} kg) added — loaded jumps are naturally lower. Compare power (W/kg), not raw height, between loaded and bodyweight sessions.` });
  rows.push({ tier: "info", txt: `For the average person: each 2 in (5 cm) of vertical ≈ noticeably better running economy, easier stair/curve sprints, and far safer landings as you age. For lifters: jump-squat power carries directly into the second pull of cleans/snatches and lockout speed.` });
  return rows;
}

function jumpFeedback(s, m) {
  const F = [];
  const add = (level, area, tip) => F.push({ level, area, tip });
  const sp = { general: "", basketball: " In basketball this is your block/layoff jump.", volleyball: " In volleyball this is your block/spike jump.", soccer: " In soccer this is your header jump.", running: "", weightlifting: "" }[m.cfg_sport] || "";

  /* An approach jump is NOT a jump squat: prescribing 90–110° squat depth and
     a shoulder-width stance for a spike caught on a moving broadcast camera is
     guesswork dressed as coaching. Approach mode reports what the set looks
     like, points at TIMING cues, and says OUT OF VIEW for phases the camera
     never showed. The depth targets stay where they belong — Jump Squat mode. */
  const approach = ["basketball", "volleyball", "soccer"].includes(m.cfg_sport);
  if (approach && (m.takeoffVis ?? 1) < 0.5) add("info", "Takeoff set", "Out of view: the takeoff set was not visible enough in this clip to judge — nothing about the takeoff mechanics is being guessed at from frames the camera did not show.");
  else if (approach) add("info", "Takeoff set", `Takeoff set: knee ~${m.knee.toFixed(0)}° with ${showIn(m.depthCm, 1)} of dip before push-off. An approach jump sets shallower and faster than a jump squat, so no squat-depth target applies here — the plant, arm and landing cues are what this clip can coach.`);
  else if (m.knee > 130) add("bad", "Squat angle", `Your bottom position was shallow (knee ~${m.knee.toFixed(0)}°, only ${showIn(m.depthCm, 1)} of dip). A jump squat should match your competition squat depth — aim for knee angle 90–110°. Deeper = more muscle stretch = more free power. Practice: bodyweight jump squats to a box at parallel.` + sp);
  else if (m.knee > 110) add("ok", "Squat angle", `Decent dip (~${m.knee.toFixed(0)}° knee). You'd gain height by getting 10–15° deeper — drive hips between the knees, chest proud.`);
  else if (m.knee >= 60) add("good", "Squat angle", `Excellent countermovement depth (${m.knee.toFixed(0)}° knee, ${showIn(m.depthCm, 1)}). That full stretch-reflex is where effortless height lives.`);
  else add("warn", "Squat angle", `Very deep bottom (${m.knee.toFixed(0)}°). Fine for mobility work, but the ideal jump-squat bottom is 90–110° knee — any deeper and you leak energy out of the hole.`);

  // foot position / stance — stance width measured through a zooming,
  // panning broadcast camera is not evidence; the shoulder-width prescription
  // belongs to Jump Squat mode, so approach mode stays quiet about it.
  if (approach) { /* stance prescription skipped — see Takeoff set and plant cues */ }
  else if (Math.abs(m.stanceCm - m.shW) < 8) add("good", "Foot position", `Stance width (${showIn(m.stanceCm, 1)}) matched your shoulder width — ideal. Keep toes turned out 5–15° and knees tracking over the 2nd–3rd toe.`);
  else if (m.stanceCm > m.shW + 8) add("ok", "Foot position", `Feet were wider than shoulders (${showIn(m.stanceCm, 1)} vs ${showIn(m.shW, 1)}). Narrow toward shoulder width: a wide stance shortens the push-off and reduces vertical force.`);
  else add("ok", "Foot position", `Stance narrower than shoulders (${showIn(m.stanceCm, 1)} vs ${showIn(m.shW, 1)}). Widen to shoulder width, toes slightly out — you'll feel more glute engagement and a stabler takeoff.`);
  add("info", "Foot position", `Single-camera note: toe-out angle isn't reliably visible from ${m.cfg.view || "this"} view; film 45° front-side if you want that checked.`);

  // arm drive
  const armMax = Math.max(m.armL, m.armR);
  const ARM_TRAVEL_MIN_CM = 20;   // ~8 in of wrist travel; thresholds stay in SI
  if (armMax < ARM_TRAVEL_MIN_CM) add("bad", "Arm distribution", `Minimal arm swing (only ${showIn(armMax, 1)} of travel). Arms contribute 10–15% of jump height: sweep them down-back as you dip, then explode them up past the ears at takeoff. Drill: pause at the bottom, shout 'up!' and throw arms first.`);
  else if (!m.armOverHead) add("ok", "Arm distribution", `You swung arms (${showIn(armMax, 1)}) but didn't follow through overhead. Release late and let the shoulders rise — wrists past ear height at takeoff buys extra height.`);
  else if (m.armSym < 80) add("warn", "Arm distribution", `Arms are uneven (L ${showIn(m.armL, 1)} vs R ${showIn(m.armR, 1)}, ${m.armSym.toFixed(0)}% symmetry). Asymmetry bleeds force sideways. Single-arm dumbbell jumps (light!) and banded arm-drive drills even this out.`);
  else add("good", "Arm distribution", `Full, symmetrical arm drive (${showIn(armMax, 1)} of travel, wrists past shoulders at takeoff) — textbook. Keep that timing: arms start moving ~0.1 s before the legs reverse direction.`);

  // trunk & head
  if (Math.abs(m.leanTakeoff) > 50) add("bad", "Head/trunk", `Trunk pitched ${m.leanTakeoff.toFixed(0)}° forward at takeoff — force went forward, not up. Keep chest over mid-foot; a 30–45° lean is powerful, 50°+ is a long jump, not a high one.`);
  else if (Math.abs(m.leanTakeoff) < 10) add("ok", "Head/trunk", `Very upright takeoff (${m.leanTakeoff.toFixed(0)}°). Fine, but a slight 30–40° shin angle/forward set lets the glutes work — don't fear the lean, control it.`);
  if (m.headTilt !== null && m.headTilt > 30) add("warn", "Head/trunk", `Head was cranked ${m.headTilt.toFixed(0)}° off neutral at the top. Where the head goes, the spine follows: eyes on a fixed point (rim/net/ball), chin level. This also protects the neck on contact/landing.` + sp);
  else add("good", "Head/trunk", `Head stayed in line with the spine — neutral neck keeps the whole posterior chain firing in sequence.`);

  // extension
  const extAvg = (m.extHip + m.extKnee) / 2;
  if (extAvg < 155) add("ok", "Extension", `Takeoff wasn't fully extended (hip/knee ${m.extHip.toFixed(0)}/${m.extKnee.toFixed(0)}°). Finish the triple extension — hips forward, knees locked, up on the toes at the instant you leave the ground. 'Tall at takeoff'.`);
  else add("good", "Extension", `Clean triple extension (hip/knee ${m.extHip.toFixed(0)}/${m.extKnee.toFixed(0)}°) — you used the whole body, not just the quads.`);

  // symmetry
  if (m.legSym < 80) add("warn", "Symmetry", `Legs pushed unevenly (${m.legSym.toFixed(0)}% symmetry). With single-camera video the near leg reads higher, so re-test from the other side before worrying — but if it repeats, add split squats and single-leg calf raises; a gap that survives a re-test from both sides of the camera is worth coaching around, not panicking about.`);

  // height context by level — only when the height is actually trustworthy
  if (!m.heightTrusted) {
    add("info", "Programming", `Height here is hip displacement only and could not be verified (no flight phase), so it is not used for these cues — the angle-based feedback above still stands. Re-shoot with the camera locked off and the feet well inside the frame and this becomes a real number.`);
  } else if (m.jumpCm < m.levelExp * 0.7) add("info", "Programming", `To move from ${showIn(m.jumpCm, 1)} toward ${showIn(m.levelExp, 1)}+ as a ${m.cfg.level} athlete: 2×/week plyos (pogo hops 3×20, drop jumps 4×5), jump squats 4×5 at 0–30% bodyweight load, and heavy trap-bar or back squats 4×5 @ 80–85%. Expect +1–2.5 in (3–6 cm) in 8 weeks.`);
  else if (m.jumpCm >= m.levelExp) add("good", "Programming", `You're hitting ${m.cfg.level}-level height (${showIn(m.jumpCm, 1)}). To keep climbing, train contrast sets: heavy squat 3×3 @85% → rest 20 s → max jump 5×1, 2×/week. Track W/kg — it's the metric that keeps improving after height plateaus.`);

  if (m.cfg_sport === "weightlifting" || m.cfg.sport === "weightlifting") add("info", "Sport carryover", `For lifting: this same triple-extension pattern IS your clean/snatch second pull. Keep loads in the 30–60% 1RM jump-squat range for velocity, 0–30% for pure jump height.`);
  else if (m.cfg_sport === "running") add("info", "Sport carryover", `For running: your elastic spring is what these build. Keep volume low (3–5 sets × 5 reps), full recovery between sets — you want quality springs, not conditioning. Stiff-legged pogo hops transfer most directly to cadence and economy.`);
  /* ── Approach-jump phases, in coaching priority order: last-two-steps
     rhythm → plant timing → arm swing into takeoff → landing. A phase the
     camera cropped is labeled OUT OF VIEW, never scored blind. Plant numbers
     only exist once the athlete confirmed the frame in the Review panel. */
  if (approach) {
    if (Number.isFinite(m.plantT)) {
      const stepT = (m.ev.takeoffT - m.plantT) * (m.cfg.timeScale || 1);
      if (stepT > 0.28) add("warn", "Plant & penultimate step", `From the plant frame you marked to takeoff was ${(stepT * 1000).toFixed(0)} ms — a long final step. That brakes the run instead of springing it: the last step should shorten and quicken into the takeoff, hips staying over the landing leg. Drills: skip hops, approach → reach-over at full speed.`);
      else if (stepT < 0.07) add("warn", "Plant & penultimate step", `Only ${(stepT * 1000).toFixed(0)} ms between your plant mark and takeoff — either the plant mark sits a frame or two late, or the final step collapsed into the takeoff. Scrub a few frames earlier for first contact; a normal final step spends ~100–200 ms on the ground.`);
      else add("good", "Plant & penultimate step", `Final contact to takeoff: ${(stepT * 1000).toFixed(0)} ms — a quick, springy plant, which is exactly what converts the approach run into height. Keep the last step shorter and faster than the steps before it.`);
    } else add("info", "Plant & penultimate step", `Approach rhythm is the biggest single lever on a ${m.cfg_sport === "volleyball" ? "spike/block" : m.cfg_sport === "basketball" ? "layup/block" : "header"} jump: the last two steps drop the hips behind the takeoff leg and shorten ground contact (final plant ~100–200 ms). Mark the FINAL PLANT frame in the Review-the-frames panel and press Analyze again, and this cue becomes a measurement of your frames.`);
    if ((m.landAsymDeg ?? null) !== null) add("info", "Landing", `Landing knees read ${m.landKneeL.toFixed(0)}\u00b0 (left) vs ${m.landKneeR.toFixed(0)}\u00b0 (right) - a ${m.landAsymDeg.toFixed(0)}\u00b0 difference from a single front camera. Shown as measurement only: not scored, no risk prediction, and the far leg can read stiffer than it is.`); if ((m.landVis ?? 1) < 0.5) add("info", "Landing", "Out of view: the landing was cropped, obscured, or off the camera's zoom by the time the athlete came down — nothing about it can honestly be measured from this clip.");
    else if (m.landKnee > 150) add("warn", "Landing", `Landing read nearly stiff-legged (knee ~${m.landKnee.toFixed(0)}°). That stacks the landing force on the joints: land toe-to-heel with soft knees (~120–140°), hips back, chest over the knees — knees that bend are what a landing is absorbed by${sp}`);
    else if (m.landKnee >= 100) add("good", "Landing", `Soft landing read (knee ~${m.landKnee.toFixed(0)}°): the legs absorbed the drop instead of the ankles and back. Keep knees over toes and resist a knock-knee collapse${sp}`);
    else add("ok", "Landing", `The landing collapsed deep (knee ~${m.landKnee.toFixed(0)}°). Absorb over ~0.2 s on a bent but controlled knee — if the knees fold past the point shown here, land the next rep taller${sp}`);
  }
  return F;
}

/* =========================================================
   SQUAT PROTOCOLS (workbook Task 4) — normal / paused / single-leg.
   Reps come from the hip trace; no flight phase is required. Every
   metric is taken only from the view that can see it: knee flexion
   and sagittal trunk lean from the SIDE, knee tracking (valgus) and
   pelvic level from the FRONT. What the current view cannot show is
   left unmeasured WITH ITS REASON — never inferred from the wrong
   plane. Paused squats are graded on a motionless hold, and are NOT
   penalized for the slow tempo that is the point of the protocol.
========================================================= */
function analyzeSquat(samples, cfg) {
  const n = samples.length;
  if (n < 20) throw "Not enough pose data for squat analysis — record ~5 s of continuous reps.";
  const ppm = bodyScale(samples, cfg.heightCm);
  const protocol = cfg.squatProtocol || "normal";
  const kT = cfg.timeScale || 1;

  const loYs = samples.map(s => footLowY(s.pts));
  const quiet = loYs.map((y, i) => Math.abs(y - med(loYs)) < 0.06 * ppm ? i : -1).filter(i => i >= 0);
  const stand = quiet.length >= 5 ? quiet : Array.from({ length: Math.max(5, Math.floor(n * 0.25)) }, (_, i) => i);
  const floorY = med(stand.map(i => loYs[i]));
  /* All windows below are defined in SECONDS, not frames. A fixed frame count
     means different things at different sampling rates — 8 frames is a brisk
     0.27 s at 30 fps but a whole 0.8 s at 10 fps — and a trimmed re-export of
     the same clip often arrives at a different frame rate. Frame-based windows
     were a real way for two cuts of the same squat set to score 10 points
     apart with identical form. */
  const fpsAvg = n > 1 ? (n - 1) / Math.max(1e-3, samples.at(-1).t - samples[0].t) : 30;
  const wSm = Math.max(3, Math.min(11, (Math.round(fpsAvg * 0.15) | 1)));   // ≈ 0.15 s, odd, 3–11 frames
  const hip = smooth(samples.map(s => (floorY - mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]).y) / ppm), wSm);

  /* Airborne events — feet-off-floor runs — are JUMPS, not squat reps. Left in,
     they poison everything: the crouch before a jump counts as a frantic squat
     ("dropped, not descended"), the apex inflates the standing baseline, and a
     mixed clip scores lower than the same squats filmed alone — for reasons that
     have nothing to do with the squatting. So squat scoring runs on the GROUNDED
     reps only, and every excluded jump is counted and named, never dropped in
     silence. Film protocols in separate clips for the cleanest read. */
  const clear = loYs.map(y => (floorY - y) / ppm);            // metres the feet left the floor
  const air = clear.map(c => c > 0.045);                      // ≈ 4.5 cm: airborne, not jitter
  let jumps = 0;
  for (let i = 1; i < n; i++) if (air[i] && !air[i - 1]) jumps++;
  const airPad = Math.max(2, Math.round(fpsAvg * 0.15));        // takeoff/landing frames sit beside flights
  const nearAir = air.map((_, i) => {
    for (let j = Math.max(0, i - airPad); j <= Math.min(n - 1, i + airPad); j++) if (air[j]) return true;
    return false;
  });
  const hipG = hip.filter((_, i) => !nearAir[i]);             // grounded hip trace for the baseline
  /* Standing baseline = the 85th-percentile hip height of the GROUNDED frames:
     feet stay planted in a squat, so EVERY frame is quiet, and on a rep-heavy
     trimmed clip the median would call the bottom of the squat "standing".
     A jump's apex is the highest hip in the clip — including it here would
     lift the baseline and distort every drop measurement. */
  const base = hipG.length >= 10
    ? [...hipG].sort((a, b) => b - a)[Math.floor(hipG.length * 0.15)]
    : Math.max(...hip);

  const rawBottoms = [];
  for (let i = 3; i < n - 3; i++)
    if (!nearAir[i] && hip[i] <= hip[i - 1] && hip[i] <= hip[i + 1] && hip[i] < base - (protocol === "single" ? 0.12 : 0.15) &&
        (rawBottoms.length === 0 || samples[i].t - samples[rawBottoms.at(-1)].t > 0.25)) rawBottoms.push(i);
  /* A paused rep holds still at the bottom, and a flat plateau makes EVERY
     plateau frame a local minimum — without this merge one held rep would be
     counted as several reps. Minima merge only if the hip never rose between
     them; two real reps with a stand between always stay separate. */
  const bottoms = [];
  for (const b of rawBottoms) {
    const last = bottoms.at(-1);
    if (last !== undefined && hip[b] - hip[last] < 0.03 &&
        Math.max(...hip.slice(last, b + 1)) - hip[last] < 0.06) continue;
    bottoms.push(b);
  }
  if (!bottoms.length)
    throw jumps
      ? `No squat reps detected — the clip holds ${jumps} airborne event${jumps > 1 ? "s" : ""} (a jump, or feet leaving the floor) but no grounded squat. A jump is not a squat rep: run this clip on the Jump Squat tab, or film the squat set as its own clip.`
      : `No squat reps detected — sink until the knees pass ~90° (more than ${protocol === "single" ? 12 : 15} cm of hip drop below standing) and keep the whole body in frame.`;

  const view = (cfg.viewDetected && cfg.viewDetected !== "ambiguous") ? cfg.viewDetected : cfg.view;
  const front = view === "front";
  const at = i => samples[Math.max(0, Math.min(n - 1, i))].pts;

  const depthCm = med(bottoms.map(i => base - hip[i])) * 100;
  const kneesArr = bottoms.map(i => { const p = at(i); return avg([ang(p[LM.L_ANK], p[LM.L_KNE], p[LM.L_HIP]), ang(p[LM.R_ANK], p[LM.R_KNE], p[LM.R_HIP])]); });
  const kneeMed = med(kneesArr);
  const holds = bottoms.map(i => {
    let a = i, b = i;
    while (a > 0 && hip[a] - hip[i] < 0.03) a--;    // at most 3 cm above the minimum
    while (b < n - 1 && hip[b] - hip[i] < 0.03) b++;
    return (samples[b].t - samples[a].t) * kT;
  });
  const holdMed = med(holds);
  /* Descent time walks BACK from the bottom until the hip is back at the
     top of the rep (standing band, or the local peak between reps). */
  const descents = bottoms.map(i => {
    let a = i;
    while (a > 2 && hip[a] < base - 0.02) {
      if (hip[a] > hip[a - 1] && hip[a] >= hip[a + 1] && hip[a] > hip[i] + 0.10) break;
      a--;
    }
    return (samples[i].t - samples[a].t) * kT;
  });
  const descMed = med(descents);
  const lean = med(bottoms.map(i => {
    const p = at(i), sh = mid(p[LM.L_SHO], p[LM.R_SHO]), hp = mid(p[LM.L_HIP], p[LM.R_HIP]);
    return Math.atan2(Math.abs(sh.x - hp.x), Math.max(1e-6, hp.y - sh.y)) * 180 / Math.PI;
  }));

  /* front-view-only readings */
  let valgus = null, pelvDrop = null;
  if (front) {
    if (protocol !== "single")
      valgus = med(bottoms.map(i => {
        const p = at(i);
        return Math.abs(p[LM.L_KNE].x - p[LM.R_KNE].x) / (Math.abs(p[LM.L_ANK].x - p[LM.R_ANK].x) + 1e-6);
      }));                                   // < ~0.92: knees inside the feet
    pelvDrop = med(bottoms.map(i => { const p = at(i); return Math.abs(p[LM.L_HIP].y - p[LM.R_HIP].y) / ppm * 100; }));
  }

  const bottomT = samples[bottoms[Math.floor(bottoms.length / 2)]].t;

  /* Task 7 — per-rep evidence and protocol compliance, with the missed rule named. */
  const repsArr = bottoms.map((i, k) => {
    const bad = [];
    if (kneesArr[k] > 110) bad.push("above parallel");
    if (protocol === "paused" && holds[k] < 1.2) bad.push("no real pause");
    if (descents[k] < 0.5) bad.push("dropped, not descended");
    return { t: samples[i].t, cells: [`drop ${showIn((base - hip[i]) * 100, 1)}`, `knee ${kneesArr[k].toFixed(0)}°`, `hold ${holds[k].toFixed(2)} s`],
             compliant: !bad.length, why: bad.join(", ") };
  });
  const compliantN = repsArr.filter(x => x.compliant).length;

  /* scoring — readings the view cannot support are absent, never zero.
     All ramps (see ramp()): a rep counted once as compliant should not
     make the score flip bands on the next run of the same clip. */
  const subs = {
    "Depth at bottom": Math.round(ramp(kneeMed, [[40, 68], [55, 88], [72, 100], [100, 100], [112, 76], [128, 52], [150, 32]])),
    "Bottom control": protocol === "paused"
      ? Math.round(ramp(holdMed, [[0.1, 40], [0.7, 66], [1.25, 92], [1.7, 100], [3.5, 100]]))
      : Math.round(ramp(descMed, [[0.2, 40], [0.5, 58], [1.0, 92], [1.6, 100], [3.4, 100], [5.0, 72], [7, 62]])),
    [front ? "Trunk control (lateral)" : "Trunk position"]: Math.round(front
      ? ramp(lean, [[2, 100], [10, 96], [15, 76], [24, 48], [35, 38]])
      : ramp(lean, [[2, 66], [10, 84], [24, 99], [44, 100], [54, 72], [70, 44]]))
  };
  if (front && valgus !== null) subs["Knee tracking"] = Math.round(ramp(valgus, [[0.68, 38], [0.8, 56], [0.92, 84], [0.99, 100], [1.1, 100]]));
  if (pelvDrop !== null) subs["Pelvic level"] = Math.round(ramp(pelvDrop, [[0.4, 100], [2, 92], [3, 68], [5, 48], [8, 38]]));
  const score = Math.round(avg(Object.values(subs)));

  const rep = {
    mode: `Squat — ${protocol === "paused" ? "paused" : protocol === "single" ? "single-leg" : "normal"} protocol`,
    score, subs,
    /* The movement-curve graph draws the paper's squat signal — body-centre
       height above the floor line, zeroed at standing — so it must use these
       same arrays rather than re-derive a baseline of its own. */
    geom: { hipHm: hip, base, ppm, floorY, bottomIdx: bottoms, depthCm, nearAir },
    metrics: [
      ...trimMetrics(),
      ["Reps detected", String(bottoms.length), `${compliantN} met the protocol rules` + (compliantN < bottoms.length ? " — see breakdown" : "")],
      ["Hip drop below standing", showIn(depthCm, 1), `${showCm(depthCm)} · ${depthCm >= 25 ? "deep" : depthCm >= 15 ? "moderate" : "shallow"}`],
      ["Knee angle @ bottom", `${kneeMed.toFixed(0)}°`, kneeMed <= 100 ? "parallel or below ✓" : "above parallel"],
      ["Still time @ bottom", `${holdMed.toFixed(2)} s`, protocol === "paused" ? (holdMed >= 1.2 ? "clean pause ✓" : "no true 1–2 s hold") : "reported; scored for the paused protocol"],
      ["Descent time", `${descMed.toFixed(2)} s`, descMed < 0.5 ? "dropping, not descending" : "controlled"],
      [`Trunk angle @ bottom (${front ? "front view" : "side view"})`, `${lean.toFixed(0)}°`, front ? "reads as lateral lean on a front clip" : "target 25–45° forward"],
      front
        ? ["Knee / ankle width @ bottom", valgus === null ? "n/a" : `${(valgus * 100).toFixed(0)}%`, valgus === null ? "single-leg: not measurable bilaterally" : valgus < 0.92 ? "knees inside the feet — valgus" : "knees over feet ✓"]
        : ["Knee tracking (valgus)", "not measurable", "needs a front-view clip — the sagittal plane cannot show knees caving"],
      front
        ? ["Pelvic level difference @ bottom", showIn(pelvDrop, 1), pelvDrop < 2 ? "level ✓" : "hip hiker detected"]
        : ["Pelvic level", "not measurable", "needs a front-view clip"]
    ]
  };
  if (jumps) rep.metrics.push(["Airborne events excluded", String(jumps),
    "feet left the floor — a jump is not a squat rep; the score covers the grounded reps only"]);

  rep.perspective = [
    { tier: "info", txt: "Protocol goals — normal: continuous controlled reps, 2–3 s down, parallel-or-below depth. Paused: a deliberate 1–2 s motionless hold at the bottom, which switches the stretch reflex off and forces the rep out of the hole with position and drive. Single-leg: pelvis level and trunk quiet — the front view is the graded view." },
    { tier: "info", txt: front
      ? "View note: this clip reads as FRONT — knee tracking and pelvic level are graded from it; knee flexion and forward trunk lean are only approximations along the camera axis."
      : "View note: this clip reads as SIDE — depth, knee flexion and forward lean are graded from it; knee valgus and pelvic level are left unmeasured rather than guessed." }
  ];
  if (jumps) rep.perspective.unshift({ tier: "warn", txt: `Mixed protocol clip: ${jumps} jump event${jumps > 1 ? "s" : ""} (feet off the floor) found alongside the squatting and EXCLUDED from this score — a jump-squat is its own protocol, and grading one as a squat is exactly what makes a whole-video score disagree with the squat-only clip. ${bottoms.length} grounded rep${bottoms.length === 1 ? "" : "s"} scored here; run the flight through the Jump Squat tab to grade it properly, or film each protocol as its own clip.` });

  const F = [];
  const add = (level, area, tip, t = null) => F.push({ level, area, tip, t });
  if (kneeMed > 120) add("bad", "Depth", `Bottom was above parallel (knee ~${kneeMed.toFixed(0)}°). ${protocol === "paused" ? "A pause only counts once it is AT parallel — " : ""}Sink until the knees pass 90°, heels flat, chest proud. Practice: pause squats to a box set just below your current bottom.`, bottomT);
  else if (kneeMed >= 55) add("good", "Depth", `Solid depth (knee ~${kneeMed.toFixed(0)}°, ${showIn(depthCm, 1)} of hip drop) — that is the range this protocol is graded on.`, bottomT);
  else add("warn", "Depth", `Very deep (knee ~${kneeMed.toFixed(0)}°). Fine while position holds — watch for the lower back rounding at the bottom on the next clip.`, bottomT);

  if (protocol === "paused") {
    if (holdMed >= 1.2) add("good", "Bottom control", `Clean ${holdMed.toFixed(1)} s motionless hold — the stretch reflex is off, so this rep was pure position + drive. Don't creep deeper during the hold; freeze, then drive.`, bottomT);
    else if (holdMed >= 0.7) add("ok", "Bottom control", `Only ~${holdMed.toFixed(1)} s still at the bottom — the protocol wants a full 1–2 s stop. Sink, freeze (breathe and brace), then drive up. No bounce.`, bottomT);
    else add("bad", "Bottom control", `No real pause was held — the hip trace bounced straight through the bottom. That is a normal squat with intent to pause, not a paused squat: freeze for a full two seconds at the deepest point.`, bottomT);
  } else {
    if (descMed < 0.5) add("warn", "Descent", `${descMed.toFixed(2)} s down is dropping under gravity, not controlling it. Own the descent: 2–3 s down, then drive up.`, bottomT);
    else if (descMed <= 4) add("good", "Descent", `Controlled ${descMed.toFixed(1)} s descent — you loaded the position instead of falling into it.`, bottomT);
  }

  if (front) {
    if (valgus !== null && valgus < 0.92) add("bad", "Knee tracking", `Knees caved inside the feet at the bottom — knee width read only ${(valgus * 100).toFixed(0)}% of ankle width. This is exactly the front-view fault the protocol grades: think 'screw the feet outward, knees to the second toe', and go lighter until tracking holds.`, bottomT);
    else if (valgus !== null) add("good", "Knee tracking", `Knees stayed stacked over the feet (width ratio ${(valgus * 100).toFixed(0)}%) — textbook front-view tracking.`, bottomT);
    if (pelvDrop > 2) add(protocol === "single" ? "bad" : "warn", "Pelvic level", `Pelvis dropped ${showIn(pelvDrop, 1)} side to side at the bottom${protocol === "single"
      ? " — on a single-leg squat this IS the primary fault: the glute medius is losing the stance hip. Shallow the range until the pelvis stays level, then rebuild depth."
      : " — a hip hiker. Spread the floor through both feet and check left-vs-right foot pressure."}.`, bottomT);
    else add("ok", "Pelvic level", `Pelvis read level within ±${showIn(pelvDrop, 1)} in this view - frontal-plane measures are the weakest tier 2-D video produces, so this is shown as measurement, not a verdict.`, bottomT);
    if (lean > 18) add("warn", "Trunk", `Lateral trunk lean ${lean.toFixed(0)}° off vertical — a sideways shift usually unloading one side. Eyes forward, brace 360°, weight between the feet.`, bottomT);
  } else {
    if (lean > 55) add("bad", "Trunk", `${lean.toFixed(0)}° of forward lean past the useful range — the hips rose faster than the chest. Lead with the chest and drive the knees out.`, bottomT);
    else if (lean >= 25) add("good", "Trunk", `${lean.toFixed(0)}° forward lean — right in the 25–45° power range.`, bottomT);
    else add("ok", "Trunk", `Very upright (${lean.toFixed(0)}°). Fine for a high-bar style; a little more forward set recruits more glute.`);
  }

  if (front && protocol !== "single") add("info", "View coverage", `Knee flexion and forward lean are approximations on this front clip (the sagittal plane runs along the camera axis). Pair a front clip with a side clip of the same set for the protocol-complete grade — history saves both.`, null);
  if (!front) add("info", "View coverage", `Knee valgus and pelvic level are not measurable from a side view, so they stay unmeasured rather than estimated. A second, front-facing clip of the same set completes the picture.`, null);
  if (protocol === "single") add("info", "Single-leg caveats", `Single-camera 2-D cannot see the free leg drifting fore/aft or torso rotation — film the set from BOTH front and side; the app compares the two sessions through saved history.`, null);

  rep.feedback = F;
  rep.reps = repsArr;
  return rep;
}

/* =========================================================
   BURPEE CHAIN ANALYSIS — "push-up + jump squat all together".
   One rep = one FLOOR phase (plank, ideally with a push-up) followed by one
   AIRBORNE phase before the next floor phase. The chain is what gets graded:
   push-up depth, floor→air transition speed, and real flight time — and a
   chain missing a link is REJECTED with the missing link named, not silently
   counted. Phases come from the two detectors the other tabs already use:
   torso tilt (upright vs plank) and feet-off-floor clearance.
========================================================= */
function analyzeBurpee(samples, cfg) {
  const n = samples.length;
  if (n < 24) throw "Not enough pose data for burpee analysis — record ~10 s of continuous burpees.";
  const ppm = bodyScale(samples, cfg.heightCm);
  const kT = cfg.timeScale || 1;
  const at = i => samples[Math.max(0, Math.min(n - 1, i))].pts;

  /* ---- phase map: floor vs standing from torso tilt ---- */
  const tilt = smooth(samples.map(s => {
    const sh = mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]), hp = mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]);
    return Math.atan2(Math.abs(sh.x - hp.x), Math.max(1e-6, hp.y - sh.y)) * 180 / Math.PI;
  }), 3);
  const floorRuns = [];
  for (let i = 0; i < n; i++) {
    if (tilt[i] > 60) { if (floorRuns.length && i - floorRuns.at(-1).b <= 2) floorRuns.at(-1).b = i; else floorRuns.push({ a: i, b: i }); }
  }
  const floors = floorRuns.filter(r => (samples[r.b].t - samples[r.a].t) >= 0.3);

  /* ---- phase map: airborne from foot clearance ----
     Same threshold formula and the SAME sub-frame edge timer as the Jump tab
     (workbook Task 1: one shared implementation), so a jump filmed once and run
     through both tabs yields matching event times. */
  const loYs = samples.map(s => footLowY(s.pts));
  /* The floor line is a HIGH percentile of the observed foot-lowest point, not the
     median. An occluded plank foot falls back to the ankle — 10-15 cm ABOVE the real
     floor — and a burpee clip carries a lot of plank frames, enough of them to drag a
     median up off the floor. A floating floor line silently kills the jump half: the
     airborne test measures the feet against it, so a 6 cm hop over a "floor" sitting
     8 cm high never trips the airborne test, and the mode reports the push-up scored
     and the jump n/a — while the push-up half, which never reads the floor line, keeps
     scoring as if nothing was wrong. The 80th percentile survives it: a burpee clip
     guarantees real floor contact in ≥20% of frames (standing between chains, plank
     toes, landings), so the line stays on the floor even when many plank frames lost
     their feet. (Regression-tested: tests/burpee.test.mjs.) */
  const loSorted = [...loYs].sort((a, b) => a - b);
  const floorY = loSorted[Math.floor(0.8 * (loSorted.length - 1))];
  const thrA = flightThrM(cfg.heightCm);
  const footUpB = loYs.map(y => (floorY - y) / ppm);
  /* Airborne = feet clear of the floor line AND the hip actually off the floor.
     The second test exists because of the first one: a percentile floor line sits on
     the REAL floor, so an occluded plank — footLowY fallen back to an ankle 10-15 cm
     up — clears the line on its own and the plank itself would register as a giant
     "flight" (one synthetic clip read 1954 ms at 184 in), truncating the floor run
     before its push-up and reporting \"shallow push-up, slow transition\" for a
     perfectly good rep. Feet are ambiguous when they are invisible; the hip is not:
     a plank keeps its hip ~15-25 cm off the floor, a tuck landing or a forward-lean
     takeoff never drops it below about half the athlete's height. (Regression-tested.) */
  const hipUpB = samples.map(s => (floorY - mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]).y) / ppm);
  const hipAirM = Math.max(0.35, 0.30 * cfg.heightCm / 100);
  const air = footUpB.map((y, i) => y > thrA && hipUpB[i] > hipAirM);
  const airRuns = [];
  for (let i = 0; i < n; i++) {
    if (air[i]) { if (airRuns.length && i - airRuns.at(-1).b <= 2) airRuns.at(-1).b = i; else airRuns.push({ a: i, b: i }); }
  }
  const edgeT = (a, b) => subFrameEdge(samples, footUpB, a, b, thrA);
  const flights = airRuns
    .map(r => ({ ...r, t0: edgeT(r.a - 1, r.a), t1: edgeT(r.b, r.b + 1) }))
    .filter(x => (x.t1 - x.t0) * kT >= 0.08);

  if (!floors.length && !flights.length)
    throw "No burpee chain detected — the clip shows neither a floor (plank) position nor a feet-off-floor jump. Perform full burpees with the whole body in frame, camera at mid height from the side.";

  /* ---- pairing ----
     A floor phase ENDS where the feet leave the floor, not where the tilt detector
     stops calling the body horizontal. A burpee takes off pitched forward and lands in
     a deep crouch, so the tilt can stay over the floor threshold right through the
     flight; under the old rule ("the flight must start after the tilt run ends") those
     clips found no chain for a jump plainly on the film, the jump fell into the stray
     pile with no height attached, and the score read push-up-only. Foot contact is the
     honest end of a floor phase — the last frame before the feet clear the airborne
     line — and it is also the instant the floor→air transition clock should start. */
  for (const f of floors) {
    f.end = f.b;
    for (let i = f.a; i <= f.b; i++) if (air[i]) { f.end = i - 1; break; }
    f.end = Math.max(f.a, f.end);
  }
  const usedFlight = new Set();
  const chains = floors.map(f => {
    /* A flight may begin INSIDE the tail of this run — that is what an occluded plank
       or a forward pitch looks like to the tilt detector. Claiming it here is honest as
       long as no OTHER floor phase starts between this one and the flight: an unclaimed
       run in between belongs to the flight and outranks it, the same way it always did. */
    const fl = flights.find(x => x.a >= Math.min(f.end, f.b) && !usedFlight.has(x) &&
      !floors.some(g => g !== f && g.a < x.a && g.a >= f.a));
    if (fl) usedFlight.add(fl);
    return { f, fl: fl || null };
  });
  const strayFlights = flights.filter(x => !usedFlight.has(x));   // jumps with no push-up before them
  const repN = floors.length + strayFlights.length;
  if (!repN) throw "No burpee reps detected — drop to the floor and jump back up inside the clip.";

  /* ---- per-rep measurements and compliance ----
     The push-up half can be done on the toes or on the knees. Which one is read
     from the clip: the knee either rests on the floor (a knee push-up) or floats
     15-30 cm above it, and a kneeling push-up holds a sharply bent knee. Body
     line is then judged against the RIGHT support point — the knee for the knee
     variation (as the Push-Up tab does), the ankle for standard — so a correct
     knee burpee is never flagged for a "broken" ankle line. */
  const rows = chains.map(({ f, fl }) => {
    /* Floor-phase stats read the FOOT-CONTACT part of the run only: a tilt run merged
       across a forward-lean takeoff also contains the flight and the landing crouch,
       and averaging knee height or arm angle across those frames would misread the
       position and the depth of a push-up that is really over. */
    let minElbow = 180, elbowAt = f.a;
    for (let i = f.a; i <= f.end; i++) {
      const p = at(i);
      const e = (ang(p[LM.L_SHO], p[LM.L_ELB], p[LM.L_WRI]) + ang(p[LM.R_SHO], p[LM.R_ELB], p[LM.R_WRI])) / 2;
      if (e <= minElbow) { minElbow = e; elbowAt = i; }   // ties go to the LAST bottom frame: the bottom of the rep is where the push-off starts
    }
    let kneeClear = NaN, knAng = NaN, cnt = 0;
    for (let i = f.a; i <= f.end; i++) {
      const p = at(i);
      kneeClear = ((kneeClear || 0) * cnt + (floorY - mid(p[LM.L_KNE], p[LM.R_KNE]).y) / ppm) / (cnt + 1);
      knAng = ((knAng || 0) * cnt + ang(p[LM.L_ANK], p[LM.L_KNE], p[LM.L_HIP])) / (cnt + 1);
      cnt++;
    }
    const rowVariant = (kneeClear < 0.07 && knAng < 140) ? "knee" : "standard";
    const p = at(elbowAt);                                     // body line judged at the bottom of the push-up
    const sh = mid(p[LM.L_SHO], p[LM.R_SHO]), hp = mid(p[LM.L_HIP], p[LM.R_HIP]);
    let dev;                                                   // meters of body-line fault at the bottom
    if (rowVariant === "knee") {
      /* Knees down: the hip naturally sits a little ABOVE the straight shoulder→knee
         chord (flat torso, thigh running down to the knee), so a chord distance would
         flag every correct knee push-up as a "pike". Angle at the hip is the honest
         test here: straight ≈ 180°, a piking hip drops under ~140°. */
      const kn = mid(p[LM.L_KNE], p[LM.R_KNE]);
      dev = Math.max(0, (140 - ang(sh, hp, kn)) * 0.0018);     // degrees past 140 → meters on the sag scale
    } else {
      const an = mid(p[LM.L_ANK], p[LM.R_ANK]);
      const dxL = an.x - sh.x, dyL = an.y - sh.y;
      const cross = dxL * (hp.y - sh.y) - dyL * (hp.x - sh.x); // signed: one side is toward the floor
      const sgn = Math.abs(dxL) >= Math.abs(dyL) ? Math.sign(dxL) || 1 : Math.sign(dyL) || 1;
      dev = Math.max(0, cross * sgn) / (Math.hypot(dxL, dyL) + 1e-6) / ppm;   // only BELOW the line is sag; a chest-lowering line is not sag
    }
    /* The frame worth LOOKING at for this fault is where the line is at its worst,
       which is not necessarily the frame where the elbow is lowest — and a coaching
       snapshot has to show the frame the advice is about. The SCORE keeps reading the
       bottom frame (that is what the rule was calibrated on); only the picture moves. */
    let sagAt = elbowAt, sagWorst = dev;
    for (let i = f.a; i <= f.end; i++) {
      const q = at(i);
      const s2 = mid(q[LM.L_SHO], q[LM.R_SHO]), h2 = mid(q[LM.L_HIP], q[LM.R_HIP]);
      let d2;
      if (rowVariant === "knee") {
        const kn2 = mid(q[LM.L_KNE], q[LM.R_KNE]);
        d2 = Math.max(0, (140 - ang(s2, h2, kn2)) * 0.0018);
      } else {
        const an2 = mid(q[LM.L_ANK], q[LM.R_ANK]);
        const dx2 = an2.x - s2.x, dy2 = an2.y - s2.y;
        const cr2 = dx2 * (h2.y - s2.y) - dy2 * (h2.x - s2.x);
        const sg2 = Math.abs(dx2) >= Math.abs(dy2) ? Math.sign(dx2) || 1 : Math.sign(dy2) || 1;
        d2 = Math.max(0, cr2 * sg2) / (Math.hypot(dx2, dy2) + 1e-6) / ppm;
      }
      if (d2 > sagWorst) { sagWorst = d2; sagAt = i; }
    }
    /* rules-0.9.4: the get-up clock starts at the BOTTOM of the push-up — the frame of
       max elbow flexion — and stops at takeoff. v0.9.12 moved the start to the
       foot-leave frame to fix a tilt-tail bug, but foot-leave and takeoff are the same
       event: the component had degenerated into measuring the start of the jump to the
       jump itself (a shipped report reads "→air 0.00 s" and scores 100/100 for it).
       The athlete cue always promised "from the bottom of the push-up to your feet
       leaving the floor" — the measurement now finally matches the cue, and the push-
       off duration can never come out near zero by construction. */
    const getUp = fl ? Math.max(0, (fl.t0 - samples[elbowAt].t) * kT) : null;
    const tFlight = fl ? (fl.t1 - fl.t0) * kT : null;
    const h = flightHeightM(tFlight);
    const why = [];
    if (!fl) why.push("no jump after the push-up");
    else if (tFlight < 0.12) why.push("no real jump (flight too short)");
    if (getUp !== null && getUp > 2.0) why.push(`slow transition (${getUp.toFixed(1)} s bottom→air)`);
    if (minElbow > 100) why.push("shallow push-up");
    if (dev > 0.10) why.push(rowVariant === "knee" ? "hips piking over the knee line" : "hip sag in the plank");
    return { f, fl, t: samples[f.a].t, minElbow, elbowT: samples[elbowAt].t, sag: dev, sagWorst,
             sagT: samples[sagAt].t, getUp, tFlight, h, variant: rowVariant,
             cells: [`push-up ${minElbow.toFixed(0)}°${rowVariant === "knee" ? " ·knees" : ""}`,
                     getUp !== null ? `→air ${getUp.toFixed(2)} s` : "→air —",
                     tFlight !== null ? `flight ${(tFlight * 1000).toFixed(0)} ms · ${showIn(h * 100)}` : "no flight"],
             compliant: !why.length, why: why.join(", ") };
  });
  /* A jump with no plank in front of it is still a jump: the film shows it, the graph
     draws its arc, and the score used to print "no flight detected" beside that arc —
     one clip, two answers. Report what was measured; the chain rule still refuses the
     rep and the completion tax still applies. */
  /* NOTE for whoever lands the deferred burpee correction: these stray-flight heights go
     through flightHeightM directly. If the burpee tab starts applying correctedFlightSec,
     this call site must take it too, or one report will print two rulers. */
  for (const x of strayFlights) {
    const tfS = (x.t1 - x.t0) * kT, hS = flightHeightM(tfS);
    rows.push({ f: null, fl: x, t: samples[x.a].t, minElbow: null, sag: null, getUp: null,
      tFlight: tfS, h: hS,
      cells: ["no push-up", "→air —", `flight ${(tfS * 1000).toFixed(0)} ms · ${showIn(hS * 100)}`],
      compliant: false, why: "air with no push-up before it — not a full chain" });
  }
  rows.sort((a, b) => a.t - b.t);

  /* ---- the graph's yardstick: the SAME ruler the score and the Jump tab use ----
     Hip height above the detected floor line (a floor-referenced height survives a
     panning camera, a whole-clip average does not), zeroed at the level the athlete
     HOLDS between chains. Then each chain's jump is checked exactly the way the Jump
     tab checks one: the flight time implies a height, and the hips must actually
     have risen that far, or the dashed flight arc would be a guess about a jump this
     camera never measured. */
  const hipHm = smooth(samples.map(s => (floorY - mid(s.pts[LM.L_HIP], s.pts[LM.R_HIP]).y) / ppm), 5);
  const airPad = Math.max(2, Math.round(0.15 * (n / Math.max(1e-3, samples.at(-1).t - samples[0].t))));
  const nearAir = air.map((_, i) => {
    for (let j = Math.max(0, i - airPad); j <= Math.min(n - 1, i + airPad); j++) if (air[j]) return true;
    return false;
  });
  const standL = standLineOf(hipHm, nearAir, med(hipHm));
  const floorMask = samples.map((_, i) => floors.some(r => i >= r.a && i <= r.b));
  const takeoffTimes = [];
  for (const r of rows) {
    if (!r.fl) continue;
    let ai = r.fl.a, av = -Infinity;
    for (let i = Math.max(0, (r.f ? Math.min(r.f.end, r.fl.a) : r.fl.a - 6)); i <= Math.min(n - 1, r.fl.b + 2); i++)
      if (Number.isFinite(hipHm[i]) && hipHm[i] > av) { av = hipHm[i]; ai = i; }
    const hipRise = Number.isFinite(av) ? Math.max(0, av - standL.line) : null;
    /* Time the flight from the run itself, not from the row's field: a flight with no
       push-up in front of it is recorded as a broken chain and left those fields empty,
       but the jump is still there on the film and the graph has to say how high it was. */
    const tf = r.tFlight ?? (r.fl.t1 - r.fl.t0) * kT;
    const hFly = Number.isFinite(r.h) && r.h > 0 ? r.h : (flightHeightM(tf) ?? 0);
    const agrees = hipRise !== null && hipRise > 0.02 && hFly > hipRise * 0.45 && hFly < hipRise * 2.2;
    r.apexT = samples[ai].t; r.hipRise = hipRise; r.agrees = agrees;
    takeoffTimes.push({ t0: r.fl.t0, landT: r.fl.t1, apexT: samples[ai].t,
      fEndT: r.f ? samples[r.f.b].t : null, hipRise, hFromFlight: hFly, agrees,
      valid: !!agrees && (tf || 0) >= 0.10 && (tf || 0) <= 1.2 });
  }
  const feat = takeoffTimes.find(x => x.valid) || takeoffTimes.at(-1) || null;
  const compliant = rows.filter(x => x.compliant);
  const med_ = a => { const v = a.filter(Number.isFinite); return v.length ? med(v) : null; };
  /* ---- Athlete REP COUNTER (cfg.repsDeclared): the window EVERYTHING is graded in ----
     Declared first, before the medians, because rules-0.9.5 widened what the declaration
     covers. It used to move Chain Completion only, while the note beside the counter
     promised the extra detections "did NOT count against the grade" — and that was false:
     elbowMed / getUpMed / hMed / sagMed averaged EVERY row, so a declare-1 run with one
     more jump in the background had that stranger's jump moving 65% of the composite.
     "I did 3 burpees" now means: grade these three. Rows past the window stay listed in
     the breakdown as evidence (and keep their ▶), they just no longer set the numbers.
     The rep TEST ignores the counter entirely (its count is what happened in the window),
     so cfg.repsDeclared arrives null there and the window is the whole clip. */
  const declared = Number.isFinite(cfg.repsDeclared) && cfg.repsDeclared > 0 ? Math.floor(cfg.repsDeclared) : null;
  const compDen = declared === null ? rows.length : Math.max(1, Math.min(declared, rows.length));
  const gradedRows = declared === null ? rows : rows.slice(0, compDen);
  const elbowMed = med_(gradedRows.map(r => r.minElbow)), getUpMed = med_(gradedRows.map(r => r.getUp));
  const flightMed = med_(gradedRows.map(r => r.tFlight));
  /* The cue text quotes a hang time beside a height, so the two must come from the SAME
     set of flights. hMed already excludes flights the A/B agreement check refused; the
     quoted milliseconds have to do the same, or one clip prints two answers (a 9 in jump
     "timed from 500 ms" when the 500 ms came from the phantom flight). */
  const flightMedOk = med_(gradedRows.map(r => r.agrees === false ? null : r.tFlight)) ?? flightMed;
  /* rules-0.9.4: the SCORE only sees flights the two independent height methods agree
     on. A flight whose hang time implies 9 in while the hips measurably rose 0 in is a
     camera artifact (zoom/pan/crop) — the report says so in words — and until this fix
     the score used that height anyway and could print a perfect 100 for it (exported
     report 12/8: Jump 100 beside "disagree — a camera problem"). Excluded flights stay
     in the breakdown rows: measured, displayed, just not believed. */
  const hMed = med_(gradedRows.map(r => r.fl && r.agrees === false ? null : r.h));
  const sagMed = med_(gradedRows.map(r => r.sag));
  const done = compliant.length;
  /* The clip's position: the majority vote of the per-rep detections, then the
     user's filter wins over it (the same contract as the Push-Up tab's Position). */
  const measured = rows.filter(r => r.variant).length &&
    rows.filter(r => r.variant === "knee").length * 2 > rows.filter(r => r.variant).length ? "knee" : "standard";
  const variant = cfg.variant && cfg.variant !== "auto" ? cfg.variant : measured;

  /* ---- scoring: both halves of the chain matter, and COMPLETING it matters most ----
     A component with NOTHING measured (e.g. jump-only clip: no floor phase to read
     depth or line from) is left OUT of the average with its weight redistributed —
     it must not score as if measured badly, and it must not earn free points either.
     Two deliberate choices, tightened at the coach's request (rules-0.9.3):
       · Chain completion carries the LARGEST weight (.35, up from a .10 tax). Half-rep
         burpees used to ride good halves to a B; an incomplete day now drags the
         composite into D/F territory on its own — the number a 4-attempt 0-complete
         clip gets is close to what the film deserves.
       · The ramps are steeper everywhere (see the table in burpee.test.mjs): a 100°
         push-up scores 65, not 82; a 1.3 s get-up scores 74, not 92; a 6 in jump
         scores 38, not 58. A-territory now needs genuinely good burpees.
       rules-0.9.4 made good on that promise by fixing two calibration bugs that made
       the strictness fake in her real clips: the jump ramp read CENTIMETRES against an
       INCH scale (a 9.4 in jump maxed the scale at 100), and the floor→air clock
       started at foot-leave — the same instant as takeoff — so the component measured
       ~0.00 s and paid a permanent 100. See the ramp comments below. */
  /* ---- Athlete REP COUNTER (cfg.repsDeclared) ----
     The coach/athlete says how many burpees were actually performed, and Chain
     Completion is graded against THAT count instead of the detector's attempt list.
     Why it exists: one clean burpee filmed with a hop or a stray jump behind it used
     to produce rows=[clean, stray] → completion 50% → the .35-weight component sank a
     genuinely good single rep. The athlete's declaration fixes the denominator; the
     guardrails keep it honest:
       · you still have to COMPLETE what you declare — completion counts the FIRST
         `declared` rows in order, so declaring 1 while your one rep skipped the jump
         scores 0, not 100;
       · declare MORE than the camera can see and the grade uses only the rows the
         video supports (the camera is not obligated to produce reps it never saw);
       · extra detections beyond the declaration stay listed as evidence and set NONE of
         the medians — rules-0.9.5: this note has promised since v0.9.16 that they
         “did NOT count against the grade” while the code averaged every row;
       · the declaration is stored in the session provenance, so the history panel
         flags any comparison between sessions with different declared counts. */
  const compNum = declared === null ? done : gradedRows.filter(r => r.compliant).length;
  const extra = rows.length - gradedRows.length;
  const declaredNote = declared === null ? "" :
    declared > rows.length
      ? `You said ${declared} burpees; the camera could only see ${rows.length} — completion was graded on the ${rows.length} it could see, and the missing ${declared - rows.length} are claimed, not measured.`
      : declared < rows.length
      ? `You said ${declared} burpee${declared === 1 ? "" : "s"} — every number below was measured on your first ${declared} row${declared === 1 ? "" : "s"}: completion, and the push-up depth, jump height, get-up and plank medians too (rules-0.9.5). The ${extra} extra detection${extra === 1 ? "" : "s"} stay listed as evidence with their ▶ buttons, and they set none of these numbers (press ▶ if you disagree with any row).`
      : `Completion graded against your declared count of ${declared} — one declared rep, one graded rep.`;
  const parts = [
    ["Push-up depth", elbowMed === null ? null : Math.round(ramp(elbowMed, [[70, 100], [85, 94], [95, 78], [105, 52], [120, 28]])), .20],
    /* rules-0.9.4 UNIT FIX: hMed is metres, ×100 gives CENTIMETRES — but these anchors
       were written and documented as INCHES ("a 6 in jump scores 38"). Until the /2.54
       here, a 9.4 in (23.7 cm) burpee jump maxed the scale at 100 and even 12 cm read
       as a mid-70s jump; both rules-0.9.2 ([20,100] → max at 7.9 in) and 0.9.3 shipped
       with the ruler lying. Now 6 in → 38, 12 in → 74, 24 in → 100, as promised. */
    ["Jump (flight)", hMed === null ? null : Math.round(ramp(hMed * 100 / 2.54, [[2, 12], [6, 38], [12, 74], [18, 92], [24, 100]])), .20],
    /* Get-up (bottom→air) is the renamed old floor-to-air component, fixed by the
       clock change above: the ramp is
       re-timed for the honest quantity (bottom-to-air — an elite snap is ~0.5 s, not
       the 0.3 s the degenerate clock was awarding), so 0.5 s → 100 and 1.3 s → 74. */
    ["Get-up (bottom→air)", getUpMed === null ? null : Math.round(ramp(getUpMed, [[0.5, 100], [0.9, 88], [1.3, 74], [1.9, 48], [2.8, 20]])), .15],
    ["Plank line", sagMed === null ? null : Math.round(ramp(sagMed, [[0.03, 100], [0.05, 82], [0.08, 55], [0.12, 28], [0.16, 10]])), .10],
    ["Chain completion", Math.round(compNum / compDen * 100), .35]
  ];
  const subs = {};
  /* A component with NOTHING measured stays null — shown as n/a with its reason —
     never a 0, which a bar chart would render as "measured, and measured terribly".
     Chain completion always measures, so it is always a number. */
  const whyMissing = {
    "Push-up depth": "no floor (plank or knees) phase in this clip — nothing to read elbow depth from",
    "Jump (flight)": flightMed !== null
      ? "the flights in this clip failed the height agreement check — hang time disagreed with the measured hip rise (camera motion, not your form), so the score refused the height"
      : "no flight detected — no height to score",
    "Get-up (bottom→air)": "no floor phase followed by a jump — nothing to time",
    "Plank line": "no floor phase in this clip — no body line to read"
  };
  const subNotes = {};
  for (const [k, v] of parts) { subs[k] = v; if (v === null) subNotes[k] = whyMissing[k] || "not measurable in this clip"; }
  const wSum = parts.reduce((t, [, v, w]) => t + (v === null ? 0 : w), 0) || 1;
  const score = Math.round(parts.reduce((t, [, v, w]) => t + (v === null ? 0 : v * w), 0) / wSum);
  /* The composite is NEVER withheld for incompleteness (coach's call, rules-0.9.3):
     a clip with even one attempted chain gets a grade, and the grade is low when the
     chains are incomplete — completion at .35 weight does that honestly. Withholding
     stays reserved for the case where NOTHING can be measured (no floor phase and no
     flight → the analyzer throws before scoring). The old behavior — "0 of 4 complete,
     no grade" — read to an athlete as "the app failed," when the honest message is
     "you did four incomplete burpees; here is what that is worth." */
  const noChain = done === 0;

  /* Each cue is pinned to the frame it is actually ABOUT, not to one shared
     instant: five cards all pointing at the same second would put one screenshot in
     the PDF report, where five different frames — the chest at the bottom of the
     push-up, the feet recovering, the apex of the jump, the worst plank line, the
     chain that skipped a link — are the evidence behind the verdicts. */
  const midRow = rows.at(Math.floor(rows.length / 2)) ?? null;
  const depthRow = elbowMed === null ? null
    : rows.filter(r => Number.isFinite(r.minElbow) && Number.isFinite(r.elbowT))
        .reduce((b, r) => b === null || Math.abs(r.minElbow - elbowMed) < Math.abs(b.minElbow - elbowMed) ? r : b, null);
  const sagRow = sagMed === null ? null
    : rows.filter(r => Number.isFinite(r.sagWorst) && Number.isFinite(r.sagT))
        .reduce((b, r) => (b === null || r.sagWorst > b.sagWorst) ? r : b, null);
  const missRow = rows.find(r => !r.compliant) ?? null;
  const floorEnd = midRow?.f ? samples[midRow.f.b].t : null;
  const evT = midRow?.t ?? null;
  const cueT = {
    push: depthRow?.elbowT ?? evT,
    trans: feat && Number.isFinite(feat.fEndT) ? (feat.fEndT + feat.t0) / 2
      : feat && floorEnd !== null ? (floorEnd + feat.t0) / 2 : evT,
    jump: feat?.apexT ?? evT,
    sag: sagRow?.sagT ?? evT,
    miss: missRow?.t ?? evT
  };
  const rep = {
    mode: variant === "knee" ? "Burpee — knee variation (push-up + jump chain)" : "Burpee — push-up + jump chain",
    score, subs,
    metrics: [
      ...trimMetrics(),
      ["Chains attempted", String(rows.length), `${done} complete (${compliant.length ? `${compliant.filter(r => r.fl).length} with both halves clean` : "none fully clean"}) — see breakdown${declared !== null ? ` · ${declaredNote}` : ""}`],
      ["Push-up position", variant === "knee" ? "Knee variation" : "Standard (toes)", cfg.variant === "auto" || !cfg.variant ? "auto-detected" : "user filter"],
      ["Push-up depth (elbow @ bottom)", elbowMed !== null ? `${elbowMed.toFixed(0)}°` : "n/a", elbowMed !== null && elbowMed <= 100 ? "chest down ✓" : "shallow"],
      ["Bottom → air (get-up)", getUpMed !== null ? `${getUpMed.toFixed(2)} s` : "n/a", getUpMed !== null && getUpMed <= 0.9 ? "explosive ✓" : getUpMed !== null && getUpMed <= 1.8 ? "acceptable" : "grinding"],
      ["Flight time", flightMed !== null ? `${(flightMed * 1000).toFixed(0)} ms` : "n/a", ""],
      ["Jump height (flight-time)", hMed !== null ? showIn(hMed * 100) : "n/a", hMed !== null ? showCm(hMed * 100)
        : flightMed !== null ? "withheld — the timed flight disagreed with the measured hip rise (camera motion, not your form); see the hips-actually-rose row"
        : "no flight detected"],
            /* The SAME shared threshold and height function as the Jump tab, so this tab has to
         answer the clearance question too — a mode that stayed silent would be the
         two-modes-disagreeing bug wearing a different hat. It answers it honestly and
         differently: the figure is computed and printed, and NOT applied. The physics is
         settled (the closed form says the detected height is low by exactly one clearance),
         but two of this tab's calibrations were tuned against the uncorrected number — the
         flight/hip-rise agreement gate that withholds the jump sub-score, and the inch ramp
         anchors that turn a height into a score, both set in v0.9.17. Correcting the height
         here without re-deriving those two would move burpee scores as a side effect, which
         is a scoring change wearing a physics fix. So the heights in this report read LOW by
         the clearance below, and the Jump tab's heights do not: until that recalibration
         lands, a Jump height and a Burpee flight-time height are different rulers, and the
         rules stamp keeps them from being pooled as if they were one. */
      ["Takeoff clearance line", flightMed !== null
        ? `${showCm(thrA * 100)} above the floor line · +${showIn(clearanceBiasM(thrA, flightMed) * 100, 1)} NOT applied here — the heights above read low by that much`
        : `${showCm(thrA * 100)} above the floor line`,
        flightMed !== null
          ? `the closed form this app applies on the Jump tab, T = √(t² + 8c/g), says a detected flight above this line is short by ${Math.round(((correctedFlightSec(flightMed, thrA) ?? flightMed) - flightMed) / 2 * 1000)} ms at each end, which costs exactly the clearance — independent of jump size and frame rate. It is not folded into the rows above on purpose: this tab's agreement gate and its inch ramp anchors were both calibrated on the uncorrected height (v0.9.17), so applying it here without re-deriving those would change scores as a side effect of a physics fix. Until that recalibration lands, a Jump height and a Burpee flight-time height are different rulers for the same athlete: the rules stamp keeps them from being pooled as one measurement.${clearanceBiasM(thrA, flightMed) > (hMed || 0) ? " Here the clearance is a large share of the height because burpee flights are short — treat the flight-time height as a floor, not an estimate." : ""}`
          : "no flight was detected, so no flight-time height is being claimed"],
feat ? ["Jump height (hips actually rose)", feat.hipRise !== null ? showIn(feat.hipRise * 100) : "n/a",
        feat.valid ? `the flight time and the hip rise agree on this jump${hMed === null ? " — the row above only averages chains that passed every rule" : ""}`
          : `disagree: flight time implies ${showIn(feat.hFromFlight * 100)}, hips rose ${showIn((feat.hipRise || 0) * 100)} — a camera problem, not a form problem`] : null
    ].filter(Boolean),
    reps: rows.map(r => ({ t: r.t, cells: r.cells, compliant: r.compliant, why: r.why }))
  };
  /* The movement-curve graph draws on these numbers, so they have to be the ones
     the score was judged on: floor-referenced hip height, the level the athlete
     holds standing, which frames are airborne or on the floor, and the takeoff of
     every chain this clip actually measured. */
  rep.geom = { hipHm, base: standL.line, standHow: standL.how, ppm, floorY, nearAir, floorMask,
    takeoffTimes, quietFrames: standL.frames,
    flightValid: !!feat?.valid, agrees: feat ? !!feat.agrees : false,
    hipRise: feat ? feat.hipRise : null, hFromFlight: feat ? feat.hFromFlight : null };
  rep.ev = feat ? { takeoffT: feat.t0, landT: feat.landT, apexT: feat.apexT } : {};
  rep.thrCm = thrA * 100;   // the clearance line this mode timed flights against — stamped into the session record
  rep.declared = declared;   // on the REPORT object (console, window.JumpLab.report); the copy that actually travels into the session record and into history's comparison is prov.repsDeclared
  rep.noGrade = null;   // rules-0.9.3: incomplete chains are GRADED (low), not withheld — see the completion feedback below
  rep.noChain = noChain;   // kept as a flag so the report can still say it plainly
  rep.subNotes = subNotes;
  rep.perspective = [
    { tier: "info", txt: `Burpee chain: floor phase → push-up → feet recovered → jump. ${rows.length} chain${rows.length === 1 ? "" : "s"} found, ${done} met all five rules (push-up to ~90°, transition under ~2 s, real flight, ${variant === "knee" ? "knee→hip→shoulder line" : "plank line"}, no missing link). This is the one mode that REQUIRES a mixed clip — it grades the transitions, so do not cut between exercises here.` },
    { tier: "info", txt: "Flight time is timed with the SAME sub-frame interpolated events as the Jump tab (one shared timer across modes) — the same jump run through either tab yields the same flight time. Transitions (the get-up) are timed from the BOTTOM of the push-up to the instant the feet leave the floor — that is the clock burpee scoring actually rewards." },
    ...(variant === "knee" ? [{ tier: "info", txt: "Knee variation: the floor phase is judged on the knee→hip→shoulder line and the arms move roughly 50–55% of bodyweight (standard ≈ 65%), so these chain counts don't compare directly against toes-back burpees. The jump half is graded exactly the same — the knee variation is a legitimate burpee, not a lesser one." }] : []),
    ...(cfg.variant && cfg.variant !== "auto" && cfg.variant !== measured && rows.some(r => r.variant) ? [{ tier: "info", txt: `You filtered for ${cfg.variant === "knee" ? "on-the-knees" : "standard (toes)"} push-ups, but the clip mostly shows the ${measured === "knee" ? "knee variation" : "standard position"} — every rep was still judged against the line its own floor phase actually used, so the flags stay honest.` }] : [])
  ];

  /* Athlete-facing cues, rewritten at the coach's request (v0.9.15): every card reads
     MEASURED → WHAT THAT MEANS → DO THIS. The math appears in words ("hang time sets
     the height"), heights are compared to things from a gym bag, and seconds are
     compared to claps and Mississippi-counts. Same numbers a coach would audit, in the
     language a 16-year-old actually uses. Plain text on purpose — these tips also
     print into the txt and PDF exports, where markup would be noise. */
  const cmpIn = i => i <= 2.5 ? "a phone lying flat" : i <= 5 ? "a standing soda can" :
    i <= 8 ? "a shoebox" : i <= 12 ? "a basketball" : i <= 18 ? "a traffic cone" : "two yoga blocks stacked";
  const cmpS = s => s >= 2 ? "enough time to say 'one-Mississippi' out loud" :
    s >= 1 ? "a whole 'one-Mississippi'" : s >= 0.6 ? "two hand claps" : "one hand clap";
  const F = [];
  const add = (level, area, tip, t = null) => F.push({ level, area, tip, t });
  if (elbowMed !== null) {
    if (elbowMed > 100) add("bad", "Push-up", `Measured: your elbow only closed to ${elbowMed.toFixed(0)}° at the bottom. What that means: your chest stayed well above fist-height off the floor — a full rep bends the elbow to about 90°, where a fist could slide under your chest. Do this: elbows back at about 45° (not flared out), lower until your chest passes BELOW your elbows, then push. Half reps build half results.`, cueT.push);
    else add("good", "Push-up", `Measured: elbow ${elbowMed.toFixed(0)}° at the bottom. What that means: your chest came down to about fist-height — that is a real push-up. Do this: keep it; the hard half of the burpee is honest here.`, cueT.push);
  }
  if (getUpMed !== null) {
    if (getUpMed > 2) add("warn", "Transition", `Measured: ${getUpMed.toFixed(1)} seconds from the bottom of the push-up to your feet leaving the floor — that is ${cmpS(getUpMed)}. What that means: the floor became a rest stop; the video shows recovery, not a burpee. Do this: at the bottom, snap your feet in UNDER your hips (not wide), keep the hips low, and leave the ground the instant your feet land — 'push, snap, fly' on one beat.`, cueT.trans);
    else add("good", "Transition", `Measured: ${getUpMed.toFixed(2)} seconds from the bottom of your push-up until your feet left the floor — about ${cmpS(getUpMed)}. What that means: no brakes between the push and the jump — that snap is what makes a burpee power, not just punishment. Do this: keep the beat; a metronome count of 'two!' off the floor matches this.`, cueT.trans);
  } else if (!rows.some(r => r.f))
    /* No floor phase anywhere in the clip: there is nothing to time a floor→air
       transition FROM. Saying "no jump followed the push-up" here would blame the
       athlete for the exact opposite of what the film shows. */
    add("bad", "Transition", "Measured: no plank/push-up position anywhere in this clip — the jumps have no floor phase in front of them. What that means: either the push-up happened out of shot or the camera lost the horizontal position. Do this: refilm from the side, whole body in frame, starting the video BEFORE you drop to the floor.", cueT.trans);
  else add("bad", "Transition", "Measured: floor work, then no feet-off-floor jump after it. What that means: that is a push-up, not a burpee — the jump is the second half of the rep. Do this: finish every rep by leaving the ground, even if the jump gets small as you fatigue.", cueT.trans);
  if (hMed !== null) {
    if (hMed * 100 < 15) add("warn", "Jump", `Measured: about ${showIn(hMed * 100)} off the floor — roughly ${cmpIn(hMed * 100 / 2.54)}. The math: hang time sets the height, and you were off the ground for ${flightMedOk !== null ? (flightMedOk * 1000).toFixed(0) + " ms" : "barely any time"}. What that means: the legs are saved by the time the jump comes. Do this: land the feet outside the hands and reverse IMMEDIATELY — bounce, don't park — then jump tall through the hips.`, cueT.jump);
    else add("good", "Jump", `Measured: about ${showIn(hMed * 100)} off the floor at the end of a burpee — roughly ${cmpIn(hMed * 100 / 2.54)} of air, timed from ${flightMedOk !== null ? (flightMedOk * 1000).toFixed(0) + " ms" : "the flight"} of hang time. What that means: real power when tired, which is exactly what a conditioning test rewards. Do this: keep finishing every rep with that jump, including the last one.`, cueT.jump);
  } else if (feat && feat.hipRise !== null)
    /* The chains' average height is empty (no compliant chain), but the film still has
       a jump in it and the graph shows it — say what was measured and why the score
       could not use it, and put a snapshot on the frame the jump is about. */
    add("info", "Jump", `Measured: your hips rose about ${showIn(feat.hipRise * 100)} on the jump this clip contains, but the hang-time math does not agree with that rise — so the score shows no height instead of guessing. What that means: that disagreement is a CAMERA problem (zoom, pan, or feet leaving the frame), not your form. Do this: refilm with the whole body in frame at all times and the phone will settle the question.`, cueT.jump);
  if (sagMed !== null && sagMed > 0.10) add("warn", "Plank line", variant === "knee"
    ? `Measured: your hips sat about ${showIn(sagMed * 100)} ABOVE the knee-to-shoulder line at the bottom. What that means: the pike replaced the push-up — the body folded at the waist instead of dropping as one piece. Do this: start in a straight knee-to-shoulder line and keep it; the whole body lowers together, chest first. If the only way to get the chest down is to pike, go smaller: drop from the knees only as far as the line holds.`
    : `Measured: your hips sagged about ${showIn(sagMed * 100)} BELOW the straight shoulder-to-ankle line — roughly ${cmpIn(sagMed * 100 / 2.54)} of dip. What that means: a banana plank, not a straight one — the core quit mid-rep and the lower back took the work. Do this: squeeze the glutes BEFORE your chest comes down and lower the whole body as one panel, chest and hips arriving together.`, cueT.sag);
  const missing = rows.filter(r => !r.compliant && /no jump|air with no/.test(r.why)).length;
  if (missing) add("warn", "Chain completion", `${missing} of ${rows.length} chains skipped a link — each is listed in the breakdown with what is missing. A burpee with the jump removed is a different exercise; the score should not pretend otherwise.`, cueT.miss);
  if (noChain) add("bad", "Chain completion", `None of the ${rows.length} attempted chain${rows.length === 1 ? " was" : "s were"} complete, so Chain Completion scored 0/100 — that component is 35% of this grade, and the composite you see IS the value of an incomplete burpee day, not a measurement failure. Fix the named missing link (push-up or jump) on the breakdown rows and the number moves by itself.`, cueT.miss);
  add("info", "Programming", `Burpee sets: 5×10 with 60 s rest for work capacity, 10×3 max-speed with 45 s rest for power — the transition time is the metric to watch across sessions (history saves it).`, null);
  if (variant === "knee") add("info", "Progression", `Knee burpees are the right regression while the push-up line drifts — progress by doing the first rep of each set with toes back, then finish on knees, and grow the toes-back count weekly. The transition and jump are already trained at full value here.`, null);
  /* ---- REP TEST — "how many can you go" mode (cfg.testSec) ────────────────
     The same chain machinery, a different headline: the answer to a rep test is
     a COUNT, not a 0-100 quality grade, and history compares counts week over
     week. The honest counting rules, printed where the athlete can read them:
       · the clock starts at the FIRST burpee in the clip, not at video start —
         nobody hits record and drop to the floor on the same frame;
       · a rep counts if it is a COMPLETE chain (floor phase + flight — the two
         links that make a burpee a burpee) and it STARTS inside the window —
         you finish the rep you started when the buzzer sounds;
       · a form flag (shallow push-up, sagging plank, slow transition) makes a
         counted rep FLAGGED, never uncounted — this test measures work capacity,
         the form panel next door measures quality. A missing link is the one
         disqualifier, and the row says which link was missing.
     Score = reps counted (0 is a true result here, not a withheld grade —
     "you completed none in 60 s" is a measurement, unlike a jump whose height
     could not be measured at all). */
  const testSec = Number(cfg.testSec) || 0;
  if (testSec) {
    const startT = rows.map(r => samples[(r.f ? r.f.a : r.fl.a)].t);
    const endT = rows.map(r => (r.fl ? r.fl.t1 : samples[Math.min(n - 1, r.f.b)].t));
    const t0T = startT.length ? startT[0] : 0;
    const clipEnd = endT.length ? endT[endT.length - 1] : t0T;
    const capS = testSec > 0 ? testSec : Math.max(0.1, (clipEnd - t0T) * kT);
    const capLabel = testSec === 60 ? "60 s" : testSec === 90 ? "90 s" : testSec === 120 ? "2 min" : `${testSec > 0 ? testSec + " s" : "all-out"}`;
    const counted = [];
    let lastStart = null;
    rows.forEach((r, i) => {
      const inWindow = (startT[i] - t0T) * kT <= capS + 1e-9;
      const full = !!(r.f && r.fl);
      r.counted = full && inWindow;
      const split = r.counted && lastStart !== null ? (startT[i] - lastStart) * kT : null;
      if (r.counted) { lastStart = startT[i]; counted.push({ r, split }); }
      r.cells.unshift(r.counted
        ? `rep ${counted.length} · ${split !== null ? split.toFixed(1) + " s" : "start"}`
        : full ? "after the clock" : "not counted — chain incomplete");
    });
    const dur = Math.max(1e-6, testSec > 0 ? capS : (clipEnd - t0T) * kT);
    const pace = counted.length / dur * 60;
    /* A timed test only counts what the camera saw. If the frames stop before the clock
       does, the reps that would have happened in the unwatched tail are not "not done" —
       they are unobservable, and the count is a floor. The horizon is the LAST FRAME of
       the pass, NOT the end of her last rep: standing up at 43 s of a 60 s test is a
       finished test, not a truncated one. runAnalysis re-checks this against
       samplesInfo.passTo (which auto-trim cannot shrink) and relaxes it there. Pace stays
       on the protocol's window either way (that is the test); the gap is stated next to it. */
    const shortBy = testSec > 0 ? Math.max(0, capS - Math.max(0, (samples.length ? samples[samples.length - 1].t : clipEnd) - t0T) * kT) : 0;
    const splits = counted.map(c => c.split).filter(Number.isFinite);
    const third = Math.max(1, Math.floor(splits.length / 3));
    const earlyMed = splits.length >= 2 ? med(splits.slice(0, third)) : null;
    const lateMed = splits.length >= 2 ? med(splits.slice(-third)) : null;
    const fatigue = earlyMed && lateMed && earlyMed > 0 ? (lateMed / earlyMed - 1) * 100 : null;
    const attemptedInWindow = rows.filter((r, i) => (startT[i] - t0T) * kT <= capS + 1e-9).length;
    rep.test = { capLabel, dur, t0: t0T, count: counted.length, attempted: attemptedInWindow, pace, shortBy };
    rep.mode = `Burpee test — max reps (${capLabel})`;
    rep.score = counted.length;                       // the headline IS the count
    rep.noGrade = null;
    rep.subs = {
      "Pace (reps/min)": Math.round(ramp(pace, [[5, 30], [9, 60], [13, 84], [17, 100]])),
      "Even pacing": fatigue === null ? null : Math.round(ramp(fatigue, [[0, 100], [8, 88], [20, 68], [40, 38]])),
      "Chain completion": Math.round(counted.length / Math.max(1, attemptedInWindow) * 100)
    };
    rep.subNotes = {
      ...(fatigue === null ? { "Even pacing": "too few counted reps to compare early pace with late pace" } : {}),
      "Pace (reps/min)": "counted reps ÷ work time; the bar is a reference ramp, the NUMBER beside the headline is the result that trends"
    };
    rep.metrics.unshift(
      ["Reps completed (scored)", String(counted.length),
        `${capLabel === "all-out" ? "whole clip" : capLabel + " window"}, clock started at your first burpee · ${counted.length} of ${attemptedInWindow} chains in the window were complete`],
      ["Pace", `${pace.toFixed(1)} reps/min`, `${dur.toFixed(0)} s of work timed${shortBy > 0.5 ? ` · ⚠ the video ends ${shortBy.toFixed(1)} s BEFORE the ${capLabel} mark — the count is a FLOOR, not the result: re-record with the camera running past the buzzer` : ""}`],
      splits.length
        ? ["Rep splits (fastest / slowest)", `${Math.min(...splits).toFixed(1)} s / ${Math.max(...splits).toFixed(1)} s`,
          fatigue === null ? "" : `last third ${fatigue >= 0 ? `${fatigue.toFixed(0)}% slower` : `${Math.abs(fatigue).toFixed(0)}% faster`} than the first third — ${fatigue > 20 ? "that is the fatigue curve this test exists to catch" : "pacing held up well"}`]
        : ["Rep splits", counted.length > 1 ? "—" : "one rep — no split to time", ""],
      ["Test clock", `${dur.toFixed(1)} s`, testSec > 0 ? `timed test: reps started before the ${capLabel} mark count, even if the jump lands after it` : "all-out: timed from first burpee to the last one the clip contains"]
    );
    rep.perspective.unshift({ tier: "info", txt: `Rep test (${capLabel}): headline number = COMPLETED burpees — each one needs the floor phase AND a feet-off-floor jump, started before the clock ends. Form flags stay as warnings on the breakdown rows; they do not cancel a counted rep. A rep missing a link does not count, and its row says which link was missing. Re-run this SAME length later and the history panel trends your rep count — that is the measure of getting fitter, not a quality grade.` });
    /* Over time — the point of the whole feature. loadSessions only exists in the
       shipped app (the lifted-function tests run analyzeBurpee with no browser), so
       the trend line degrades to nothing instead of crashing headless. */
    if (typeof loadSessions === "function") {
      try {
        const prior = loadSessions().filter(x => x.mode === rep.mode && Number.isFinite(x.score));
        if (prior.length) {
          const seq = [...prior.map(x => x.score), counted.length].slice(-8);
          const best = Math.max(...seq);
          const last = prior[prior.length - 1];
          rep.perspective.push({ tier: counted.length >= (last.score ?? -1) ? "good" : "warn",
            txt: `Over time: ${seq.length} completed "${capLabel}" test${seq.length > 1 ? "s" : ""} on this device — ${seq.join(" → ")} reps. Best ${best}, previous ${last.score}, this one ${counted.length}${counted.length > best ? " — a new personal best" : counted.length === best ? " — matched your best" : ` (${best - counted.length} short of your best)`}.${prior.some(x => x.prov?.rules !== RULES_VERSION || x.prov?.app !== APP_VERSION) ? " Some earlier rows used a different app or rules version — the app flags those rows in the history list; treat cross-version deltas as indicative." : ""}` });
        }
      } catch { /* history is optional, the test result is not */ }
    }
    add(counted.length === 0 ? "bad" : counted.length >= 10 ? "good" : "info", "Rep test",
      counted.length === 0
        ? `Measured: 0 counted burpees in the ${capLabel} window. ${rows.length ? "The clip has burpee-shaped movement in it, and every breakdown row names WHICH link went missing — the push-up or the jump." : "No burpee movement was detected at all."} What that means: the count is the result — nothing to pace yet. Do this: press ▶ on the flagged rows to see what the camera saw, fix that one link, run it again.`
        : `Measured: ${counted.length} burpees in ${dur.toFixed(0)} seconds — about ${pace.toFixed(1)} per minute${fatigue !== null ? `, and your last third ran ${fatigue >= 0 ? `${fatigue.toFixed(0)}% slower` : `${Math.abs(fatigue).toFixed(0)}% faster`} than your first third` : ""}. What that means: ${fatigue > 20 ? "the fade is real and it starts where the rep splits jump — the breakdown rows show the exact rep" : "you held your pace — the engine is bigger than the drill"}${counted.length >= 10 ? ". Strong work capacity" : ""}. Do this: same test, same phone spot, in 7 days — beat this number, then change the drill. The history panel tracks it for you.`, null);
    add("info", "What 'not counted' means", `The camera counts a burpee only when it can SEE both links — the chest-to-floor part and the feet-off-floor part. A rep marked 'not counted — chain incomplete' may be a rep you absolutely did; it just means one link was hidden (hands over arms, feet out of frame). Do this before believing the count low: press ▶ on that row and look. Your eyes beat the estimate — and if the video is right, tell the coach; the raw landmark export settles it.`, null);
  }
  rep.feedback = F;
  return rep;
}

/* =========================================================
   PUSH-UP ANALYSIS
========================================================= */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */

/* ── the pass rule, exactly as the method section states it (Fig. 4(b), Section IV.F) ──
   Every number here is the paper's, and the rule is PRINTED next to the verdict: a
   pass criterion nobody can read is administrator judgement, not a measurement. */
/* topGate/bottomLimit = elbow angles · sagMax/pikeMax = the SIGNED body-line limits, degrees · breakAllow = degrees, smoothness only ·
   motionPx/motionL/motionY = the descent/ascent onset threshold (px, body lengths, excursion).
   There is deliberately NO unsigned chord limit: the chord offset's magnitude equals whichever of sag / pike
   is non-zero, so an unsigned limit set ABOVE the signed pair (the published suite's 16° vs 14° - audit finding
   E1) can never bind and only inflates how many gates the rule claims to have. The signed pair IS the body-line
   rule, and deleting the dead gate changes no verdict: for chord > 0 the 14° sag ratio always dominates the 16°
   one, and symmetrically for a pike. */
const PUSH_RULE = { topGate: 145, bottomLimit: 105, sagMax: 14, pikeMax: 14, breakAllow: 10, motionPx: 6, motionL: 0.025, motionY: 0.18 };
const PUSH_RULE_INCLINE = 158;   // the paper's extension gate for the incline variant

function analyzePushUp(samples, cfg) {
  const n = samples.length;
  if (n < 15) throw "Not enough data — record at least 3 full push-up reps.";
  let ppm = bodyScale(samples, cfg.heightCm);
  const kT = cfg.timeScale || 1;
  const shoMid = s => mid(s.pts[LM.L_SHO], s.pts[LM.R_SHO]);

  /* ── STEP 1 · clean the contact landmarks ───────────────────────────────────
     Hands, feet and knees do not move through a push-up set, but MediaPipe routinely
     loses them: from the side the wrist snaps onto the head (the face sits right above
     the hands) and a drifting ankle corrupts the body line. Anchor each contact point
     to its median over the working frames and snap excursions beyond ~10 cm back. */
  const elbowBoth = () => {
    const L = smooth(perFrame(samples, p => ang(p[LM.L_SHO], p[LM.L_ELB], p[LM.L_WRI])), 5);
    const R = smooth(perFrame(samples, p => ang(p[LM.R_SHO], p[LM.R_ELB], p[LM.R_WRI])), 5);
    return { L, R, mean: L.map((e, i) => (e + R[i]) / 2) };
  };
  let eb = elbowBoth();
  {
    const rough = [];
    for (let i = 2; i < n - 2; i++)
      if (eb.mean[i] < 110 && eb.mean[i] <= eb.mean[i - 1] && eb.mean[i] <= eb.mean[i + 1] &&
          (rough.length === 0 || i - rough.at(-1) > 4)) rough.push(i);
    if (rough.length >= 2) {
      const repFr = [...new Set(rough)];
      const anchor = (idx, tol) => {
        const a = { x: med(repFr.map(i => samples[i].pts[idx].x)), y: med(repFr.map(i => samples[i].pts[idx].y)) };
        for (const i of repFr) {
          const p = samples[i].pts[idx];
          if (dist(p, a) > tol) samples[i].pts[idx] = { ...p, x: a.x, y: a.y };
        }
      };
      const tol = 0.10 * ppm;
      for (const i of [LM.L_WRI, LM.R_WRI, LM.L_ANK, LM.R_ANK, LM.L_HEE, LM.R_HEE, LM.L_KNE, LM.R_KNE]) anchor(i, tol);
      ppm = bodyScale(samples, cfg.heightCm);
      eb = elbowBoth();
    }
  }
  const elbowL = eb.L, elbowR = eb.R;

  /* ── STEP 2 · ONE side, chosen once for the whole clip ──────────────────────
     The method measures the sagittal-plane angle on the side whose landmarks carry
     the higher mean confidence rather than averaging the two sides: from the side on
     the far side is occluded by the torso, and averaging a good arm with a guessed one
     reports an arm that does not exist. Ties are broken by which arm actually moves. */
  const sideIds = { left: [LM.L_SHO, LM.L_ELB, LM.L_WRI, LM.L_HIP, LM.L_KNE, LM.L_ANK],
                    right: [LM.R_SHO, LM.R_ELB, LM.R_WRI, LM.R_HIP, LM.R_KNE, LM.R_ANK] };
  const conf = ids => avg(ids.map(i => avg(samples.map(s => s.pts[i]?.v ?? 0))));
  const sideConf = { left: conf(sideIds.left), right: conf(sideIds.right) };
  const spread = a => Math.max(...a) - Math.min(...a);
  const side = Math.abs(sideConf.left - sideConf.right) < 0.02
    ? (spread(elbowL) >= spread(elbowR) ? "left" : "right")
    : (sideConf.left > sideConf.right ? "left" : "right");
  const elbow = side === "left" ? elbowL : elbowR;
  const elbowOther = side === "left" ? elbowR : elbowL;

  /* ── STEP 3 · the ruler: no push-up measure is expressed in metres ─────────
     Every length is a ratio against the MEDIAN shoulder-to-support pixel distance —
     shoulder-to-ankle on the toes, shoulder-to-knee on the knee variation — which is
     exactly what removes the scale error the jump and squat measures carry: moving the
     camera, or typing a different stature, cannot change the verdict by a degree. */
  const supportOf = (s, which) => which === "knee" ? mid(s.pts[LM.L_KNE], s.pts[LM.R_KNE])
                                                   : mid(s.pts[LM.L_ANK], s.pts[LM.R_ANK]);
  /* Position (standard vs knee variation) is decided first: it changes the ruler, the
     support point and the load, so a knee push-up is never marked down for a "broken"
     ankle line. Three independent cues, two of three decide. */
  const knAng = smooth(perFrame(samples, p => (ang(p[LM.L_HIP], p[LM.L_KNE], p[LM.L_ANK]) +
                                               ang(p[LM.R_HIP], p[LM.R_KNE], p[LM.R_ANK])) / 2), 5);
  const roughBot = roughBottoms(samples, elbow, n);
  const floorRef = roughBot.length ? roughBot : Array.from({ length: n }, (_, i) => i);
  const kneeClear = med(floorRef.map(i => {
    const p = samples[i].pts;
    const fy = Math.max(...[LM.L_WRI, LM.R_WRI, LM.L_HEE, LM.R_HEE, LM.L_FOO, LM.R_FOO, LM.L_KNE, LM.R_KNE].map(k => p[k].y));
    return (fy - mid(p[LM.L_KNE], p[LM.R_KNE]).y) / ppm;
  }));
  const torsoFlat = med(floorRef.map(i => Math.abs(shoMid(samples[i]).y - mid(samples[i].pts[LM.L_HIP], samples[i].pts[LM.R_HIP]).y) / ppm)) < 0.25;
  const votes = [(med(knAng) < 140), (kneeClear < 0.07), torsoFlat].filter(Boolean).length;
  const measured = votes >= 2 ? "knee" : "standard";
  const variant = (cfg.variant && cfg.variant !== "auto") ? cfg.variant : measured;
  if (variant === "knee" && votes === 0 && med(knAng) > 150)
    throw "No knee push-ups detected in this clip — the legs stayed straight throughout. Switch Position to 'Auto-detect' or 'Standard (toes)' and press Analyze again.";
  const supKind = measured === "knee" ? "knee" : "ankle";
  const Lpx = med(samples.map(s => dist(shoMid(s), supportOf(s, supKind)))) || 1;

  /* ── STEP 4 · the five instants per rep, found on SHOULDER HEIGHT ───────────
     The method segments on the elbow angle but places the BOTTOM at the extremum of
     the smoothed shoulder-height series: the shoulder is the part a rep actually
     moves, and it stays measurable when the wrist does not (the wrist is the landmark
     floor work breaks most often). Descent/ascent onset uses the displacement
     threshold max(6 px, 0.025·L, 0.18·excursion) the method specifies. */
  const shY = smooth(samples.map(s => shoMid(s).y), 5);
  const dt = (samples.at(-1).t - samples[0].t) / Math.max(1, n - 1) || 0.033;
  /* Δy in that threshold means HOW FAR A REP TRAVELS, not the range of the whole window:
     a set where the athlete drifts forward as she fatigues, or the camera angle shifts, has
     a wide window with ordinary reps inside it, and 18% of the window range would reject
     every one of them. So Δy is the depth of the athlete's OWN typical dip, measured the same
     way the reps below are — from the top each one was performed from, so the threshold and
     the candidates are in the same units. */
  const dipPx = dipProminences(shY, dt);
  const excursion = dipPx.length ? med(dipPx) : (Math.max(...shY) - Math.min(...shY));
  const motion = Math.max(PUSH_RULE.motionPx, PUSH_RULE.motionL * Lpx, PUSH_RULE.motionY * excursion);
  /* Is the arm measurable at all? Floor work hides the far arm behind the torso and snaps the
     wrist onto the head, and an elbow angle that never moves is not a straight arm— it is an
     unreadable one. The segmentation is the shoulder's, so the fold is used to REJECT dips
     only when the arm really is readable; otherwise the shape of the body decides. */
  const quant = (arr, p) => { const s = [...arr].sort((x, y) => x - y);
                              return s[Math.min(s.length - 1, Math.max(0, Math.round(p * (s.length - 1))))]; };
  const armSpread = quant(elbow, 0.95) - quant(elbow, 0.05);
  const armReadable = armSpread >= 25;
  const flatAt = i => Math.abs(shoMid(samples[i]).y - mid(samples[i].pts[LM.L_HIP], samples[i].pts[LM.R_HIP]).y) < 0.35 * Lpx;
  const bottoms = findShoulderBottoms(shY, motion, dt, elbow, { armReadable, flatAt });
  if (bottoms.length === 0) {
    /* Two different failures wear the same face here. One is "you did not do the reps"; the
       other is "the tracker could not see the body at all", and telling an athlete to descend
       deeper when their file is unreadable is a wrong diagnosis in a confident voice. If the
       shoulders move a few percent of a body length across the WHOLE clip, it is the second
       one, and it is called what it is. */
    const travelL = (Math.max(...shY) - Math.min(...shY)) / Lpx;
    /* A still skeleton has two opposite causes, and the fix is opposite for each. Either the
       file really is unreadable, or the landmarking never REACHED the reps: the pass ran out
       of its time limit after a couple of seconds of a long clip and everything after that
       was never looked at. Sending someone off to buy a tripod when their own machine simply
       needed a lower sample rate is a wrong diagnosis in a confident voice, so the report
       checks which one it is before it opens its mouth. */
    const si = (typeof samplesInfo !== "undefined" && samplesInfo) ? samplesInfo : null;
    const covS = si && Number.isFinite(si.passTarget) && si.scanned ? (si.passTo - si.passFrom) : Infinity;
    const cutShort = Number.isFinite(covS) && covS < si.passTarget * 0.9;
    /* And a third cause that is ours, not the user's: the window. Auto-trim keeps the part of
       the clip where it thought the reps were, so a narrow miss by the window finder looks
       identical to a motionless athlete. When a hard trim is what produced this reading, the
       message has to own the cut and offer the switch, or the user re-films a clip that was
       already good. */
    const tr = si && si.trim;
    const cutHard = !!tr && Number.isFinite(si.passTarget) && tr.trimmed > si.passTarget * 0.4;
    if (travelL < 0.04) {
      let msg = cutShort
        ? `Nothing was measured because nothing was seen: this run only landmarked ${covS.toFixed(1)} s of a ${si.passTarget.toFixed(1)} s clip (${si.scanned} frames${si.budgetHit ? ", stopped by the pose pass's own time limit" : ", after which the decoder stopped cooperating"}), and inside that fragment the shoulders travel ${(travelL * 100).toFixed(1)}% of a body length. So this is not a shallow push-up, and not necessarily a bad recording either — the analysis never reached your reps. Lower the Sample rate (15 fps covers a long clip on any machine) or record 10–15 s of nothing but push-ups, then run it again; only if a pass over the WHOLE clip still shows this little shoulder travel is the file the problem.`
        : `The pose track barely moves in this clip — the shoulders travel ${(travelL * 100).toFixed(1)}% of a body length across the whole window, which is not a shallow push-up but a skeleton the tracker could not follow. Nothing can be scored from it, and the fix is the recording, not the form: fill the frame with the whole body, add light, hold the camera still, and press Convert if this is an iPhone .MOV. Run the same clip on the Burpee tab: if that also reads a still body, the file is the problem, not the athlete.`;
      if (cutHard && !cutShort)
        msg += ` One thing to check before re-filming, because this one may be ours: Auto-trim kept only ${tr.from.toFixed(1)}–${tr.to.toFixed(1)} s of this clip (${tr.how}) and cut ${tr.trimmed.toFixed(1)} s as dead time. Turn off "✂ Auto-trim dead time" and run it again — if the whole clip shows the descent, the window was wrong, not the filming.`;
      throw msg;
    }
    throw "No push-up reps detected — the shoulders never travelled down and back up by a measurable amount. Lower until the elbows pass 90°, keep the whole body in frame, and film from the side.";
  }

  /* Top of each rep: the frame with the straightest elbow before and after the bottom.
     The gate is what makes a rep count; how far past it you go is the lockout score. */
  const shYmin = Math.min(...shY);
  const spans = bottoms.map((b, k) => {
    const a = k === 0 ? 0 : bottoms[k - 1];
    const c = k === bottoms.length - 1 ? n - 1 : bottoms[k + 1];
    const open = { a, b: b - 1 }, close = { a: b + 1, c };
    const best = (w) => {
      let bi = -1, bv = -Infinity;
      for (let i = Math.max(0, w.a); i <= Math.min(n - 1, w.b); i++) if (elbow[i] > bv) { bv = elbow[i]; bi = i; }
      return bi < 0 ? null : { i: bi, v: bv };
    };
    const t0 = best(open), t1 = best(close);
    const top = !t0 ? t1 : !t1 ? t0 : (t0.v >= t1.v ? t0 : t1);
    /* How completely the shoulders come back up at this top, in body lengths (0 = all the way
       to the highest shoulder in the clip). When the arm cannot be read, this is what a
       lockout IS: the body returning to the top of the rep. */
    const topResidual = top ? (shY[top.i] - shYmin) / Lpx : NaN;
    /* onsets, per the method's displacement threshold, measured from this top to the bottom */
    let descT = null, ascT = null;
    if (t0) for (let i = t0.i; i <= b; i++) if (shY[i] - shY[t0.i] >= motion) { descT = i; break; }
    if (t1) for (let i = b; i <= t1.i; i++) if (shY[t1.i] - shY[i] >= motion) { ascT = i; break; }
    return { b, a, c, top, t0, t1, descT, ascT, topResidual };
  }).filter(sp => sp.top);
  if (!spans.length) throw "No push-up reps detected — no lockout was visible between the descents, so no repetition can be bounded.";

  /* ── STEP 5 · measure every rep the way Fig. 4(b) draws it ──────────────── */
  const sd = arr => { const m = avg(arr); return Math.sqrt(avg(arr.map(v => (v - m) ** 2)) || 0); };
  const geom = [];
  for (let k = 0; k < spans.length; k++) {
    const sp = spans[k];
    const s = samples[sp.b].pts;
    const sh = shoMid(samples[sp.b]), hp = mid(s[LM.L_HIP], s[LM.R_HIP]), an = supportOf(samples[sp.b], supKind);
    /* depth, both ways the method reports it: the elbow angle at the bottom, and the
       vertical offset of the shoulder relative to the elbow over body length — what a
       test administrator watches, because a rule about depth is a rule about the BODY
       descending, not about a joint angle. Plus how far the body actually came down. */
    const elbowAt = elbow[sp.b];
    const pSide = samples[sp.b].pts[side === "left" ? LM.L_ELB : LM.R_ELB];
    const shSide = samples[sp.b].pts[side === "left" ? LM.L_SHO : LM.R_SHO];
    const depthBody = Math.abs(pSide.y - shSide.y) / Lpx;
    const dropBody = Number.isFinite(sp.top?.v) ? Math.max(0, (shY[sp.b] - shY[sp.top.i])) / Lpx : null;
    /* the BREAK angle: the departure of the hip-to-support segment from the straight
       extension of the shoulder-to-hip segment. A straight body reads zero whatever the
       body's overall inclination, which is why it is not disturbed by the camera angle. */
    const brk = Math.max(0, 180 - ang(sh, hp, an));
    /* the CHORD OFFSET: the hip's VERTICAL distance from the shoulder-to-support line,
       turned into an angle as atan(offset / body length). Signed, positive DOWNWARD, so
       a sagging hip and a piked one are different answers and not one big number. */
    const chord = (() => {
      const L2 = dist(sh, an) ** 2; if (L2 < 1) return 0;
      const t = ((hp.x - sh.x) * (an.x - sh.x) + (hp.y - sh.y) * (an.y - sh.y)) / L2;
      return Math.atan((hp.y - (sh.y + t * (an.y - sh.y))) / Lpx) * 180 / Math.PI;
    })();
    /* consistency over the whole rep (bottom to bottom): hip wobble is how much the
       shoulder→hip offset moves, shoulder wobble is jerk (second difference), both
       normalised by body length so they respond to wobble and not to how deep you are */
    const offs = [];
    for (let i = Math.max(0, sp.a); i <= Math.min(n - 1, sp.c); i++)
      offs.push((shoMid(samples[i]).y - mid(samples[i].pts[LM.L_HIP], samples[i].pts[LM.R_HIP]).y) / Lpx);
    const hipWobble = offs.length > 3 ? sd(offs) : 0;
    let sw = 0, swN = 0;
    for (let i = Math.max(1, sp.a); i < Math.min(n - 1, sp.c); i++) { sw += Math.abs(shY[i + 1] - 2 * shY[i] + shY[i - 1]); swN++; }
    const shWobble = swN ? sw / swN / Lpx : 0;
    /* one repetition = one top to the next: that is the period a coach counts, and it is
       not inflated by the standing pad at the end of the clip */
    const nx = spans[k + 1];
    const tempo = sp.top && nx && nx.top ? (samples[nx.top.i].t - samples[sp.top.i].t) * kT : null;
    const topElbow = sp.top ? sp.top.v : NaN;
    const bad = [];
    /* An arm that cannot be read cannot fail an arm rule. Both elbow rules need a visible
       arm; when the clip does not give one, the rule that is left is the body line, and the
       report says which part of the rule was not applied rather than judging a guess. */
    if (armReadable && Number.isFinite(topElbow) && topElbow < PUSH_RULE.topGate)
      bad.push(`no lockout: top elbow ${topElbow.toFixed(0)}° under the ${PUSH_RULE.topGate}° gate`);
    if (armReadable && elbowAt > PUSH_RULE.bottomLimit)
      bad.push(`depth: elbow ${elbowAt.toFixed(0)}° over the ${PUSH_RULE.bottomLimit}° bottom limit`);
    /* Body-line rule: the signed pair only - see the PUSH_RULE comment for why an
       unsigned chord limit would be a gate that can never bind. */
    if (chord > PUSH_RULE.sagMax) bad.push(`hip sag ${chord.toFixed(1)}° over the ${PUSH_RULE.sagMax}° limit`);
    if (-chord > PUSH_RULE.pikeMax) bad.push(`hip pike ${(-chord).toFixed(1)}° over the ${PUSH_RULE.pikeMax}° limit`);
    /* how close this rep came to the binding body-line limit (1.0 = exactly at it), so one
       number can rank reps by line quality and the set is judged by its WORST rep */
    const lineWorst = Math.max(Math.max(0, chord) / PUSH_RULE.sagMax, Math.max(0, -chord) / PUSH_RULE.pikeMax);
    geom.push({
      t: samples[sp.b].t, i: sp.b, elbow: elbowAt, topElbow, topT: sp.top ? samples[sp.top.i].t : null,
      depthBody, dropBody, chord, sag: Math.max(0, chord), pike: Math.max(0, -chord), brk, lineWorst,
      topResidual: sp.topResidual,
      hipWobble, shWobble, tempo, asym: Math.abs(elbowL[sp.b] - elbowR[sp.b]),
      descT: sp.descT === null ? null : samples[sp.descT].t, ascT: sp.ascT === null ? null : samples[sp.ascT].t,
      compliant: bad.length === 0, why: bad.join("; ")
    });
  }

  /* ── STEP 6 · score it ──────────────────────────────────────────────────────
     Depth and the body line are what the rule judges, so they carry the most weight.
     Smoothness is the method's composite: hip wobble, shoulder wobble, and the amount
     by which the break angle exceeds its 10° allowance — which never gates a rep. */
  const m_ = (arr, pts) => ramp(med(arr), pts);
  const depthMed = med(geom.map(g => g.elbow)), topMed = med(geom.map(g => g.topElbow).filter(Number.isFinite));
  const worstLine = Math.max(...geom.map(g => g.lineWorst));
  const excess = med(geom.map(g => Math.max(0, g.brk - PUSH_RULE.breakAllow)));
  const symmetry = med(geom.map(g => g.asym));
  /* A set of ONE rep has no period to measure: there is no next top to time to. med() of an
     empty list answers 0, and a report that prints "0.00 s/rep" about a rep it has just timed
     at five seconds is a confident wrong number, so the empty case is left unset and the row
     reads n/a. */
  const tempoVals = geom.map(g => g.tempo).filter(Number.isFinite);
  const tempo = tempoVals.length ? med(tempoVals) : NaN;
  /* Depth, lockout and arm symmetry are ELBOW measures, and when the elbow cannot be read
     they are not scored from a number that happens to be there. Depth then comes from the
     method's own second depth—the body's descent in body lengths—and lockout from how far
     the shoulders return; symmetry, which has no shoulder-only equivalent, is left unscored
     rather than guessed, and its weight goes back into the total. */
  const depthScore = armReadable
    ? m_(geom.map(g => g.elbow), [[80, 100], [92, 97], [105, 88], [115, 62], [130, 34], [150, 12]])
    : ramp(med(geom.map(g => g.dropBody).filter(Number.isFinite)), [[0.05, 18], [0.10, 42], [0.16, 72], [0.24, 92], [0.30, 100]]);
  const lineScore = ramp(worstLine, [[0.15, 100], [0.5, 86], [0.85, 62], [1.0, 42], [1.35, 16]]);
  const smoothScore = Math.round((ramp(med(geom.map(g => g.hipWobble)), [[0.02, 100], [0.05, 82], [0.10, 58], [0.18, 32]]) +
                                  ramp(med(geom.map(g => g.shWobble)), [[0.004, 100], [0.012, 84], [0.03, 58], [0.06, 32]]) +
                                  ramp(excess, [[0, 100], [5, 86], [15, 62], [30, 36]])) / 3);
  const lockScore = armReadable
    ? ramp(topMed, [[120, 34], [145, 62], [160, 84], [172, 100]])
    : ramp(med(geom.map(g => g.topResidual).filter(Number.isFinite)), [[0.005, 100], [0.02, 86], [0.05, 62], [0.10, 34]]);
  const symScore = armReadable ? clamp01(1 - symmetry / 25) * 100 : NaN;
  const tempoScore = Number.isFinite(tempo) ? ramp(tempo, [[0.3, 50], [0.75, 70], [1.1, 100], [4.6, 100], [6, 80], [9, 70]]) : null;
  const subs = {
    "Depth (elbow @ bottom)": Math.round(depthScore),
    "Body line (chord offset)": Math.round(lineScore),
    "Smoothness (wobble + break)": smoothScore,
    "Lockout at top": Math.round(lockScore),
    "Left/right symmetry": Number.isFinite(symScore) ? Math.round(symScore) : null,
    "Tempo control": tempoScore === null ? null : Math.round(tempoScore)
  };
  const parts = [[depthScore, .30], [lineScore, .25], [smoothScore, .15], [lockScore, .10],
                 [Number.isFinite(symScore) ? symScore : 0, Number.isFinite(symScore) ? .10 : 0],
                 [tempoScore ?? 0, tempoScore === null ? 0 : .10]];
  const score = Math.round(parts.reduce((s, pv) => s + pv[0] * pv[1], 0) / parts.reduce((s, pv) => s + pv[1], 0));

  /* ── STEP 7 · the report ─────────────────────────────────────────────────── */
  const medD = med(geom.map(g => g.depthBody)), medDrop = med(geom.map(g => g.dropBody).filter(Number.isFinite));
  const pct = v => (v * 100).toFixed(1) + "% of body length";
  const done = geom.filter(g => g.compliant).length;
  const supportFrac = measured === "knee" ? 0.55 : 0.72;
  /* Work needs a DISTANCE. The old fallback was a MADE-UP 0.65 m of travel:
     a clip whose shoulder never measurably descends got confident joules printed
     directly under a depth row that honestly said n/a. Now travel comes from the
     measured descent or the row withholds. The count is the reps whose descent
     was measured, not every rep the detector waved at, and the row SAYS which. */
  const workReps = geom.filter(g => Number.isFinite(g.dropBody)).length;
  const travelM = Number.isFinite(medDrop) ? medDrop * Lpx / ppm : null;
  const totalWork = travelM === null || workReps === 0 ? null
    : workReps * cfg.bodyweightKg * GRAV * supportFrac * travelM;
  const minutes = (samples.at(-1).t - samples[0].t) * kT / 60;
  const handOff = med(samples.map(s => (mid(s.pts[LM.L_WRI], s.pts[LM.R_WRI]).x - shoMid(s).x) / Lpx));

  /* One row per rep. When the arm cannot be read, the row does not print arm numbers it
     was not judged on — it prints the descent the rep WAS scored on instead. */
  const repsArr = geom.map(g => ({
    t: g.t,
    cells: (armReadable
      ? [`elbow ${g.elbow.toFixed(0)}\u00b0`, `top ${g.topElbow.toFixed(0)}\u00b0`]
      : [`drop ${Number.isFinite(g.dropBody) ? g.dropBody.toFixed(2) : "?"} body-len`,
         `top return ${Number.isFinite(g.topResidual) ? (g.topResidual * 100).toFixed(1) : "?"}%`]).concat([
             `line ${g.chord >= 0 ? "+" : "\u2212"}${Math.abs(g.chord).toFixed(1)}\u00b0 ${Math.abs(g.chord) < 0.5 ? "straight" : g.chord > 0 ? "sag" : "pike"}`,
             `break ${g.brk.toFixed(0)}\u00b0`, Number.isFinite(g.tempo) ? `${g.tempo.toFixed(2)} s/rep` : "\u2014"]),
    compliant: g.compliant, why: g.why
  }));

  const rule = { ...PUSH_RULE, topGateUsed: (cfg.incline ? PUSH_RULE_INCLINE : PUSH_RULE.topGate), support: supKind, scale: Lpx };
  const rep = {
    mode: measured === "knee" ? "Push-up form — knee variation" : "Push-up form", score, subs, rule,
    /* why each n/a is n/a — shown on hover (screen), printed (PDF), exported (txt/CSV context) */
    subNotes: {
      ...(tempoScore === null ? { "Tempo control": "rep timing not detectable in this clip" } : {}),
      ...(Number.isFinite(symScore) ? {} : { "Left/right symmetry": "arms not readable from this view — L/R comparison unjudgeable" })
    },
    metrics: [
      ...trimMetrics(),
      ["Position", measured === "knee" ? "Knee variation" : "Standard (toes)",
        cfg.variant === "auto" ? "auto-detected — it changes the ruler and the load, not just the label" : "user filter"],
      ["Measured on", side === "left" ? "left side" : "right side",
        `higher mean landmark confidence (${sideConf.left.toFixed(2)} vs ${sideConf.right.toFixed(2)}) — the method measures ONE side; averaging a guessed arm in would invent one`],
      ["Reps detected", String(geom.length), `${done} met the rule` + (done < geom.length ? " — see the breakdown" : "")],
      ["Elbow angle @ bottom", `${depthMed.toFixed(0)}\u00b0`, armReadable
        ? `rule: ${PUSH_RULE.bottomLimit}\u00b0 or lower` + (depthMed <= PUSH_RULE.bottomLimit ? " \u2713" : "")
        : `NOT APPLIED \u2014 neither arm folds measurably here (${armSpread.toFixed(0)}\u00b0 of movement across the whole set), so this rule would judge a guess. Depth was scored on how far the BODY descends instead`],
      ["Elbow angle @ top", `${topMed.toFixed(0)}\u00b0`, armReadable
        ? `rule: the ${PUSH_RULE.topGate}\u00b0 extension gate` + (topMed >= PUSH_RULE.topGate ? " \u2713" : "")
        : `NOT APPLIED \u2014 same reason; the lockout was scored on how far the shoulders return to the top of the rep`],
      ["Depth — shoulder drop", Number.isFinite(medDrop) ? medDrop.toFixed(2) + " body-lengths" : "n/a",
        "what an administrator watches: the BODY descends, not the joint angle (Fig. 4(b))"],
      ["Depth — shoulder @ bottom", medD.toFixed(2) + " body-lengths", "the method's second depth: shoulder relative to the elbow, over body length"],
      ["Body line (chord offset)", `${worstSide(geom).chord >= 0 ? "+" : "\u2212"}${Math.abs(worstLineChord(geom)).toFixed(1)}\u00b0 ` +
        (worstLineChord(geom) > 0 ? "sag" : worstLineChord(geom) < 0 ? "pike" : "straight"),
        `signed, + = sag / \u2212 = pike \u00b7 limits ${PUSH_RULE.sagMax}\u00b0 sag, ${PUSH_RULE.pikeMax}\u00b0 pike`],
      ["Break angle @ hip", `${med(geom.map(g => g.brk)).toFixed(0)}\u00b0`,
        `straight reads 0\u00b0 · the ${PUSH_RULE.breakAllow}\u00b0 allowance enters the SMOOTHNESS score only, never the pass rule`],
      ["Hip wobble", pct(med(geom.map(g => g.hipWobble))), "SD of the shoulder\u2192hip offset across the rep"],
      ["Shoulder wobble", pct(med(geom.map(g => g.shWobble))), "mean absolute second difference — jerk, not excursion"],
      ["L/R elbow asymmetry", armReadable ? `${symmetry.toFixed(0)}\u00b0` : "n/a", armReadable
        ? (side === "left" ? "right side vs measured side" : "left side vs measured side")
        : "NOT MEASURED \u2014 the second arm is not readable in this clip, and a difference between a real arm and an unmeasured one is not a measurement. Its weight goes back into the other five sub-scores"],
      ["Rep tempo", Number.isFinite(tempo) ? `${tempo.toFixed(2)} s/rep` : "n/a", ""],
      ["Hand vs shoulder", pct(handOff), "front-view only — see note"],
      ["Est. total work", totalWork === null ? "n/a" : `${(totalWork / 1000).toFixed(2)} kJ`,
        totalWork === null ? "withheld — the shoulder never measurably descends in this clip - there is no travel distance to do work over, and a guessed distance would print guessed joules"
          : `${Math.round(totalWork / (Math.max(minutes, .01) * 60))} W avg · over ${workReps}${workReps < geom.length ? ` of ${geom.length} detected` : ""} rep${workReps === 1 ? "" : "s"} whose descent was measured${workReps === 1 ? " — one repetition carries the whole figure" : ""} · the one quantity that needs the stature scale, and a supported-mass fraction from the push-up literature (${Math.round(supportFrac * 100)}% of body weight) - derived work, not measured force`]
    ]
  };
  rep.perspective = pushPerspective(geom.length, depthMed, cfg, measured, rule, armReadable);
  /* Cue → frame. Each piece of advice is pinned to the rep it is ABOUT, and a rep that
     has already illustrated one point is skipped for the next, so the report gets several
     distinct snapshots — a sag shown on the rep that sagged, not the same bottom for all. */
  const pickedT = [];
  const worst = (key, worse = 1) => {
    const arr = geom.filter(g => Number.isFinite(g[key])).sort((a, b) => (b[key] - a[key]) * worse);
    const pick = arr.find(g => pickedT.every(t => Math.abs(t - g.t) > 0.35)) || arr[0];
    if (pick) pickedT.push(pick.t);
    return pick || null;
  };
  const worstDepth = worst("elbow"), sagR = worst("sag"), pikeR = worst("pike");
  const wobR = worst("hipWobble"), lowTop = worst("topElbow", -1), asymR = worst("asym");
  const fastRep = worst("tempo", -1) || worstDepth;
  rep.ev = {
    bottomT: worstDepth.t, topT: lowTop?.topT ?? lowTop?.t ?? null, sagT: sagR?.t ?? null,
    pikeT: pikeR?.t ?? null, wobbleT: wobR?.t ?? null, tempoT: fastRep?.t ?? worstDepth.t,
    asymT: asymR?.t ?? null
  };
  rep.feedback = pushFeedback({
    geom, depthMed, topMed, worstLine, symmetry, tempo, handOff, repN: geom.length, score, cfg,
    measured, variant, lineName: `Shoulder\u2013hip\u2013${supKind}`, rule, armReadable, armSpread,
    sag: sagR, pike: pikeR, wob: wobR, lowTop, fastRep
  });
  const AREA_REP = { Depth: worstDepth, Smoothness: wobR, Symmetry: armReadable ? asymR : null,
                     Position: worstDepth, Tempo: fastRep,
                     Lockout: lowTop && { t: lowTop.topT ?? lowTop.t },
                     "Body line": (sagR && (!pikeR || sagR.lineWorst >= pikeR.lineWorst)) ? sagR : (pikeR || sagR) };
  rep.feedback.forEach(f => { if (f.t === undefined) f.t = AREA_REP[f.area]?.t ?? null; });
  /* what the graphs are drawn from: the trace the RULE was judged on (one side), the
     shoulder-height signal the reps were placed on, the ruler, and every rep's measures */
  rep.geom = {
    side, sideConf, Lpx, scaleName: `shoulder\u2192${supKind} (median, pixels)`, support: supKind,
    armReadable, armSpread,
    bottoms: geom.map(g => g.t), tops: geom.map(g => g.topT), per: geom,
    elbowTrace: elbow, shTrace: shY, motion
  };
  rep.reps = repsArr;
  return rep;
}

/* Every shoulder dip the trace contains, and how deep each one REALLY is.

   Depth is measured from the TOP the body came down from, not from the highest shoulder
   within a fixed ±0.45 s. The fixed window only works when a rep turns around faster than
   that, and a controlled tempo — down over 2.5 s, up over 2.5 s, which is what push-up
   coaching actually asks for — never gets 0.45 s to turn in. On a real clip that read a
   197 px descent as 19 px and reported "no push-up reps detected" to an athlete who had done
   one clean rep; the trace, not the theory, is what sent this back to be redrawn.

   So: from the bottom, walk each way until the shoulder starts coming DOWN again (that is the
   next rep) or the walk runs out, and the dip is credited with the drop from the LOWER of the
   two tops found that way — the smaller of the two round trips, never the bigger. That is also
   what makes drift unable to buy a rep: an athlete who slides forward as she fatigues, or a
   camera that sags, tilts the trace, and a tilted trace always leaves one side's top close to
   the bottom it is being measured against, so a monotone slide credits ~0 px no matter how far
   the body travelled. Only a body that really came down AND back up registers. */
function shoulderDips(shY, dt) {
  const n = shY.length;
  const rMax = Math.max(10, Math.round(2.5 / Math.max(1e-3, dt)));   // the slowest rep worth finding
  const hold = Math.max(2, Math.round(0.5 / Math.max(1e-3, dt)));    // this long at the top is the top
  const rng = n ? Math.max(...shY) - Math.min(...shY) : 0;
  const col = Math.max(0.5, 0.02 * rng);      // how far the shoulder has to come back down
                                              // before the walk agrees the next rep has begun
  const out = [];
  for (let i = 1; i < n - 1; i++) {
    if (!(shY[i] >= shY[i - 1] && shY[i] >= shY[i + 1])) continue;
    /* Walk each way from the bottom. `*Min` is the top on that side (the highest shoulder
       before the body came down here); `*Top` reaches a little further, to the last frame that
       was still up there, because that is where the rep — and the arm's straight angle —
       begins. The walk stops once the body has SAT there for half a second: without that it
       runs the full 2.5 s across standing frames and the window keeps dead time it was meant
       to cut. */
    let lMin = shY[i], lTop = i, held = 0;
    for (let j = i - 1, k = 0; j >= 0 && k < rMax; j--, k++) {
      if (shY[j] < lMin) { lMin = shY[j]; lTop = j; held = 0; }
      else if (shY[j] >= lMin + col) break;
      else { lTop = j; if (++held > hold) break; }
    }
    let rMin = shY[i], rTop = i; held = 0;
    for (let j = i + 1, k = 0; j < n && k < rMax; j++, k++) {
      if (shY[j] < rMin) { rMin = shY[j]; rTop = j; held = 0; }
      else if (shY[j] >= rMin + col) break;
      else { rTop = j; if (++held > hold) break; }
    }
    out.push({ i, prom: shY[i] - Math.max(lMin, rMin), from: lTop, to: rTop });
  }
  return out;
}
/* The depths alone, for learning how deep THIS athlete's reps are */
function dipProminences(shY, dt) {
  return shoulderDips(shY, dt).map(d => d.prom);
}
/* Bottoms: the extrema of the smoothed shoulder height that are really reps. A candidate
   must clear the method's displacement threshold, so a plank hold or a walk across the mat
   produces no reps instead of imaginary ones. Where the arm CAN be read, an arm that never
   folded disqualifies a dip; where it cannot, the body being floor-shaped is what counts.
   (opts is read inside the body, not in the signature: the test rig extracts this function
   by counting braces from the first `{` it sees, and a default object literal is a trap.) */
function findShoulderBottoms(shY, motion, dt, elbow, opts) {
  const opt = opts || {};
  const armReadable = opt.armReadable !== false;
  const flatAt = typeof opt.flatAt === "function" ? opt.flatAt : null;
  const n = shY.length, half = Math.max(3, Math.round(0.45 / Math.max(1e-3, dt)));
  const out = [];
  for (const d of shoulderDips(shY, dt)) {
    if (d.prom < motion) continue;                          // never really went down
    /* Does an arm fold across the rep's OWN span — top, bottom, back to a top? The first
       version looked 0.25 s either side of the bottom, and at a bottom the elbow is standing
       still: a real 101° fold measured 4° there and the rep was thrown out. The fold belongs
       to the whole rep, so it is measured over the whole rep. */
    const span = elbow.slice(Math.max(0, d.from), Math.min(n, d.to + 1));
    const fold = span.length ? Math.max(...span) - Math.min(...span) : 0;
    if (armReadable ? fold < 15 : !(flatAt ? flatAt(d.i) : true)) continue;
    if (out.length && d.i - out.at(-1) < half) { if (shY[d.i] > shY[out.at(-1)]) out[out.length - 1] = d.i; continue; }
    out.push(d.i);
  }
  return out;
}
/* A coarse elbow-minimum pass, used only to find the working frames to clean and to
   decide the position (standard vs knees) before the real segmentation runs. */
function roughBottoms(samples, elbow, n) {
  const out = [];
  for (let i = 2; i < n - 2; i++)
    if (elbow[i] < 110 && elbow[i] <= elbow[i - 1] && elbow[i] <= elbow[i + 1] &&
        (out.length === 0 || i - out.at(-1) > 4)) out.push(i);
  return out;
}
/* the rep whose body line is furthest from straight, with its sign, for the metric row */
function worstSide(geom) {
  return geom.reduce((b, g) => (b === null || Math.abs(g.chord) > Math.abs(b.chord) ? g : b), { chord: 0 });
}
function worstLineChord(geom) { return worstSide(geom).chord; }

function pushPerspective(reps, depth, cfg, variant, rule = PUSH_RULE, armReadable = true) {
  const rows = [];
  const fit = {
    beginner: "average untrained adult manages 5–10 half-depth push-ups",
    recreational: "regular gym-goers: 15–25 full-depth reps",
    advanced: "trained athletes: 30–50+ strict reps",
    elite: "military/elite fitness standards: 60–100+ in a set"
  };
  rows.push({ tier: "rule", txt:
    `THE RULE THIS SCORE APPLIES (the method's own numbers, so the verdict is auditable): counted as a rep only if ` +
    `the elbow reaches the ${rule.topGate}\u00b0 extension gate at a top, the elbow comes to ${rule.bottomLimit}\u00b0 or lower at the bottom, ` +
    `and the hip breaks no more than ${rule.sagMax}\u00b0 toward sag or ${rule.pikeMax}\u00b0 toward pike from the shoulder\u2192${rule.support} line. The break angle at the hip does NOT gate a rep: its ${rule.breakAllow}\u00b0 allowance feeds the ` +
    `smoothness score only. Every length is a ratio of the median shoulder\u2192${rule.support} distance in the frame, so no push-up ` +
    `number here depends on how far the camera stood or on the stature typed in.` +
    (armReadable ? "" :
     ` IN THIS CLIP the two elbow rules could NOT be checked \u2014 neither arm folds measurably \u2014 so the verdict below rests on the ` +
     `body line, the wobbles and the tempo, and depth and lockout were judged on how far the BODY travels instead.`) });
  rows.push({ tier: "info", txt: !armReadable
    ? `Benchmark — ${fit[cfg.level]}. You performed ${reps} counted rep(s); the set was judged on how far the body descends rather than on an elbow angle, because this clip does not let the arm be read.`
    : `Benchmark — ${fit[cfg.level]}. You performed ${reps} counted rep(s)${depth > rule.bottomLimit ? `, at a bottom elbow angle of ${depth.toFixed(0)}\u00b0 — short of the ${rule.bottomLimit}\u00b0 the rule asks for` : ` at ${depth.toFixed(0)}\u00b0 elbow, inside the rule — the depth is what separates a 'push-up' from a *training* push-up`}.` });
  if (variant === "knee") rows.push({ tier: "info", txt: `The knee variation loads the arms with roughly 50–55% of bodyweight (standard ≈ 65%) and is measured against the shoulder→knee line, so knee-rep counts do not compare directly against toes-back standards — grade the position on how rigid that line stays, not on the number.` });
  else rows.push({ tier: "info", txt: `Perspective for the average person: push-up capacity is one of the strongest simple markers of cardiovascular & functional fitness on record (a 2019 Harvard study: men doing 40+ push-ups had dramatically lower cardiac-event risk). It's also the safest upper-body exercise you can do anywhere.` });
  rows.push({ tier: "info", txt: `For lifters: full-ROM push-ups build the scapular control and lower-back bracing that carry into bench press and overhead press. Quality reps with a rigid plank beat double the sloppy count.` });
  return rows;
}

function pushFeedback(m) {
  const F = [];
  const add = (level, area, tip) => F.push({ level, area, tip });
  const knee = m.measured === "knee", R = m.rule;

  if (m.cfg.variant === "standard" && knee)
    add("info", "Position", `You filtered for Standard (toes), but this clip shows the knee variation — it was measured against the shoulder→knee line so the flags stay honest. Switch Position to Auto (or Knee) if that matches what you did.`);
  if (m.cfg.variant === "knee" && !knee)
    add("info", "Position", `You filtered for the knee variation, but the legs look straight through this clip — it was analyzed as standard. Re-check the video, or switch Position to Auto.`);

  /* depth — the rule's own number, quoted (or, when the arm cannot be read, the descent) */
  const ARMs = m.armReadable !== false;
  const dropTxt = (() => { const d = med(m.geom.map(g => g.dropBody).filter(Number.isFinite));
                           return Number.isFinite(d) ? d.toFixed(2) + " body-lengths" : "an unmeasurable distance"; })();
  if (!ARMs) {
    const d = med(m.geom.map(g => g.dropBody).filter(Number.isFinite));
    if (Number.isFinite(d) && d < 0.16)
      add("ok", "Depth", `Neither arm folds measurably in this clip, so depth was judged the way a test administrator watches it — by how far the BODY comes down: about ${dropTxt} of shoulder-to-support length. That is short of a full rep (a chest-a-fist-off descent is roughly 0.30), and the two elbow rules were left unapplied rather than guessed. Lower until the chest is a fist off the floor; a clip shot a little higher and to the side would also let the arms be read.`);
    else
      add("good", "Depth", `The body descends about ${dropTxt} of shoulder-to-support length — a full descent. The arm could not be read in this clip, so the ${R.bottomLimit}\u00b0 elbow rule was left unapplied rather than judged on a guessed joint angle; the body line and the wobbles carry the rating.`);
  }
  else if (m.depthMed > R.bottomLimit + 20) add("bad", "Depth", `The elbow only reaches ${m.depthMed.toFixed(0)}° — ${Math.round(m.depthMed - R.bottomLimit)}° short of the ${R.bottomLimit}° this rule counts, and the body has only come down ${dropTxt}. Half reps build half muscle: lower until the chest is a fist off the floor. Can't hold a flat line that deep yet? Do incline push-ups on a bench and progress down weekly.`);
  else if (m.depthMed > R.bottomLimit) add("ok", "Depth", `Bottom elbow ${m.depthMed.toFixed(0)}° — a few degrees shy of the ${R.bottomLimit}° the rule counts, which is why those reps are listed as not meeting it. One centimetre per week and the rep passes.`);
  else add("good", "Depth", `Full depth: ${m.depthMed.toFixed(0)}° elbows, inside the ${R.bottomLimit}° rule, with the body coming down about ${med(m.geom.map(g => g.dropBody).filter(Number.isFinite)).toFixed(2)} body-lengths — that descent, not the joint angle, is what a test administrator watches.`);

  /* the body line — signed, so the advice matches the fault */
  const sag = m.sag && m.sag.sag > 0.5 ? m.sag : null, pike = m.pike && m.pike.pike > 0.5 ? m.pike : null;
  if (sag && sag.sag > R.sagMax) add("bad", "Body line", `The hips drop ${sag.sag.toFixed(1)}° BELOW the shoulder→${m.lineName.split("–").pop()} line on the worst rep — over the ${R.sagMax}° this rule allows (that is what "banana back" measures). The lumbar spine is taking load the arms should. Fix: squeeze the glutes hard and brace before the descent, then shorten the set — 6 reps with the line locked beat 20 saggy ones, and regress to the knee position until the line holds.`);
  else if (sag) add("warn", "Body line", `Hips ${sag.sag.toFixed(1)}° below the line on the worst rep — legal under ${R.sagMax}°, but a sag that grows rep to rep is the core fatiguing first. End the set when it appears, or split into three shorter sets.`);
  if (pike && pike.pike > R.pikeMax) add("bad", "Body line", `This one pikes rather than sags: the hips sit ${pike.pike.toFixed(1)}° ABOVE the shoulder→${m.lineName.split("–").pop()} line, past the ${R.pikeMax}° allowance, which is the body routing the work away from the chest and onto the front of the shoulder. Press the hips forward into the line — the same cue as a hollow-body hold — and check the hands aren't too far ahead of the shoulders.`);
  else if (pike) add("warn", "Body line", `Slight pike (${pike.pike.toFixed(1)}° above the line). Under the ${R.pikeMax}° limit, but it shortens the chest's range: think ribs down, hips in line with the shoulders.`);
  if (!sag && !pike) add("good", "Body line", `Textbook line: worst rep only ${Math.abs(worstLineChord(m.geom)).toFixed(1)}° off the shoulder→${m.lineName.split("–").pop()} chord, well inside the \u00b1${R.sagMax}\u00b0 sag/pike allowance. Ear–shoulder–hip–support stayed one straight line — that rigidity is the whole point of the push-up.`);

  /* smoothness: the two wobbles + the break angle's allowance, exactly as the method composes them */
  const hb = med(m.geom.map(g => g.hipWobble)), sw = med(m.geom.map(g => g.shWobble));
  const ex = med(m.geom.map(g => Math.max(0, g.brk - R.breakAllow)));
  if (ex > 5) add("warn", "Smoothness", `The hip angle breaks ${ex.toFixed(0)}° past its ${R.breakAllow}° allowance at the bottom even though the chord offset stayed legal — the body hinges at the waist for a moment mid-rep. It costs smoothness, not the rep count. Move slower through the bottom: 2 s down, brief pause, drive up.`);
  if (sw > 0.012) add("warn", "Smoothness", `Shoulder wobble ${(sw * 100).toFixed(1)}% of body length — the descent is jerky rather than controlled (this measure is the second difference of the shoulder's height, so it sees jitter, not depth). Own the lowering; the eccentric is where most of the strength signal comes from.`);
  if (hb > 0.05) add("warn", "Smoothness", `Hip wobble ${(hb * 100).toFixed(1)}% of body length — the shoulder-to-hip offset moves around inside the rep, which is the brace coming and going. One breath down, one breath up, ribs and glutes set before the first rep.`);
  if (ex <= 5 && sw <= 0.012 && hb <= 0.05) add("good", "Smoothness", `Quiet reps: hip wobble ${(hb * 100).toFixed(1)}% and shoulder wobble ${(sw * 100).toFixed(1)}% of body length, break angle inside its ${R.breakAllow}° allowance. Smooth is what a controlled push-up looks like on a graph.`);

  if (!ARMs) {
    const res = med(m.geom.map(g => g.topResidual).filter(Number.isFinite));
    if (Number.isFinite(res) && res > 0.05)
      add("ok", "Lockout", `The arm could not be read here, so the ${R.topGate}\u00b0 extension gate was not applied. What was measured is the shoulder's return to the top of the rep: it stops about ${(res * 100).toFixed(1)}% of a body length below the highest shoulder in the clip, which is an unfinished rep however the elbow reads. Push the floor away until the arms are straight and the shoulders round slightly forward.`);
    else
      add("good", "Lockout", `Shoulders return to the top of the rep on every rep (within ${Number.isFinite(res) ? (res * 100).toFixed(1) : "0"}% of a body length of the clip's highest point). The elbow gate itself was not applied — the arm was not readable in this clip.`);
  }
  else if (m.topMed < R.topGate) add("ok", "Lockout", `The elbow only reaches ${m.topMed.toFixed(0)}° at the top — under the ${R.topGate}° gate that places a rep's top, which is why reps are flagged for it. Push the floor away until the arms click straight and the shoulders round slightly forward: full lockout completes the serratus work.`);

  if (!ARMs) add("info", "Symmetry", `Left/right symmetry is NOT MEASURED in this clip: it needs both arms, and floor work hides one behind the torso. The rating therefore scores five sub-scores instead of six, with symmetry's weight folded back into them — a measured side and an unguessed one would otherwise cancel each other into a flattering number. Film from a little further to the side and the arm becomes readable.`);
  else if (m.symmetry > 15) add("warn", "Symmetry", `The two arms differed by ${m.symmetry.toFixed(0)}° at the bottom — one side is doing more work. Check which side drifts; add slow unilateral-weight (shift the chest toward one arm) push-ups, and re-test from the opposite camera side to rule out perspective error, since the measured side is the one the rule uses.`);
  else add("good", "Symmetry", `Both arms worked evenly (${m.symmetry.toFixed(0)}° difference between the measured side and the other).`);

  if (Number.isFinite(m.tempo) && m.tempo < 0.8) add("warn", "Tempo", `${m.tempo.toFixed(2)} s/rep is a bounce, not a rep. Own the descent: 2 s down, a centimetre pause at the bottom, explode up.`);
  else if (Number.isFinite(m.tempo)) add("good", "Tempo", `Controlled ${m.tempo.toFixed(2)} s tempo — quality cadence.`);

  add("info", "Hand & head position", `Hands sit ${(m.handOff * 100).toFixed(0)}% of body length from the shoulder line (only meaningful on a front-view clip; a side view cannot judge it). Rule of thumb: hands just outside shoulder width, fingers forward, thumbs near chest line. Head neutral — eyes on a spot about 30 cm ahead of the hands, chin tucked; don't drop the head toward the floor or crane the neck forward.`);
  add("info", "Elbow path & what this camera cannot see", `Keep elbows at ~20–45° from the torso (arrow shape); flaring to a 'T' loads the shoulder capsule. The sagittal view measures depth and the body line, so elbow flare, hand rotation and pelvic tilt stay unmeasured — film a front clip to audit those.`);
  if (knee) add("info", "Progression", `The knee variation is the right regression while the line holds: when 12–15 knee reps pass every rule with nothing to fix, move the same set to the toes — the count restarts, the standard does not.`);
  return F;
}

function setProgress(p, txt) {
  $("progressWrap").classList.remove("hidden");
  $("progressBar").style.width = (p * 100).toFixed(1) + "%";
  if (txt) $("progressText").textContent = txt;
  if (p >= 1) setTimeout(() => $("progressWrap").classList.add("hidden"), 600);
}
const status = (t, bad) => { statusMsg.textContent = t; statusMsg.style.color = bad ? "#ff6b6b" : ""; };

/* =========================================================
   SESSION HISTORY — Task 6 (local provenance, trends)
   Sessions save to localStorage on this device only — the app still
   uploads nothing. Every entry carries the full setup (view, position
   filter, calibration, fps, model & app version) so a later comparison
   can disclose when the sessions were NOT equivalent.
========================================================= */
/* ── What a score is worth comparing to ────────────────────────────────────────
   The scoring rule set gets its OWN version, separate from the app build. What makes
   one score comparable to another is the thresholds, weights, bands and pass rules
   behind it, and those can change while the code around them does not — or the other
   way round: 0.9.0 changed how honesty was displayed without touching a single
   threshold, which a "rules changed?" question would have answered wrong. Stored as
   prov.rules with every session and REQUIRED to match before two scores are compared,
   so "the score dropped 12 points" can never silently mean "the ruler changed". */
const RULES_VERSION = "rules-0.9.6";

/* The footer build line used to be typed by hand and drifted two releases behind the
   code — enough to make a shipped change look unshipped. Written from APP_VERSION now,
   so it cannot go stale again. */
{
  const buildLine = document.querySelector("footer .build");
  if (buildLine) buildLine.textContent = `build v${APP_VERSION.split(" · ")[0]} · ${APP_VERSION.split(" · ")[1] || ""} · scoring rules ${RULES_VERSION} (declared rep count scopes EVERY sub-score; unreadable-arm depth fallback reads deeper-is-better; ½ and ¼-speed files convert per their labels) · height methods A/B + agreement check, with the closed-form takeoff-clearance correction applied on the Jump tab and deliberately not yet on Burpee · athlete-confirmed takeoff/landing, per-mark ✕ reset · rep tests report a rep COUNT, never a /100 grade · local history + CSV record · raw trial export (numeric height block + per-rep rows) · landing knees L/R reported, never scored · per-task filming guidance · failure ledger · track time recorded · sampling to 240 fps · auto-trim ✂`;
}

/* A deliberately COARSE device/browser tag. The verification plan asks for the same
   clips to be run on several devices and browsers, and two sessions should not compare
   as equivalent when the decoder behind them differs; a finer fingerprint would change
   on every browser update and make nothing comparable. */
function deviceTag() {
  try {
    const ua = navigator.userAgent || "";
    const br = /Edg\//.test(ua) ? "Edge" : /OPR\//.test(ua) ? "Opera" : /Firefox\//.test(ua) ? "Firefox"
      : /Chrome\//.test(ua) ? "Chrome" : /Safari\//.test(ua) ? "Safari" : "browser";
    const os = /iPhone|iPad|iPod/.test(ua) ? "iOS" : /Android/.test(ua) ? "Android"
      : /Windows/.test(ua) ? "Windows" : /Mac OS X/.test(ua) ? "macOS" : /Linux/.test(ua) ? "Linux" : "?";
    return `${br}/${os}`;
  } catch { return "?"; }
}

/* Calendar day of a stored session, in local time. Old records only carry `id` (epoch
   ms) and a locale-formatted `date` string, so the id is what makes them groupable. */
function sessionDay(x) {
  const d = new Date(x?.day ? Date.parse(x.day + "T12:00:00") : (x?.id ?? Date.now()));
  if (!Number.isFinite(+d)) return "?";
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

/* A provenance difference that came from the app itself, not from the athlete, the
   camera or the clip. */
const isBuildDiff = d => /^app version: |^scoring rules: /.test(d);

/* Repeat-day repeatability — the workbook's acceptance check is that change labels
   "reflect measured repeatability", so the yardstick is measured rather than assumed:
   this athlete's own graded attempts of the SAME test in the SAME setup, on different
   calendar days. Typical error (TE) is the within-subject SD of those scores; two
   measurements of the same thing differ by up to 1.96·√2·TE with 95% probability, so
   that product is the smallest change worth believing (smallest detectable change).
   Returns null-ish fields until at least two DAYS exist — one day of repeats measures
   re-run noise, which Run stability already reports separately. */
function repeatability(sessions, mode, prov0, current) {
  const kept = [];
  for (const x of sessions || []) {
    if (x.mode !== mode || !Number.isFinite(x.score)) continue;
    if (provDiffs(x.prov, prov0).filter(d => !isBuildDiff(d)).length) continue;   // a different ruler, not a repeat
    kept.push({ score: x.score, day: sessionDay(x) });
  }
  if (Number.isFinite(current)) kept.push({ score: current, day: sessionDay({}) });
  const scores = kept.map(k => k.score), days = new Set(kept.map(k => k.day));
  if (scores.length < 2 || days.size < 2) return { n: scores.length, days: days.size, te: null, sdc95: null };
  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  const te = Math.sqrt(scores.reduce((a, b) => a + (b - mean) ** 2, 0) / (scores.length - 1));
  return { n: scores.length, days: days.size, te, sdc95: 1.96 * Math.SQRT2 * te };
}

/* The exportable result record. A report is a picture of one attempt; this is the
   machine-readable ledger of all of them, with every column the verification plan
   needs to tell a real change from a different rule set, a different calibration or a
   different phone — including the attempts that earned no grade. */
function sessionsCsv(sessions) {
  const cell = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const subKeys = [...new Set((sessions || []).flatMap(x => Object.keys(x.subs || {})))];
  const head = ["date", "mode", "score", "reason (blank score = analyzed, not graded)", "video", "reps counted", "processing time (this machine)"]
    .concat(Object.values(PROV_LABEL)).concat(subKeys.map(k => "sub-score: " + k))
    .concat(["key metrics", "event frames (clip s)", "timestamp (UTC, sortable)"]);
  const rows = (sessions || []).map(x => [x.date ?? "", x.mode ?? "", x.score ?? "", x.why ?? "", x.file ?? "", x.reps ?? "", x.proc ?? ""]
    .concat(Object.keys(PROV_LABEL).map(k => x.prov?.[k] ?? ""))
    .concat(subKeys.map(k => x.subs?.[k] ?? ""))
    .concat([(x.key || []).join(" | "), x.ev ?? "", x.iso ?? ""]));
  const meta = [
    `JumpLab session record - ${(sessions || []).length} sessions, exported ${new Date().toLocaleString()}`,
    `app ${APP_VERSION} · scoring rules ${RULES_VERSION} · this file came off this device only (localStorage "${SESSIONS_KEY}") and nothing was uploaded`,
    `a blank score means the attempt was analyzed and NOT graded; the reason column says why. A blank score is not a zero. "event frames" are the clip-seconds the height was timed between; "measurement thresholds" names the clearance line and agreement bands that produced the number.`,
    `compare rows only where the setup columns match; a row whose "scoring rules" or "app version" differs was measured by a different ruler.`
  ];
  return "\ufeff" + meta.map(m => cell(m)).join("\r\n") + "\r\n" + [head, ...rows].map(r => r.map(cell).join(",")).join("\r\n");
}

const SESSIONS_KEY = "jumplab.sessions.v1";
let videoName = null;   // file name of the loaded clip — identifies repeat runs of the same video
/* Pose-data cache: the expensive pass is landmarking, not arithmetic. Re-analyzing
   the same clip with the same capture settings reuses the landmarks already
   tracked, so pressing Analyze twice CANNOT produce two different scores — the
   inconsistency came from re-tracking the clip afresh every press, and decoder
   timing makes two trackers differ by pixels. A fresh capture stays available:
   tick "Re-track pose". */
let poseCache = null;   // { key, samples, info }
const loadSessions = () => { try { return JSON.parse(localStorage.getItem(SESSIONS_KEY)) || []; } catch { return []; } };
const PROV_LABEL = { view: "camera view", viewDet: "auto-detected view", variant: "position filter", level: "athlete level", sport: "sport focus", heightCm: "calibration height", bwLb: "bodyweight", repsDeclared: "declared rep count", fpsSrc: "source fps", fpsEff: "sampling fps", model: "pose model", rules: "scoring rules", device: "device & browser", app: "app version", thr: "measurement thresholds" };
function provDiffs(a, b) {
  return Object.keys(PROV_LABEL)
    .filter(k => (a?.[k] ?? null) !== (b?.[k] ?? null))
    .map(k => `${PROV_LABEL[k]}: ${b?.[k] ?? "?"} → ${a?.[k] ?? "?"}`);
}
function currentProv(rep = lastReport) {
  return {
    /* Everything that could have changed the ruler, per workbook Task 6: the model, the
       rule set, the device, the view the athlete chose AND the view the clip turned out
       to be, the calibration height, and both frame rates. The numeric thresholds the
       height was timed against ride along as text, so a row's ruler is readable without
       the source — the clearance line is per-athlete (scales with entered height), the
       A/B agreement band and flight window are rule-set constants. */
    app: APP_VERSION, model: MODEL_NAME, rules: RULES_VERSION, device: deviceTag(),
    view: lastCfg?.view ?? null, variant: lastCfg?.variant ?? null, level: lastCfg?.level ?? null,
    viewDet: lastCfg?.viewDetected ?? null,
    sport: lastCfg?.sport ?? null, heightCm: lastCfg ? Math.round(lastCfg.heightCm) : null,
    bwLb: lastCfg ? Math.round(kgToLb(lastCfg.bodyweightKg)) : null, repsDeclared: lastCfg?.repsDeclared ?? null,   // a declared-count grade and a detected-count grade are different rulers — never compare them silently
    fpsSrc: samplesInfo?.source ?? null, fpsEff: samplesInfo?.effective ?? null,
    thr: `A/B band 0.45–2.2 · flight window 0.10–1.20 s${rep?.thrCm ? ` · clearance line ${(+rep.thrCm).toFixed(1)} cm` : ""}`
  };
}
function saveSession(rep) {
  const rec = {
    /* An attempt that earned no grade is still an attempt: the verification plan asks
       for EVERY trial to be included, so it is stored — as a blank score plus the
       reason, never as a 0, which would read as the worst jump ever thrown. */
    id: Date.now(), date: new Date().toLocaleString(), mode: rep.mode,
    score: rep.score ?? null, why: rep.score == null ? (rep.noGrade || "no grade — measurement unavailable") : null,
    file: videoName,   // repeat-run matching for the Run stability readout
    /* Sub-scores are stored, not just the composite: when two runs of (what the
       user believes is) the same set disagree, the composite delta is useless —
       what matters is WHICH component moved and by how much. Without this the
       evidence is thrown away and the disagreement can never be diagnosed. */
    subs: rep.subs,
    /* On a rep test the number worth keeping is the one the headline printed — counted
       reps — not the chains the detector attempted, which includes reps that began
       after the clock. Everywhere else the array length IS the rep count. */
    reps: rep.test ? rep.test.count : (Array.isArray(rep.reps) ? rep.reps.length : null),
    /* Event frames travel with the record (workbook verification plan): the takeoff,
       landing and apex clip-seconds are what the height was timed between, so a rater
       can be pointed at the exact frames without the app being open. */
    ev: rep.ev ? Object.entries(rep.ev).filter(([, v]) => Number.isFinite(+v))
      .map(([k, v]) => `${k.replace(/T$/, "")}@${(+v).toFixed(3)}s`).join(" | ") : "",
    iso: new Date().toISOString(),   // sortable UTC stamp, the companion to the locale string in `date`
    /* Processing time per device class (TODO[ENG-04]): the track column is the
       landmarking pass on this machine, the total includes decoding, scoring and
       report build — the number a school needs before trusting a class period. */
    proc: samplesInfo?.trackMs != null
      ? `${(samplesInfo.trackMs / 1000).toFixed(1)} s track${rep.procMs != null ? ` / ${(rep.procMs / 1000).toFixed(1)} s total` : ""}`
      : "",
    key: rep.metrics
      .filter(([k]) => /^(Jump height \(scored\)|Height A|Height B|Position|Reps detected|Elbow angle @ bottom|Hip line deviation|Knee angle @ bottom|Descent time|Reps completed \(scored\)|Pace$|Pace \(reps\/min\))/.test(k))
      .slice(0, 4).map(([k, v]) => `${k}: ${v}`),
    prov: currentProv(rep)
  };
  const s = loadSessions();
  s.push(rec);
  try { localStorage.setItem(SESSIONS_KEY, JSON.stringify(s.slice(-60))); } catch { /* storage blocked or full — history is optional, analysis is not */ }
  /* An analyzed-but-ungraded attempt belongs in the failure ledger too — the
     trial-flow denominator counts it whether it failed pre-analysis or post. */
  if (rec.score == null) logFailure(rep.mode, rec.why, "analyzed, no grade — " + (rep.noGrade || "measurement unavailable").split(/[.·—]/)[0].trim());
  renderFailures();
}
function renderHistory(rep) {
  const box = $("historyList");
  const s = loadSessions().filter(x => x.mode === rep.mode).slice(-10).reverse();
  if (s.length <= 1) {
    box.innerHTML = `<p class="note">This session saved. Once you have two sessions of the same test on this device, they appear here with score deltas and any setup differences between them.</p>`;
    return;
  }
  box.innerHTML = s.map((x, i) => {
    if (i === 0) return `<div class="histrow"><span class="hdate">${x.date}</span><span class="hscore">${x.score ?? "no grade"}</span><b>this session</b>${x.why ? `<span class="hsetup">${x.why}</span>` : ""}<span class="hkey">${(x.key || []).join(" · ")}</span></div>`;
    const d = Number.isFinite(s[0].score) && Number.isFinite(x.score) ? s[0].score - x.score : null;                       // today minus that older session
    const diffs = provDiffs(s[0].prov, x.prov);
    return `<div class="histrow"><span class="hdate">${x.date}</span><span class="hscore">${x.score ?? "no grade"}</span>${x.why ? `<span class="hsetup">${x.why}</span>` : ""}` +
      (d === null ? `<span class="hsetup">nothing to subtract — one side of this pair never got a grade</span>`
        : `<span class="${d >= 0 ? "hdelta-up" : "hdelta-down"}">${d >= 0 ? "+" : ""}${d} since then</span>`) +
      `<span class="hkey">${(x.key || []).join(" · ")}</span>` +
      (diffs.length ? `<span class="hsetup">⚠ setup differs — ${diffs.join(" · ")} — score change is indicative only</span>` : "") +
      /* The composite delta is a headline, not a diagnosis. When two runs disagree,
         the components that MOVED are the whole story — showing them turns "why is
         it 25 points off?" into "Depth dropped 100→62 because the second clip has
         one shallower rep". Every big disagreement is a specific component moving,
         and this makes the app name it instead of guessing. */
      subDiff(s[0], x) +
      `</div>`;
  }).join("");
}
/* Per-component delta between the current session (a) and a stored one (b). */
function subDiff(a, b) {
  if (!a.subs || !b.subs) return "";                       // sessions saved before sub-scores were stored
  const rows = [];
  for (const k of new Set([...Object.keys(a.subs), ...Object.keys(b.subs)])) {
    const va = a.subs[k], vb = b.subs[k];
    if (va === undefined || vb === undefined) { rows.push(`<span class="subd">${k}: ${vb ?? "—"} → ${va ?? "—"} (component differs — view, protocol or rule set changed)</span>`); continue; }
    /* One side NOT MEASURING is a result, not a quantity: subtracting a null invents a
       collapse (the agreement gate or an occlusion sets a component to n/a, not to 0). */
    if (va == null || vb == null) { rows.push(`<span class="subd">${k}: ${vb ?? "not measured"} → ${va ?? "not measured"} (${va == null ? "this clip could not measure it" : "the older clip could not measure it"})</span>`); continue; }
    const dd = va - vb;
    if (dd) rows.push(`<span class="subd ${dd > 0 ? "up" : "down"}">${k}: ${vb} → ${va} (${dd > 0 ? "+" : ""}${dd})</span>`);
  }
  const repD = (a.reps ?? 0) - (b.reps ?? 0);
  if (a.reps != null && b.reps != null && repD) rows.push(`<span class="subd ${repD > 0 ? "up" : "down"}">reps counted: ${b.reps} → ${a.reps} (${repD > 0 ? "+" : ""}${repD})</span>`);
  if (!rows.length) return `<span class="subd">components identical — a composite move this size did NOT come from the sub-scores (check rep count and provenance)</span>`;
  return `<div class="subdiff">vs then: ${rows.join("  ")}</div>`;
}
/* The exportable result record. The workbook's build order asks for Tasks 1-2 plus an
   exportable record before anything else, and the verification plan asks for every
   attempted trial to appear in the results — so this is the whole ledger, no-grade
   attempts included, with the setup columns beside the score so a change can be traced
   to the rule set, the calibration, the frame rate or the phone that produced it. */
$("csvHistBtn").onclick = () => {
  const s = loadSessions();
  if (!s.length) { status("Nothing to export yet — analyze a clip first, and sessions start saving here."); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([sessionsCsv(s)], { type: "text/csv" }));
  a.download = "jumplab-sessions.csv"; a.click();
  const blank = s.filter(x => x.score == null).length;
  status(`Exported ${s.length} session${s.length > 1 ? "s" : ""} as CSV${blank ? `, ${blank} of them graded no-result (a blank score is not a zero)` : ""} — this file leaves your device only because you pressed the button.`);
};
$("clearHistBtn").onclick = () => {
  localStorage.removeItem(SESSIONS_KEY);
  localStorage.removeItem(FAIL_KEY);
  if (lastReport) renderHistory(lastReport);
  renderFailures();
  status("Session history and failure log cleared.");
};

/* ── Failure ledger (workbook TODO[ENG-06], the lite version) ─────────────
   Every attempt that ran and did NOT produce a number is a data point: the
   failure gallery the workbook asks for is, at minimum, a labelled list of
   which pipeline failure hit which trial, and counts as a fraction of the
   attempts this device actually made. Causes carry the gallery's own names
   (occlusion, wrong view, undecodable file…) where the message lets us tell,
   and are labelled honest when it does not. Stored locally like everything
   else; exports beside the session CSV. */
const FAIL_KEY = "jumplab.failures.v1";
const loadFailures = () => { try { return JSON.parse(localStorage.getItem(FAIL_KEY)) || []; } catch { return []; } };
function classifyFailure(msg) {
  const m = String(msg || "");
  if (/Convert|HEVC|quicktime|no usable frames|no person was detected/i.test(m)) return "undecodable file or no person detected (🔁 Convert if iPhone .MOV)";
  if (/not visible|visibility|confidence|joints? .*missing|could not be seen/i.test(m)) return "self-occlusion / joints below visibility";
  if (/camera view|profile says|side view|front view/i.test(m)) return "wrong camera view";
  if (/no complete repetition|no push-up reps|no lockout|no reps|repetition can be bounded|no flight/i.test(m)) return "event not detected (no rep/flight found)";
  if (/time budget|over the \d+ ?s limit|frames\/s/i.test(m)) return "time budget exceeded (machine too slow for chosen rate)";
  if (/graph|Packet timestamp|WASM/i.test(m)) return "pose runtime internal error";
  if (/auto-trim/i.test(m)) return "auto-trim window cut the work";
  if (/foot leaving the frame|out of frame|leaving the frame/i.test(m)) return "athlete left the frame";
  if (/unexpected app error/i.test(m)) return "unexpected app error";
  return "other — cause not named by the message";
}
function logFailure(mode, detail, forcedCause) {
  const rec = {
    iso: new Date().toISOString(), date: new Date().toLocaleString(),
    mode: mode || activeTab || null, file: videoName || null,
    cause: forcedCause || classifyFailure(detail),
    detail: String(detail || "").slice(0, 400),
    app: APP_VERSION, rules: RULES_VERSION, device: deviceTag(),
  };
  const f = loadFailures();
  f.push(rec);
  try { localStorage.setItem(FAIL_KEY, JSON.stringify(f.slice(-150))); } catch { /* the ledger is optional, the analysis is not */ }
  return rec;
}
function failuresCsv(f) {
  const cell = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const head = ["date", "mode", "video", "cause", "what the app said", "app version", "scoring rules", "device & browser", "timestamp (UTC, sortable)"];
  const rows = (f || []).map(x => [x.date ?? "", x.mode ?? "", x.file ?? "", x.cause ?? "", x.detail ?? "", x.app ?? "", x.rules ?? "", x.device ?? "", x.iso ?? ""]);
  const meta = [
    `JumpLab failure record - ${(f || []).length} failed or ungraded attempts, exported ${new Date().toLocaleString()}`,
    `cause counts are a fraction of the attempts THIS device stored, not of every attempt ever made; a trial that scored fine is in the sessions CSV, not here`,
  ];
  return "\ufeff" + meta.map(m => cell(m)).join("\r\n") + "\r\n" + [head, ...rows].map(r => r.map(cell).join(",")).join("\r\n");
}
/* The ledger's rows carry the clip's file name, which somebody typed. Everywhere else
   user text reaches the page through textContent; this is the one innerHTML site that
   needs escaping. */
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function renderFailures() {
  const box = $("failList");
  if (!box) return;
  const f = loadFailures();
  const nSessions = loadSessions().length;
  if (!f.length) { box.innerHTML = ""; return; }
  const counts = {};
  for (const x of f) counts[x.cause] = (counts[x.cause] || 0) + 1;
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const last = f.slice(-3).reverse();
  box.innerHTML =
    `<p class="note" style="margin:6px 0">${f.length} recent attempt${f.length > 1 ? "s" : ""} ran but earned no result — ${Math.round(f.length / Math.max(1, nSessions + f.length) * 100)}% of recorded attempts on this device. A failed trial is data, not a zero; the causes below name where the pipeline gave up.</p>` +
    top.map(([c, n]) => `<div class="histrow"><span class="hsetup">⨯ ${c}</span><b>×${n}</b></div>`).join("") +
    `<p class="note" style="margin:6px 0">Most recent:</p>` +
    last.map(x => `<div class="histrow"><span class="hdate">${esc(x.date)}</span><span class="hsetup">${esc(x.mode ?? "?")} · ${esc(x.file ?? "clip")} — ${esc(x.detail)}</span></div>`).join("");
}
$("failCsvBtn").onclick = () => {
  const f = loadFailures();
  if (!f.length) { status("No failures on record — failed and ungraded attempts get logged here as they happen."); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([failuresCsv(f)], { type: "text/csv" }));
  a.download = "jumplab-failures.csv"; a.click();
  status(`Exported ${f.length} failure records — the failure half of the trial flow, to sit beside the sessions CSV.`);
};

/* Raw trial record (workbook TODO[ENG-01], "one export file per trial"): the
   landmarked frames themselves — the measurement's raw material — beside the
   config, the sampling facts, the thresholds the numbers were timed against,
   the event frames, and the score they produced. The sessions CSV is the
   ledger of RESULTS; this is the per-trial provenance a rater or a later
   analysis needs to re-derive every figure from the pixels, without the app.
   Stays on the device until the user saves the file. */
$("trialBtn").onclick = () => {
  if (!samples.length || !lastReport) { status("Nothing to export yet — run an analysis first."); return; }
  const round = (n, d = 3) => Number.isFinite(n) ? +n.toFixed(d) : n;
  const json = JSON.stringify({
    note: "JumpLab raw trial record — every landmarked frame the score was computed from, plus the config, sampling facts, thresholds and events that produced the reported numbers. One file per trial. Produced and stored by the user only; nothing was uploaded.",
    meta: {
      app: APP_VERSION, rules: RULES_VERSION, model: MODEL_NAME,
      exported: new Date().toISOString(), video: videoName ?? null,
      tab: lastReport.tab ?? null,
    },
    config: lastCfg ?? null,
    provenance: currentProv(lastReport),
    sampling: samplesInfo ?? null,
    result: {
      mode: lastReport.mode ?? null,
      score: lastReport.score ?? null,
      noGrade: lastReport.noGrade ?? null,
      subs: lastReport.subs ?? null,
      eventFrames: lastReport.ev ?? null,
      clearanceLineCm: lastReport.thrCm ?? null,
      manualMarks: lastCfg?.manual ?? null,
      numeric: lastReport.numeric ?? null,
      reps: lastReport.reps ?? null,
      metrics: (lastReport.metrics ?? []).map(([k, v]) => ({ k, v })),
      feedback: (lastReport.feedback ?? []).map(f => ({ level: f.level, area: f.area, t: f.t, tip: f.tip })),
      qualityGate: lastReport.gate ? { view: lastReport.gate.view, blockers: lastReport.gate.blockers, warns: lastReport.gate.warns, unavailable: lastReport.gate.unavailable } : null,
      processingMs: { track: samplesInfo?.trackMs ?? null, total: lastReport.procMs ?? null },
    },
    /* Frames: pixel landmarks (x, y in video px, v = MediaPipe visibility) and
       the metric world landmarks, rounded to sub-decimal scales that carry no
       information the score used. Coordinates are in the SAME window the score
       used — if auto-trim cut the clip, samplesInfo.trim says where. */
    frames: samples.map(s => ({
      t: round(s.t),
      pts: s.pts.map(p => ({ x: round(p.x, 1), y: round(p.y, 1), v: round(p.v ?? 1, 2) })),
      world: s.world ? s.world.map(p => ({ x: round(p.x, 4), y: round(p.y, 4), z: round(p.z, 4) })) : null,
    })),
  }, (k, v) => (typeof v === "function" ? undefined : v));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  a.download = `jumplab-trial-${lastReport.mode || activeTab || "clip"}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`;
  a.click();
  const kb = Math.round(json.length / 1024);
  status(`Exported the raw trial — ${samples.length} landmarked frames (${kb} KB) with the thresholds and events that produced this score. Re-derivable offline; leaves your device only because you pressed the button.`);
};

/* ── Movement curve graphs: you vs. the ideal rep ─────────────────────────
   Figure-style overlay for each mode, like the textbook plots: a dashed
   IDEAL template (perfect rep shape at YOUR tempo, anchored to your own
   rep timing) plus the measured trace. Jump squat uses the estimated
   vertical force curve (COM acceleration: F ≈ m·(a+g)); squat and push-up
   use the joint angle that defines depth. All estimates: pose video is a
   noisy sensor — the SHAPE of the trace is the coaching signal. */
const medArr = a => { const v = [...a].sort((x, y) => x - y); return v.length ? v[v.length >> 1] : NaN; };
const angDeg = (a, b, c) => {   // angle at joint b, degrees, 0..180
  const v1x = a.x - b.x, v1y = a.y - b.y, v2x = c.x - b.x, v2y = c.y - b.y;
  const d = (v1x * v2x + v1y * v2y) / ((Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y)) || 1e-9);
  return Math.acos(Math.max(-1, Math.min(1, d))) * 180 / Math.PI;
};
function ticksFor(lo, hi, want = 5) {
  const span = hi - lo; if (!(span > 0)) return [lo];
  const raw = span / want, mag = 10 ** Math.floor(Math.log10(raw)), n = raw / mag;
  const step = (n >= 5 ? 10 : n >= 2 ? 5 : n >= 1 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
  return out;
}
function chartCanvas({ title, xLabel, yLabel, xFmt = v => String(+v.toFixed(1)), yFmt = v => String(Math.round(v)),
                       series, legend, yMin, yMax, xTicks, yTicks, zeroLine }) {
  const cw = 1000, chh = 580, L = 96, R = 30, B = 92;
  const c = document.createElement("canvas");
  c.width = cw; c.height = chh;
  const g = c.getContext("2d");
  g.fillStyle = "#ffffff"; g.fillRect(0, 0, cw, chh);
  /* legend wrapping: measure each entry, pack into rows that fit the plot width. The top
     margin grows only when a chart needs a second row, so every existing single-row chart
     (jump, squat, burpee) is pixel-identical to before (T stays 86). */
  const LEG_FONT = "500 19px system-ui, sans-serif";
  const legendRows = [];
  if (legend && legend.length) {
    g.font = LEG_FONT;
    const maxW = cw - L - R;
    let row = [], used = 0;
    for (const lg of legend) {
      const w = 34 + g.measureText(lg.label).width + 26;
      if (used + w > maxW && row.length) { legendRows.push(row); row = []; used = 0; }
      row.push(lg); used += w;
    }
    if (row.length) legendRows.push(row);
  }
  const T = !legend || !legendRows.length ? 62 : (legendRows.length <= 1 ? 86 : 56 + legendRows.length * 30);
  const all = series.flatMap(s => s.pts).filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (all.length < 2) return null;
  let x0 = Math.min(...all.map(p => p.x)), x1 = Math.max(...all.map(p => p.x));
  const ylo = Math.min(...all.map(p => p.y)), yhi = Math.max(...all.map(p => p.y));
  const pad = (yhi - ylo) * 0.1 || 0.5;
  let y0 = yMin ?? ylo - pad, y1 = yMax ?? yhi + pad;
  if (x1 - x0 < 1e-9) { x0 -= 1; x1 += 1; } else { const p = (x1 - x0) * 0.05; x0 -= p; x1 += p; }
  const X = v => L + (v - x0) / (x1 - x0) * (cw - L - R);
  const Y = v => chh - B - (v - y0) / (y1 - y0) * (chh - T - B);
  g.font = "600 24px system-ui, sans-serif"; g.fillStyle = "#0f172a"; g.textAlign = "left";
  g.fillText(title, L - 6, 36);
  g.lineWidth = 1; g.font = "20px system-ui, sans-serif";
  for (const tv of (xTicks ?? ticksFor(x0, x1))) if (tv >= x0 && tv <= x1) {
    g.strokeStyle = "#eef2f7"; g.beginPath(); g.moveTo(X(tv), T - 8); g.lineTo(X(tv), chh - B); g.stroke();
    g.fillStyle = "#64748b"; g.textAlign = "center"; g.fillText(xFmt(tv), X(tv), chh - B + 26);
  }
  for (const tv of (yTicks ?? ticksFor(y0, y1))) if (tv >= y0 && tv <= y1) {
    g.strokeStyle = "#eef2f7"; g.beginPath(); g.moveTo(L, Y(tv)); g.lineTo(cw - R, Y(tv)); g.stroke();
    g.fillStyle = "#64748b"; g.textAlign = "right"; g.fillText(yFmt(tv), L - 10, Y(tv) + 7);
  }
  if (zeroLine != null && zeroLine > y0 && zeroLine < y1) {
    g.strokeStyle = "#94a3b8"; g.setLineDash([6, 6]);
    g.beginPath(); g.moveTo(L, Y(zeroLine)); g.lineTo(cw - R, Y(zeroLine)); g.stroke(); g.setLineDash([]);
  }
  g.strokeStyle = "#334155"; g.lineWidth = 2;
  g.beginPath(); g.moveTo(L, T - 8); g.lineTo(L, chh - B); g.lineTo(cw - R, chh - B); g.stroke();
  g.fillStyle = "#334155"; g.font = "600 21px system-ui, sans-serif";
  g.textAlign = "center"; g.fillText(xLabel, (L + cw - R) / 2, chh - 22);
  g.save(); g.translate(30, (T + chh - B) / 2); g.rotate(-Math.PI / 2); g.fillText(yLabel, 0, 0); g.restore();
  if (legend) {
    g.font = LEG_FONT; g.textAlign = "left";
    legendRows.forEach((row, ri) => {
      let lx = L;
      const dy = (legendRows.length - 1 - ri) * 30;   // last row keeps the original T-26/T-19
      for (const lg of row) {
        g.fillStyle = lg.color; g.beginPath(); g.arc(lx + 9, T - 26 - dy, 8, 0, 7); g.fill();
        g.fillStyle = "#334155"; g.fillText(lg.label, lx + 24, T - 19 - dy);
        lx += 34 + g.measureText(lg.label).width + 26;
      }
    });
  }
  for (const s of series) {
    g.strokeStyle = s.color; g.fillStyle = s.color; g.lineWidth = s.dash ? 4 : 4.5;
    if (s.dash) g.setLineDash(s.dash); else g.setLineDash([]);
    g.beginPath();
    /* maxGap: lift the pen where the trace skips time (frames dropped because
       the joints were hidden or the feet were off the floor). Connecting those
       would invent a straight-line transition the video never showed. */
    s.pts.forEach((p, i) => {
      if (!i || (s.maxGap && p.x - s.pts[i - 1].x > s.maxGap)) g.moveTo(X(p.x), Y(p.y));
      else g.lineTo(X(p.x), Y(p.y));
    });
    g.stroke();
    g.setLineDash([]);
    if (s.dots) for (const p of s.pts) { g.beginPath(); g.arc(X(p.x), Y(p.y), 5, 0, 7); g.fill(); }
  }
  return c;
}
/* ── the push-up figures ──────────────────────────────────────────────────────
   This rating is a RULE with published numbers, so the graphs have to show those
   numbers rather than an unscaled "you vs. ideal" wave: the elbow trace is drawn on
   the ONE side the rule judged, against the bottom limit and the extension gate, and
   the second figure draws the signed chord offset (Fig. 4(b)) rep by rep against its
   signed limits, with the break angle and its allowance beside it. Nothing here is a
   second opinion on the score — every line is a line the rule itself used. */
function pushFigures(rep, kT) {
  const gm = rep.geom, rule = rep.rule;
  if (!gm || !Array.isArray(gm.elbowTrace) || !Array.isArray(gm.per) || !gm.per.length || !rule) {
    curveDiag.reason = "push-up graphs: this report carries no single-side trace (drawn from both sides instead)";
    return null;
  }
  const ids = gm.side === "left" ? [11, 13, 15] : [12, 14, 16];
  const n = Math.min(samples.length, gm.elbowTrace.length);
  const tArr = [], aArr = [];
  for (let i = 0; i < n; i++) {
    const p = samples[i]?.pts;
    if (!p || !ids.every(k => (p[k]?.v ?? 0) > 0.3) || !Number.isFinite(gm.elbowTrace[i])) continue;
    tArr.push(samples[i].t * kT); aArr.push(gm.elbowTrace[i]);
  }
  if (aArr.length < 8) {
    curveDiag.reason = `push-up graphs: only ${aArr.length} frames had the measured side's arm clearly visible (need 8)`;
    return null;
  }
  const you = tArr.map((t, i) => ({ x: t, y: aArr[i] }));
  const x0 = tArr[0], x1 = tArr.at(-1);
  const tGap = (() => {
    const d = [];
    for (let i = 1; i < tArr.length; i++) if (tArr[i] > tArr[i - 1]) d.push(tArr[i] - tArr[i - 1]);
    return Math.max(0.05, (d.length ? medArr(d) : 0.05) * 2.5);
  })();
  const hline = (y, color, dash = [12, 9]) => ({ color, dash, pts: [{ x: x0, y }, { x: x1, y }] });
  const per = gm.per.filter(g => Number.isFinite(g.t));
  if (!per.length) { curveDiag.reason = "push-up graphs: no rep bottoms to plot"; return null; }

  /* a LEGAL rep at her own tempo, placed at her own measured bottoms: the half-times
     come from the analyzer (top→bottom, bottom→next top), so the dashed wave is not a
     textbook 2 s cadence but the shape she could fill by reaching the rule's limits. */
  const dn = [], up = [];
  for (let k = 0; k < per.length; k++) {
    if (Number.isFinite(per[k].topT)) {
      const d = (per[k].t - per[k].topT) * kT;
      if (d > 0.12 && d < 4) dn.push(d);
    }
    const nx = per[k + 1];
    if (nx && Number.isFinite(nx.topT)) {
      const u = (nx.topT - per[k].t) * kT;
      if (u > 0.12 && u < 4) up.push(u);
    }
  }
  let halfDown = dn.length ? medArr(dn) : NaN, halfUp = up.length ? medArr(up) : NaN;
  const bot = rule.bottomLimit, gate = rule.topGateUsed ?? rule.topGate;
  /* No top events were placed (a lone slow rep rarely leaves the analyzer anything to
     bracket), so time the half-reps off the trace being plotted itself: the last pass
     through the gate before the bottom is where the descent started, the first pass
     after it is where the ascent ended. A dashed wave at a textbook 1.2 s cadence laid
     over an 8-second rep is a lie at plot scale - one honest V, or none at all. */
  if (!(halfDown > 0) || !(halfUp > 0)) {
    for (const g of per) {
      const tb = g.t * kT;
      let tD = NaN, tU = NaN;
      for (let i = 0; i < tArr.length; i++) {
        if (aArr[i] >= gate && tArr[i] < tb && tb - tArr[i] < 10) tD = tArr[i];
        if (!Number.isFinite(tU) && aArr[i] >= gate && tArr[i] > tb && tArr[i] - tb < 10) tU = tArr[i];
      }
      if (!(halfDown > 0) && Number.isFinite(tD) && tb - tD > 0.15) halfDown = tb - tD;
      if (!(halfUp > 0) && Number.isFinite(tU) && tU - tb > 0.15) halfUp = tU - tb;
    }
    if (halfDown > 0 && !(halfUp > 0)) halfUp = halfDown;   // one half seen: mirror it
    if (halfUp > 0 && !(halfDown > 0)) halfDown = halfUp;
  }
  const idealMeasured = halfDown > 0 && halfUp > 0;
  const centres = per.map(g => g.t * kT);
  const raw = [];
  if (idealMeasured) for (const tc of centres) {
    for (const [f, y] of [[-halfDown, 180], [-halfDown / 2, (180 + bot) / 2], [0, bot],
                          [halfUp / 2, (180 + bot) / 2], [halfUp, 180]]) {
      const x = tc + f;
      if (x >= x0 && x <= x1) raw.push({ x, y });
    }
  }
  raw.sort((a, b) => a.x - b.x);
  const ideal = [];
  for (const p of raw) if (!ideal.length || p.x > ideal.at(-1).x + 1e-6) ideal.push(p);

  const cElbow = chartCanvas({
    title: `Elbow angle on the ${gm.side === "left" ? "left" : "right"} side \u2014 you vs. the rule`,
    xLabel: "time (s)", yLabel: "elbow angle (\u00b0)",
    yMin: 40, yMax: 200, yTicks: [60, 90, 120, 150, 180],
    series: [...(ideal.length > 1 ? [{ color: "#94a3b8", dash: [14, 10], pts: ideal }] : []),
             hline(bot, "#d97706"), hline(gate, "#059669"),
             { color: "#2563eb", pts: you, maxGap: tGap }],
    legend: [...(ideal.length > 1 ? [{ label: `legal rep at your tempo (bottom ${bot}\u00b0)`, color: "#94a3b8" }] : []),
             { label: `you \u00b7 ${gm.side} side`, color: "#2563eb" },
             { label: `rule: bottom \u2264${bot}\u00b0`, color: "#d97706" },
             { label: `rule: gate \u2265${gate}\u00b0`, color: "#059669" }]
  });
  const capElbow =
    `Blue = the elbow angle on the ${gm.side} side, the ONE side this rating measures (the side whose landmarks carried more confidence: ` +
    `${gm.sideConf?.left?.toFixed(2) ?? "?"} vs ${gm.sideConf?.right?.toFixed(2) ?? "?"}). The far side is hidden by the torso in a side-on clip, and ` +
    `averaging a guessed arm into a real one would report an arm that does not exist. Amber dashed = the ${bot}\u00b0 bottom limit and green dashed = the ` +
    `${gate}\u00b0 extension gate: those are the two lines the pass rule actually checks, so a rep whose wave turns above the amber line, or whose crest ` +
    `never reaches the green one, is the rep the breakdown marks \u2717. ` +
    (idealMeasured
      ? `Grey dashed = a legal rep at YOUR tempo (descent ${(halfDown * 1000).toFixed(0)} ms, ascent ${(halfUp * 1000).toFixed(0)} ms, timed off this clip's own measured ` +
        `descent and ascent), drawn only to show the shape a passing rep has between those two lines. `
      : `No dashed reference rep is drawn: the trace never clearly returns to the gate around a bottom, so no tempo was measured and an invented one would be a guess. `) +
    `Gaps in the blue are frames where the arm was not clearly visible \u2014 they are left unconnected rather than guessed.` +
    (gm.armReadable === false
      ? ` NOTE ON THIS CLIP: the blue trace barely moves (${Number.isFinite(gm.armSpread) ? gm.armSpread.toFixed(0) : "?"}\u00b0 across the whole set), which means ` +
        `the arm could not be read here rather than that it stayed straight. The two elbow rules were therefore NOT applied to these reps and the score came from ` +
        `the body line, the wobbles and the tempo; the lines are drawn so you can see the depth the arm WOULD have needed.`
      : "");

  /* second figure: the body line, rep by rep, exactly as Fig. 4(b) defines it */
  const chordPts = per.map((g, i) => ({ x: i + 1, y: g.chord }));
  const brkPts = per.map((g, i) => ({ x: i + 1, y: g.brk }));
  const vals = [...chordPts, ...brkPts].map(p => p.y);
  const yLo = Math.min(-rule.pikeMax, ...vals) - 2;
  const yHi = Math.max(rule.sagMax, rule.breakAllow, ...vals) + 2;
  const cLine = chartCanvas({
    title: "Body line at each rep \u2014 signed chord offset and break angle",
    xLabel: "repetition, in order", yLabel: "degrees (signed: + sag / \u2212 pike)",
    yMin: Math.floor(yLo), yMax: Math.ceil(yHi), zeroLine: 0,
    xTicks: per.map((g, i) => i + 1), xFmt: v => String(Math.round(v)),
    series: [{ color: "#2563eb", pts: chordPts, dots: true },
             { color: "#64748b", dash: [4, 6], pts: brkPts, dots: true },
             { color: "#d97706", pts: [{ x: 0.6, y: rule.sagMax }, { x: per.length + 0.4, y: rule.sagMax }] },
             { color: "#d97706", pts: [{ x: 0.6, y: -rule.pikeMax }, { x: per.length + 0.4, y: -rule.pikeMax }] },
              { color: "#a8a29e", dash: [2, 7], pts: [{ x: 0.6, y: rule.breakAllow }, { x: per.length + 0.4, y: rule.breakAllow }] }],
    legend: [{ label: "chord offset (signed)", color: "#2563eb" },
             { label: "break angle \u00b7 not a gate", color: "#64748b" },
             { label: `gates +${rule.sagMax}\u00b0 sag / \u2212${rule.pikeMax}\u00b0 pike`, color: "#d97706" },
             { label: `break allowance ${rule.breakAllow}\u00b0`, color: "#a8a29e" }]
  });
  const capLine =
    `Blue = the CHORD OFFSET at each rep's bottom: the hip's vertical distance from the shoulder\u2192${gm.support || "support"} line, written as an angle ` +
    `(atan of that distance over body length), signed so the two faults the method separates stay separate \u2014 positive is a SAG (hip below the line), ` +
    `negative a PIKE (hip above it). A straight body reads zero on the dashed grey line. Amber = the +${rule.sagMax}\u00b0 sag and \u2212${rule.pikeMax}\u00b0 pike ` +
    `GATES \u2014 the only body-line limits the rule applies: a blue point outside them is what put the \u2717 on that row of the ` +
    `breakdown. Slate = the BREAK angle at the hip \u2014 the angle between the shoulder\u2192hip and hip\u2192support segments, so a straight body reads 0\u00b0 ` +
    `whatever the camera angle. The pale dotted line is its ${rule.breakAllow}\u00b0 allowance, and only the amount PAST that line feeds smoothness; the ` +
    `break angle does NOT gate a rep, so a tall slate point with a small blue point is a legal rep that was merely untidy. Both measures are ` +
    `ratios of the ${gm.scaleName || "shoulder-to-support distance"} in the frame, so neither depends on how far the camera stood.`;

  if (!cElbow && !cLine) { curveDiag.reason = "push-up graphs: chart could not be drawn from this data"; return null; }
  curveDiag.reason = `rendered (push-up: elbow trace on the ${gm.side} side vs the ${bot}\u00b0/${gate}\u00b0 rule lines` +
    (cLine ? `, chord offset on ${per.length} reps vs \u00b1${rule.sagMax}\u00b0` : "") +
    `, ${you.length} frames, ideal ${idealMeasured ? `period ${(halfDown + halfUp).toFixed(2)} s` : "tempo unmeasurable (no dashed rep drawn)"})`;
  const out = cElbow ? { url: cElbow.toDataURL("image/png"), cap: capElbow }
                     : { url: cLine.toDataURL("image/png"), cap: capLine };
  if (cElbow && cLine) { out.url2 = cLine.toDataURL("image/png"); out.cap2 = capLine; }
  return out;
}

/* Why a movement curve was skipped, in plain words. Reading video as a force
   or angle signal fails honestly sometimes (too few frames, too much pose
   jitter), and a graph panel that vanishes with no explanation looks like a
   bug — so the reason is kept here and surfaced via window.JumpLab.curveDiag. */
const curveDiag = { reason: "" };
/* Smoothed hip-midpoint kinematics — one trace, two ways to read it. The hip
   midpoint is a workable stand-in for the body's centre of mass, so the jump
   graph can plot either its acceleration (→ estimated force) or its height
   (→ the countermovement / flight / landing arc). Everything is derived from
   pose landmarks, so both are estimates: shape first, numbers second. */
function hipKinematics(kT) {
  if (!samples.length || !lastCfg) { curveDiag.reason = "hip trace: no samples/config yet"; return null; }
  const ppm = bodyScale(samples, lastCfg.heightCm);
  if (!Number.isFinite(ppm) || ppm <= 0) { curveDiag.reason = `hip trace: no usable body scale (ppm=${ppm})`; return null; }
  const n = samples.length, t = samples.map(s => s.t), y = new Array(n);
  for (let i = 0; i < n; i++) {
    const p = samples[i].pts;
    y[i] = p?.[23]?.v > 0.3 && p?.[24]?.v > 0.3 ? -(p[23].y + p[24].y) / 2 / ppm : NaN;
  }
  const dts = [];
  for (let i = 1; i < n; i++) if (t[i] > t[i - 1]) dts.push(t[i] - t[i - 1]);
  const dt = medArr(dts) || 0.033;
  const w = Math.max(2, Math.round(0.06 / (dt * kT)));          // ~60 ms smoothing
  const ys = new Array(n).fill(NaN);
  for (let i = 0; i < n; i++) {
    let s = 0, c = 0;
    for (let j = Math.max(0, i - w); j <= Math.min(n - 1, i + w); j++)
      if (Number.isFinite(y[j])) { s += y[j]; c++; }
    if (c >= (w * 2 + 1) * 0.7) ys[i] = s / c;
  }
  const seen = ys.filter(Number.isFinite);
  if (seen.length < 12) { curveDiag.reason = `hip trace: only ${seen.length} frames with both hips visible (need 12)`; return null; }
  /* Quiet-standing baseline = the hip height the athlete spends the MOST time
     at (2 cm modal bin). Standing is the largest single band in a rep clip, and
     unlike a percentile it doesn't drift when someone does deep reps. */
  const lo = Math.min(...seen), hi = Math.max(...seen);
  let base = medArr(seen);
  if (hi - lo > 0.02) {
    const bins = new Map();
    for (const v of seen) {
      const b = Math.floor((v - lo) / 0.02);
      const e = bins.get(b) || { c: 0, s: 0 };
      e.c++; e.s += v; bins.set(b, e);
    }
    let bestN = 0;
    for (const e of bins.values()) if (e.c > bestN) { bestN = e.c; base = e.s / e.c; }
  }
  const a = new Array(n).fill(NaN);
  for (let i = 1; i < n - 1; i++) {
    if (!Number.isFinite(ys[i - 1]) || !Number.isFinite(ys[i]) || !Number.isFinite(ys[i + 1])) continue;
    const d0 = Math.max(1e-4, (t[i] - t[i - 1]) * kT), d1 = Math.max(1e-4, (t[i + 1] - t[i]) * kT);
    a[i] = 2 * ((ys[i + 1] - ys[i]) / d1 - (ys[i] - ys[i - 1]) / d0) / (d0 + d1);
  }
  const aAbs = a.filter(Number.isFinite).map(Math.abs).sort((x, z) => x - z);
  const medA = aAbs.length ? aAbs[aAbs.length >> 1] : NaN;
  const fps = 1 / (dt * kT);
  curveDiag.hip = { frames: seen.length, fps: +fps.toFixed(1), baseCm: +(base * 100).toFixed(1), medAbsA: +medA.toFixed(1),
    p90AbsA: aAbs.length ? +aAbs[Math.floor(aAbs.length * 0.9)].toFixed(1) : null };
  return { t, ys, a, base, medAbsA: medA, aFrames: aAbs.length, fps };
}
/* Estimated vertical ground reaction force: F ≈ m·(a + g), reported as % BW
   (mass cancels, which is also why no bodyweight is needed to draw it).
   Gated hard: a second derivative of ~20 fps pose landmarks is mostly noise, so
   this view only appears on footage fast and steady enough to carry it. */
function hipForceTrace(kT) {
  const k = hipKinematics(kT);
  if (!k) return null;
  if (k.aFrames < 30) { curveDiag.reason = `force: only ${k.aFrames} frames support a second derivative (need 30)`; return null; }
  if (k.fps < 30) { curveDiag.reason = `force: ${k.fps.toFixed(0)} fps is too sparse to differentiate twice (need >=30)`; return null; }
  if (k.medAbsA > 4) { curveDiag.reason = `force: hip acceleration median ${k.medAbsA.toFixed(1)} m/s² is pose jitter, not jumping (need <=4)`; return null; }
  curveDiag.force = { frames: k.aFrames, medAbsA: +k.medAbsA.toFixed(1), fps: +k.fps.toFixed(1) };
  return { t: k.t, a: k.a };
}
/* ── Ideal rep templates for the jump graph, aligned on takeoff at 0 ms.
   Pure functions of nothing but stature-scaled depth and this athlete's own
   air time, so the shape can be unit-tested without a browser. Scaled by
   STATURE, never by the athlete's own depth — otherwise a shallow jump would
   be graded against a shallow ideal and always look fine. */
const jumpCmFromAir = airMs => (flightHeightM(airMs / 1000) ?? 0) * 100;
function idealForceTemplate() {
  /* % bodyweight: stance 100 → countermovement UNLOAD dip → propulsive peak
     just before takeoff → zero through flight → landing impact → settle */
  return [[-600, 100], [-450, 55], [-300, 35], [-150, 120], [-60, 240], [-5, 130],
          [5, 0], [140, 0], [200, 220], [320, 95], [450, 108], [650, 100]]
    .map(([x, y]) => ({ x, y }));
}
/* Trim a polyline to a plotting window. Points past the edge are DROPPED with
   one interpolated endpoint at the edge — appending a synthetic "back to zero"
   point instead would draw a fake recovery that the data never showed. */
function clipWindow(pts, lo, hi) {
  const at = (p, q, x) => ({ x, y: p.y + (q.y - p.y) * (x - p.x) / (q.x - p.x) });
  const out = [];
  const push = p => { if (!out.length || p.x > out.at(-1).x) out.push(p); };
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (p.x < lo && i + 1 < pts.length && pts[i + 1].x >= lo) push(at(p, pts[i + 1], lo));
    if (p.x > hi && i > 0 && pts[i - 1].x <= hi) { push(at(pts[i - 1], p, hi)); break; }
    if (p.x >= lo && p.x <= hi) push(p);
  }
  return out;
}
function idealHeightTemplate(dipCm, airMs, landCm = dipCm * 1.2, jumpCm = jumpCmFromAir(airMs), loMs = -650, hiMs = 650) {
  /* The countermovement half is spread over whatever time the window actually gives
     it (a burpee's jump is born out of the plank, so its window can start late); the
     shape stays the textbook one, and at the default 650 ms it is the same curve. */
  const pre = Math.max(200, -loMs);
  const pts = [[-pre, 0], [-pre * 0.72, -dipCm * 0.3], [-pre * 0.46, -dipCm * 0.85],
               [-pre * 0.25, -dipCm], [-pre * 0.06, -dipCm * 0.55]]
    .map(([x, y]) => ({ x, y }))
    .concat([0.15, 0.35, 0.5, 0.65, 0.85].map(u => ({ x: airMs * u, y: 4 * jumpCm * u * (1 - u) })))
    .concat([[airMs, 0], [airMs + 110, -landCm * 0.6], [airMs + 200, -landCm],
             [airMs + 340, -landCm * 0.4], [airMs + 520, -4], [airMs + 700, 0]].map(([x, y]) => ({ x, y })))
    .sort((a, b) => a.x - b.x);
  return clipWindow(pts, loMs, hiMs);
}
/* Ideal squat body-centre wave: quiet stance → countermovement depth → full
   extension, repeated at the athlete's own tempo. This is the squat signal the
   method section uses (body-centre height), with the phase structure of the
   jump figure: descent, bottom, ascent back to the standing line. */
function idealDepthWaveTemplate(dipCm, tBottom, halfDown, halfUp, tLo, tHi) {
  const period = halfDown + halfUp;
  const pts = [];
  for (let k = -2; k <= 2; k++) {
    const tc = tBottom + k * period;
    for (const [f, y] of [[-halfDown, 0], [-halfDown * 0.6, -dipCm * 0.5], [0, -dipCm],
                          [halfUp * 0.6, -dipCm * 0.5], [halfUp, 0]]) {
      pts.push({ x: tc + f, y });
    }
  }
  /* Clip rather than pre-filter: a clip window that starts or ends mid-rep still
     gets an honest endpoint instead of the wave stopping at nothing. */
  return clipWindow(pts.filter(p => Number.isFinite(p.x) && Number.isFinite(p.y))
    .sort((a, b) => a.x - b.x), tLo, tHi);
}
/* The line the athlete HOLDS at full extension: the most populated 2 cm band
   inside the top slice (within 10 cm under the 98th percentile) of the GROUNDED
   hip values. A modal band rather than a percentile, because a percentile drifts
   when a window holds barely any standing time and the whole trace then floats
   above its own ideal; rather than the max, because one pose spike would set the
   line. Airborne frames are excluded, or a jump becomes "standing". */
function standLineOf(vals, nearAir, fallback = NaN) {
  const grounded = [];
  for (let i = 0; i < vals.length; i++)
    if (Number.isFinite(vals[i]) && !(nearAir && nearAir[i])) grounded.push(vals[i]);
  if (grounded.length < 8) return { line: fallback, how: "fallback baseline (too few grounded frames to find a stance band)", frames: grounded.length };
  const srt = [...grounded].sort((a, b) => a - b);
  const top = srt[Math.min(srt.length - 1, Math.floor(srt.length * 0.98))];
  const band = grounded.filter(v => v >= top - 0.10);
  const bins = new Map();
  for (const v of band) {
    const b = Math.floor((v - top) / 0.02);
    bins.set(b, (bins.get(b) || 0) + 1);
  }
  let bestB = null, bestN = 0;
  for (const [b, c] of bins) if (c > bestN) { bestN = c; bestB = b; }
  if (bestB === null || bestN < 3) return { line: fallback, how: "fallback baseline (no held full-extension band)", frames: bestN };
  return {
    line: band.reduce((s, v) => (Math.floor((v - top) / 0.02) === bestB ? s + v : s), 0) / bestN,
    how: `full-extension line (${bestN} frames held within 2 cm of it)`, frames: bestN
  };
}
function movementCurve(rep) {
  try {
    if (!samples.length || !lastCfg) { curveDiag.reason = "no samples/config yet"; return null; }
    const mode = (rep.mode || "").toLowerCase();
    const reps = (rep.reps || []).filter(r => Number.isFinite(+r.t));
    const kT = lastCfg.timeScale || 1;

    /* ── jump squat — and the jump half of a burpee, on the same ruler ────────
       Two ways to draw the same event, best available first: the estimated
       FORCE trace (needs a clean second derivative of hip position) or, when
       the pose is too jittery for that, the hip-height / centre-of-mass trace,
       which only needs smoothed position and still shows the three things a
       coach reads — dip depth, flight arc, landing absorption. Both are
       estimates: video pose is a noisy sensor, so the SHAPE is the message.
       A burpee uses the same figure for the jump it finishes with; what differs
       is what the dashed line may claim (see isChain below) and what the second
       figure shows (the whole chain, not a second joint angle). */
    if (mode.startsWith("jump") || mode.startsWith("burpee")) {
      const isChain = mode.startsWith("burpee");
      /* do/while, so that every "this figure cannot be drawn" exit is a plain `break`
         out of the jump figure instead of a return from the whole function: a burpee
         still has a whole-chain figure to show even when its jumps are not measurable. */
      let jumpFig = null;
      do {
      const k = hipKinematics(kT);
      if (!k) break;
      /* Anchor on the jump that has footage on BOTH sides of takeoff: a flight
         detected in the opening frames has no countermovement behind it, and
         the countermovement is the half of the graph a coach actually reads. */
      const cands = [];
      if (isChain) {
        /* Only takeoffs this clip actually measured — a burpee's rep rows are timed
           at the FLOOR phase, and centring a jump graph there would plot the plank. */
        for (const j of (rep.geom?.takeoffTimes || [])) if (Number.isFinite(+j?.t0)) cands.push(j);
      } else {
        const scored = reps.find(r => r.scored);
        if (scored) cands.push({ t0: +scored.t });
        if (Number.isFinite(rep.ev?.takeoffT)) cands.push({ t0: +rep.ev.takeoffT });
        for (const r of reps) cands.push({ t0: +r.t });
      }
      /* A burpee's jump sits directly on top of the plank, and through the plank the
         hips sit some 60 cm BELOW the standing line. Those floor frames must not be
         plotted in a jump window or ranked as pre-takeoff frames: the y-axis would be
         scaled to the plank and the countermovement — the part a coach reads — would
         flatten into a cliff. */
      const gmA = rep.geom || {};
      const skipFloor = isChain && Array.isArray(gmA.floorMask) && gmA.floorMask.length === k.t.length
        ? gmA.floorMask : null;
      let best = null;
      for (const cd of cands) {
        const t0 = +cd.t0;
        if (!Number.isFinite(t0)) continue;
        let pre = 0, post = 0;
        for (let i = 0; i < k.t.length; i++) {
          if (!Number.isFinite(k.ys[i]) || (skipFloor && skipFloor[i])) continue;
          const ms = (k.t[i] - t0) * 1000 * kT;
          if (ms >= -650 && ms < 0) pre++;
          else if (ms >= 0 && ms <= 650) post++;
        }
        const rank = Math.min(pre, post) * 3 + pre + post;      // want both sides, then density
        if (!best || rank > best.rank) best = { t0, pre, post, rank, cand: cd };
      }
      if (!best || best.pre + best.post < 12) {
        curveDiag.reason = `jump curve: no takeoff has enough frames around it (${best ? `${best.pre} before / ${best.post} after` : "none found"}, need 12)`;
        break;
      }
      /* The window never reaches back into the plank: it starts once the feet have come
         off the floor, so the dashed ideal line only ever covers the time the athlete is
         actually between the floor and the jump. */
      const winHi = 650;
      const winLo = isChain && Number.isFinite(best.cand.fEndT)
        ? Math.max(-650, Math.min(-150, (best.cand.fEndT - best.t0) * 1000 * kT + 30)) : -650;
      const inWindow = (val, lo = winLo, hi = winHi) => {
        const pts = [];
        for (let i = 0; i < k.t.length; i++) {
          const ms = (k.t[i] - best.t0) * 1000 * kT;
          if (ms < lo || ms > hi || !Number.isFinite(val[i])) continue;
          if (skipFloor && skipFloor[i]) continue;
          pts.push({ x: ms, y: val[i] });
        }
        return pts;
      };
      let you = [], ideal = [], ideal2 = null, asForce = false;
      /* Force needs a second derivative, which only survives on fast, steady
         footage; otherwise the centre-of-mass height curve says the same
         coaching story from data the video can actually carry. */
      /* A burpee always uses the HEIGHT view: a force trace needs a clean second
         derivative of hip position, and a body snapping out of a plank at 20 fps does
         not deliver one — the estimated acceleration curve of a burpee is mostly noise. */
      if (!isChain && k.fps >= 30 && k.aFrames >= 30 && k.medAbsA <= 4) {
        const raw = inWindow(k.a).map(p => ({ x: p.x, y: (p.y + GRAV) / GRAV * 100 }))
          .filter(p => p.y > -60 && p.y < 900);
        if (raw.length >= 18) {
          you = raw; asForce = true;
          ideal = idealForceTemplate();
        }
      }
      let capText = "";
      if (asForce) {
        capText = "Grey dashed = the textbook jump-squat force trace: stance at 100%, the countermovement UNLOAD dip, a strong propulsive peak (250%+ BW) right before takeoff, ZERO through flight, then the landing impact. Blue = your estimated curve (hip centre-of-mass acceleration \u00d7 mass) \u2014 aligned to your takeoff. Video pose is not a force plate: read the SHAPE (dip depth, peak height, clean flight zero), not exact numbers.";
      } else {                                    // hip-height view of the same rep
        /* Same yardstick as the score, when the analyzer left one behind: hip
           height above the detected floor line, zeroed at quiet stance. A
           floor-referenced height survives a drifting camera; a whole-clip
           average does not, and the zero line ends up inside the athlete. */
        const gm = Array.isArray(rep.geom?.hipHm) && rep.geom.hipHm.length === k.ys.length &&
          Number.isFinite(rep.geom.base) ? rep.geom : null;
        const above = gm ? gm.hipHm.map(h => h - gm.base) : k.ys.map(v => v - k.base);
        const raw = inWindow(above).map(p => ({ x: p.x, y: p.y * 100 }));
        if (raw.length < 12) {
          curveDiag.reason = `jump curve: only ${raw.length} usable hip-height frames around takeoff (need 12)`;
          break;
        }
        you = raw;
        curveDiag.forceSkipped = k.fps < 30 ? `only ${k.fps.toFixed(0)} fps`
          : k.medAbsA > 4 ? `median hip acceleration ${k.medAbsA.toFixed(1)} m/s\u00b2`
          : "too few frames near takeoff";
        curveDiag.heightRef = gm ? `quiet stance, floor-referenced (${gm.quietFrames} frames)` : "modal hip height (fallback)";
        /* Ideal centre-of-mass shape: a full countermovement, a brisk symmetric
           drive, a clean flight, an absorbed landing. Depth is scaled by
           STATURE (15% of height, clamped to a human 12–40 cm) so a shallow dip
           still looks shallow; the flight arc spans the athlete's OWN air time
           and height, because this graph is about how the jump is shaped — how
           high it is, the score already judges. */
        const dip = Math.max(12, Math.min(40, (lastCfg.heightCm || 170) * 0.15));
        const land = dip * 1.2;   // per the method section: landing absorption is
                                  // DEEPER than the countermovement, not softer
        const capHead = isChain
          ? `This window is the JUMP that ends the burpee \u2014 the plank itself is left out of it (the second graph shows the whole chain). Grey dashed = the same jump with textbook shape: hips sink about ${dip.toFixed(0)} cm (15% of your height) into the countermovement, a brisk symmetric drive`
          : `Grey dashed = the same jump with textbook shape: hips sink about ${dip.toFixed(0)} cm (15% of your height) into the countermovement, a brisk symmetric drive`;
        const capTail = isChain
          ? `Blue = your hip midpoint \u2248 centre of mass, measured exactly the way the burpee score measures the jump \u2014 height above the detected floor line, zero at the level you HOLD standing between chains. How HIGH that jump is, the score judges; this graph is about how you get there.`
          : `Blue = your hip midpoint \u2248 centre of mass, measured the way the score measures depth \u2014 height above the detected floor line, zero at quiet stance. How HIGH you jump is what the score judges; this graph is about how you get there.`;
        /* Judge the flight claim for THIS jump, not for the clip: in a burpee one jump
           can be measurable and the next one not, and the analyzer has already compared
           each flight time against how far the hips actually rose. */
        const cd = best.cand || {};
        const landT = Number.isFinite(cd.landT) ? cd.landT : rep.ev?.landT;
        const hFly = Number.isFinite(cd.hFromFlight) ? cd.hFromFlight : gm?.hFromFlight;
        const roseM = Number.isFinite(cd.hipRise) ? cd.hipRise : gm?.hipRise;
        const noFlight = isChain ? cd.valid === false : !!(gm && gm.flightValid === false);
        if (noFlight) {
          /* The two height methods disagree, so a dashed flight arc would be a
             guess built from numbers the app has already told the user not to
             trust — and an impossible one (a tall apex squeezed into a short
             flight). Draw only what both methods agree on: the countermovement
             down to takeoff, and the landing absorption as its own segment. */
          const preW = Math.max(200, -winLo);
          ideal = [[-preW, 0], [-preW * 0.72, -dip * 0.3], [-preW * 0.46, -dip * 0.85],
                   [-preW * 0.25, -dip], [-preW * 0.06, -dip * 0.55], [0, 0]]
            .map(([x, y]) => ({ x, y })).filter(p => p.x >= winLo && p.x <= winHi);
          if (ideal.length < 4) { curveDiag.reason = "jump curve: the countermovement template fell outside the clip window"; break; }
          const landX = Number.isFinite(landT) ? (landT - best.t0) * 1000 * kT : NaN;
          if (Number.isFinite(landX) && landX > 0 && landX < 620) {
            ideal2 = [[landX, 0], [landX + 110, -land * 0.6], [landX + 200, -land],
                      [landX + 340, -land * 0.4], [landX + 520, -4], [650, 0]]
              .map(([x, y]) => ({ x, y })).filter(p => p.x <= 650);
            if (ideal2.length < 3) ideal2 = null;
          }
          const landNote = ideal2
            ? `the landing absorption is drawn as its OWN dashed segment after touchdown, sinking about ${land.toFixed(0)} cm`
            : `the landing itself falls outside this window`;
          capText = `${capHead} — but the dashed flight arc is left out, and ${landNote}. ${capTail} Read the SHAPE where both measurements agree: a blue wave that turns above the dashed bottom is a shallow countermovement, and after touchdown the hips SHOULD sink deeper than the countermovement dip (a good landing absorbs more than the countermovement asked for) — what to fix is a blue landing that slams far past the dashed line or never climbs back. Why the flight is left out: the two height methods disagree for this rep (the flight time implies ${Number.isFinite(hFly) ? (hFly * 100).toFixed(1) : "n/a"} cm, the hips actually rose ${Number.isFinite(roseM) ? (roseM * 100).toFixed(1) : "n/a"} cm), the same disagreement the report warns about. A flight arc built from either number would be a guess, not a target — that gap is a CAMERA problem (zoom, pan, feet cropping out), not a form problem. Reshoot per the report's filming note to unlock the flight comparison.`;
          curveDiag.reason += ` \u2014 flight arc withheld: the two height methods disagree`;
        } else {
          const iPk = raw.reduce((b, p, i) => p.y > raw[b].y ? i : b, 0);
          const backDown = raw.slice(iPk).find(p => p.y <= 0);
          const airMs = Math.min(1200, Math.max(80, Number.isFinite(backDown?.x) ? backDown.x
            : Number.isFinite(landT) ? (landT - best.t0) * 1000 * kT : 450));
          const jumpCm = Math.max(3, Math.min(90, raw[iPk].y));
          ideal = idealHeightTemplate(dip, airMs, land, jumpCm, winLo, winHi);
          if (ideal.length < 6) { curveDiag.reason = "jump curve: the ideal height template fell outside the clip window"; break; }
          capText = `${capHead}, a clean flight arc across your own ${airMs.toFixed(0)} ms of air on the hip-height trace - that is method B, so it can differ from the flight-time clock's figure in the report above, which also counts the clearance ends - then the landing absorbed over another ${land.toFixed(0)} cm. ${capTail} Read the SHAPE: a blue wave that turns above the dashed bottom is a shallow countermovement; a lopsided flight arc is a slow first step off the ground; and after touchdown the hips should sink deeper than the countermovement dip — a landing that slams far past the dashed line, or stays down, is the fault, not the depth itself.`;
        }
      }
      curveDiag.jumpView = asForce ? "force" : "hip height";
      curveDiag.reason = `rendered (${asForce ? "force" : "hip height"} view, ${you.length} frames, ${best.pre} before / ${best.post} after takeoff)`;
      /* lift the pen over any stretch of missing frames longer than ~4 frame
         periods (single dropped frames stay joined — at 20 fps pose sampling
         they are routine and bridging 200 ms of them says little), so a real
         hole in the pose data is not drawn as a straight segment the video
         never showed */
      const brGap = Math.max(80, 4000 / Math.max(1, k.fps));
      const c = chartCanvas(asForce ? {
        title: "Vertical force through the jump \u2014 you vs. ideal",
        xLabel: "ms before (\u2212) / after (+) takeoff", yLabel: "force, % of bodyweight (estimated)",
        yMin: -5, zeroLine: 0, xTicks: [-600, -400, -200, 0, 200, 400, 600],
        series: [{ color: "#94a3b8", dash: [14, 10], pts: ideal }, { color: "#2563eb", pts: you, maxGap: brGap }],
        legend: [{ label: "ideal jump-squat force curve", color: "#94a3b8" }, { label: "you (estimated)", color: "#2563eb" }]
      } : {
        title: "Hip (centre-of-mass) height through the " + (isChain ? "burpee " : "") + "jump \u2014 you vs. ideal",
        xLabel: "ms before (\u2212) / after (+) takeoff",
        yLabel: "hip height above the " + (isChain ? "standing" : "quiet-stance") + " line (cm, estimated)",
        zeroLine: 0, xTicks: isChain ? null : [-600, -400, -200, 0, 200, 400, 600],
        series: [{ color: "#94a3b8", dash: [14, 10], pts: ideal },
                 ...(ideal2 ? [{ color: "#94a3b8", dash: [14, 10], pts: ideal2 }] : []),
                 { color: "#2563eb", pts: you, maxGap: brGap }],
        legend: [{ label: isChain ? "ideal burpee-jump curve" : "ideal jump-squat height curve", color: "#94a3b8" },
                 { label: "you (estimated)", color: "#2563eb" }]
      });
      jumpFig = c && { url: c.toDataURL("image/png"), cap: capText };
      break;
      } while (0);

      /* ── the burpee's own second figure: the whole chain, every link at once ──
         The graph above zooms into ONE jump. This one is the whole clip, split by
         phase, because what tells a good burpee from a tired one is what happens
         CHAIN TO CHAIN: does the chest still reach the floor, does the bottom stay at
         the height it was, does the jump still happen at all. Hip height is referenced
         to the detected floor line and zeroed at the level the athlete HOLDS standing
         (the paper's body-centre signal), and the depth reference is her OWN median
         plank level: one camera with nothing of known size in shot cannot honestly
         promise a depth in centimetres, so this graph compares the athlete to herself. */
      let cChain = null, capChain = "";
      if (isChain) {
        const g2 = rep.geom || {};
        if (Array.isArray(g2.hipHm) && g2.hipHm.length === samples.length && Number.isFinite(g2.base)) {
          const downP = [], floorP = [], airP = [];
          for (let i = 0; i < samples.length; i++) {
            if (!Number.isFinite(g2.hipHm[i])) continue;
            const p = { x: samples[i].t * kT, y: (g2.hipHm[i] - g2.base) * 100 };
            (g2.nearAir && g2.nearAir[i] ? airP : g2.floorMask && g2.floorMask[i] ? floorP : downP).push(p);
          }
          const dts2 = [];
          for (let i = 1; i < samples.length; i++) if (samples[i].t > samples[i - 1].t) dts2.push(samples[i].t - samples[i - 1].t);
          const gap2 = Math.max(0.05, (dts2.length ? medArr(dts2) : 0.05) * kT * 3);
          const lvls = floorP.map(p => p.y).sort((a, b) => a - b);
          const plankY = lvls.length >= 4 ? lvls[lvls.length >> 1] : NaN;
          /* Never let the axis zoom in on a flat trace: a push-up keeps the HIPS almost
             still (that is what a plank IS — the shoulders travel, the hips do not), so
             auto-scaling a 2 cm wobble to fill the frame would draw a mountain where the
             athlete held a line. Two decimetres of visible range is the minimum. */
          const ysAll = [...downP, ...floorP, ...airP].map(p => p.y).concat(Number.isFinite(plankY) ? [plankY] : []);
          let yLo = Math.min(0, ...ysAll), yHi = Math.max(0, ...ysAll);
          if (yHi - yLo < 20) { const midY = (yHi + yLo) / 2; yLo = midY - 10; yHi = midY + 10; }
          /* Is the zero line really a STANDING line? It sits at the level the analyzer
             calibrated from quiet, upright frames — and a clip that never stands up has no
             such frames, so its zero is just the level the clip HOLDS. Calling that
             "standing" would let a clip of floor work claim it had seen a stand-up. */
          const standAbove = Number.isFinite(plankY) ? -plankY : NaN;
          const quietN = Number.isFinite(g2.quietFrames) ? g2.quietFrames : 0;
          const noStand = quietN < 10 || (Number.isFinite(standAbove) && standAbove <= 12);
          const noAir = airP.length < 2;
          const nAll = downP.length + floorP.length + airP.length;
          if (nAll >= 12) {
            const tA2 = samples[0].t * kT, tB2 = samples[samples.length - 1].t * kT;
            cChain = chartCanvas({
              title: noStand ? "The whole clip \u2014 hip height by phase" : "The whole burpee chain \u2014 hip height by phase",
              xLabel: "clip time (s)",
              yLabel: noStand ? "hip height vs. the level this clip holds (cm, estimated)"
                              : "hip height vs. standing line (cm, estimated)",
              yMin: yLo - 4, yMax: yHi + 4,
              zeroLine: 0,
              series: [
                ...(Number.isFinite(plankY) ? [{ color: "#b45309", dash: [14, 10], pts: [{ x: tA2, y: plankY }, { x: tB2, y: plankY }] }] : []),
                { color: "#2563eb", pts: downP, maxGap: gap2 },
                ...(floorP.length >= 2 ? [{ color: "#d97706", pts: floorP, maxGap: gap2 }] : []),
                ...(airP.length >= 2 ? [{ color: "#16a34a", dash: [3, 6], pts: airP, maxGap: gap2 }] : [])
              ],
              legend: [
                ...(Number.isFinite(plankY) ? [{ label: "your plank level", color: "#b45309" }] : []),
                { label: noStand ? "feet down / held" : "feet down", color: "#2563eb" },
                ...(floorP.length >= 2 ? [{ label: "on the floor", color: "#d97706" }] : []),
                ...(airP.length >= 2 ? [{ label: "airborne", color: "#16a34a" }] : [])
              ]
            });
            /* Three honest sentences about THIS clip: what the colours are, what the zero
               line actually is, and whether a jump is in the file at all. */
            capChain =
              "Every frame in the clip, coloured by phase: blue is feet down, amber is the FLOOR phase (the plank, and the push-up inside it), green is airborne. " +
              (noStand
                ? `There is no upright standing frame in this clip, so the dashed grey zero line is NOT a standing line — it is the hip level the tracker saw while the feet were down, and every height here is measured from that. A whole burpee (stand → floor → jump) is not visible in this file, so anything counted here is floor work, not a chain. What CAN be read off the graph is the flatness of the floor phase${Number.isFinite(plankY) ? `: the amber dips should all reach about the same level (the dashed brown line is their median), because a bottom that climbs as the clip goes on is the push-up fading, not a shorter athlete` : ""}. `
                : "The dashed grey line at 0 is the hip height you HOLD standing between chains; the dashed brown line is your own MEDIAN plank level, the honest depth reference for one camera, which cannot promise centimetres without something of known size in shot. Read it chain by chain: the amber dips should all reach about the same level, because a bottom that climbs higher as the clip goes on is the push-up fading, not a shorter athlete. ") +
              (noAir
                ? "No frame here has both feet measurably off the floor, so there is no jump in this graph — which is a filming problem (feet cropping out of shot, or the camera travelling with the body), not a claim that you did not jump. The one jump a single camera can measure to the centimetre is the graph above."
                : "Every amber dip should be followed by a green spike: a dip with no spike after it is a burpee that stopped being a burpee. And the blue should come back up to the zero line between chains. The one jump this camera can measure to the centimetre is the graph above.");
          }
        }
      }
      if (!isChain || !cChain) return jumpFig;
      const chainUrl = cChain.toDataURL("image/png");
      if (!jumpFig) { curveDiag.reason = "rendered (whole-chain phase trace; the jumps themselves were not measurable)"; return { url: chainUrl, cap: capChain }; }
      curveDiag.reason += " + whole-chain trace";
      return { ...jumpFig, url2: chainUrl, cap2: capChain };
    }

    /* ── squat & push-up: the depth-defining joint angle vs. an ideal rep ──
       (Burpees used to land here and get an elbow-angle wave; they now draw their own
       two figures above — the jump they finish with, and the whole chain.) */
    const isPush = mode.startsWith("push");
    if (isPush) {
      /* A push-up report carries the trace the RULE was judged on, so its graphs are the
         rule with the athlete's trace on top of it. If that trace is missing (a run saved
         before this rating existed), fall through to the plain two-side angle wave. */
      const fig = pushFigures(rep, kT);
      if (fig) return fig;
    }
    if (isPush || mode.startsWith("squat") || mode.startsWith("bodyweight")) {
      const ch = isPush ? [[11, 13, 15], [12, 14, 16]] : [[23, 25, 27], [24, 26, 28]];
      const tArr = [], aArr = [];
      for (const s of samples) {
        const p = s.pts;
        const vals = ch.map(([a, b, cc]) =>
          p?.[a]?.v > 0.3 && p?.[b]?.v > 0.3 && p?.[cc]?.v > 0.3 ? angDeg(p[a], p[b], p[cc]) : NaN)
          .filter(Number.isFinite);
        if (vals.length) { tArr.push(s.t * kT); aArr.push(vals.reduce((x, y) => x + y, 0) / vals.length); }
      }
      if (aArr.length < 8) { curveDiag.reason = `${isPush ? "elbow" : "knee"} angle: only ${aArr.length} frames had the joint clearly visible (need 8)`; return null; }
      const you = tArr.map((t, i) => ({ x: t, y: aArr[i] }));
      const bot = isPush ? 90 : 100, top = 180;
      /* Ideal rep anchored on her own bottom, at HER measured tempo: how long
         the descent and the recovery actually took in the trace. Rep spacing is
         only the fallback — most clips report one scored rep, and assuming a
         2 s wave would misjudge a slow grinder and a fast bounce alike. */
      const anchor = reps.find(r => r.scored) || reps.find(r => r.compliant) || reps[0];
      const tA = anchor ? +anchor.t * kT : medArr(tArr);
      let iA = 0;
      for (let i = 1; i < tArr.length; i++) if (Math.abs(tArr[i] - tA) < Math.abs(tArr[iA] - tA)) iA = i;
      const topish = top - 15;                       // "back near lockout"
      let iUp0 = iA; while (iUp0 > 0 && aArr[iUp0] < topish) iUp0--;
      let iUp1 = iA; while (iUp1 < tArr.length - 1 && aArr[iUp1] < topish) iUp1++;
      let halfDown = Math.max(0.25, Math.min(2, tArr[iA] - tArr[iUp0]));
      let halfUp = Math.max(0.25, Math.min(2, tArr[iUp1] - tArr[iA]));
      if (reps.length >= 2) {                        // many reps read the period directly
        const gaps = reps.slice(1).map((r, i) => +r.t - +reps[i].t).filter(g => g > 0.2);
        if (gaps.length) {
          const h = Math.max(0.3, medArr(gaps) * kT / 2);
          if (Math.abs(h - (halfDown + halfUp) / 2) > 0.4) { halfDown = h; halfUp = h; }
        }
      }
      const period = halfDown + halfUp;
      const ideal = [];
      for (const k of [-1, 0, 1]) {
        const tc = tA + k * period;                  // bottom of each rep
        for (const [f, y] of [[-halfDown, top], [-halfDown / 2, (top + bot) / 2], [0, bot],
                              [halfUp / 2, (top + bot) / 2], [halfUp, top]]) {
          const x = tc + f;
          if (x >= tArr[0] && x <= tArr[tArr.length - 1]) ideal.push({ x, y });
        }
      }
      if (ideal.length < 4) { curveDiag.reason = `ideal template fell outside the clip window (rep period ${period.toFixed(2)} s)`; return null; }
      /* pen lifts over any gap longer than 2.5 frame periods (joints hidden) */
      const tGap = (() => {
        const d = [];
        for (let i = 1; i < tArr.length; i++) if (tArr[i] > tArr[i - 1]) d.push(tArr[i] - tArr[i - 1]);
        return Math.max(0.05, (d.length ? medArr(d) : 0.05) * 2.5);
      })();
      const cAngle = chartCanvas({
        title: isPush ? "Elbow angle across the reps \u2014 you vs. ideal" : "Knee angle across the reps \u2014 you vs. ideal",
        xLabel: "time (s)", yLabel: isPush ? "elbow angle (\u00b0)" : "knee angle (\u00b0)",
        yMin: 0, yMax: 200, yTicks: [0, 50, 100, 150, 200],
        series: [{ color: "#94a3b8", dash: [14, 10], pts: ideal }, { color: "#2563eb", pts: you, maxGap: tGap }],
        legend: [{ label: `ideal rep (bottom at ${bot}\u00b0)`, color: "#94a3b8" }, { label: "you (measured)", color: "#2563eb" }]
      });
      const capAngle = isPush
        ? "Grey dashed = the ideal push-up wave at YOUR tempo: full lockout at the top (180\u00b0), controlled down to 90\u00b0 elbow, a crisp pause-free reversal, full lockout again. Blue = your measured elbow angle each frame. Where your waves turn BEFORE reaching the dashed bottom, that rep came up short; flat tops mean the elbows never locked out."
        : "Grey dashed = the ideal squat wave at YOUR tempo: from standing (180\u00b0 knee) down to thigh-parallel (\u2248100\u00b0) and back to full extension, same depth every rep. Blue = your measured knee angle. Waves that turn early = shallow reps; growing gaps between successive bottoms = depth fading with fatigue.";

      /* Squats get a second, body-centre view: hip height above the floor line,
         zeroed at the athlete's OWN full-extension line. That is the paper's
         squat signal (body-centre height), and it shows what the knee angle
         cannot — whether she returns to full extension between reps. */
      let cBody = null, capBody = "";
      if (!isPush) {
        const gm = Array.isArray(rep.geom?.hipHm) && rep.geom.hipHm.length === samples.length &&
          Number.isFinite(rep.geom.base) ? rep.geom : null;
        if (gm) {
          /* Full-extension line: the hip level she MAINTAINS at the top of the
             trace — the most populated 2 cm band just under the 98th percentile
             of GROUNDED values. The depth metric's percentile baseline sits a few
             cm low when a window holds barely any standing time, and the whole
             blue wave then floats above the ideal; a single pose spike must not
             set the line either, hence modal band over the max. Feet-off-floor
             frames are excluded, or a jump in the clip would become "standing". */
          const st = standLineOf(gm.hipHm, gm.nearAir, gm.base);
          const standLine = st.line, standHow = st.how;
          /* Grounded frames are the squat trace; airborne ones are drawn apart
             so a jump inside a squat clip stays visible without dragging the
             squat waves flat or pretending to be a rep. */
          const pts = [], airPts = [];
          for (let i = 0; i < samples.length; i++) {
            if (!Number.isFinite(gm.hipHm[i])) continue;
            const p = { x: samples[i].t * kT, y: (gm.hipHm[i] - standLine) * 100 };
            (gm.nearAir && gm.nearAir[i] ? airPts : pts).push(p);
          }
          const dip = Math.max(10, Math.min(45, (lastCfg.heightCm || 170) * 0.15));
          const idealB = pts.length >= 8
            ? idealDepthWaveTemplate(dip, tA, halfDown, halfUp, pts[0].x, pts.at(-1).x) : [];
          curveDiag.standLine = standHow;
          if (pts.length >= 8 && idealB.length >= 4) {
            cBody = chartCanvas({
              title: "Body-centre (hip) height through the reps \u2014 you vs. ideal",
              xLabel: "time (s)", yLabel: "hip height vs. full extension (cm, estimated)", zeroLine: 0,
              series: [{ color: "#94a3b8", dash: [14, 10], pts: idealB },
                       { color: "#2563eb", pts, maxGap: tGap },
                       ...(airPts.length >= 2 ? [{ color: "#cbd5e1", dash: [3, 6], pts: airPts, maxGap: tGap }] : [])],
              legend: [{ label: `ideal rep (${dip.toFixed(0)} cm hip drop)`, color: "#94a3b8" },
                       { label: "you (feet down)", color: "#2563eb" },
                       ...(airPts.length >= 2 ? [{ label: "feet off floor \u2014 not reps", color: "#cbd5e1" }] : [])]
            });
            capBody = `Grey dashed = perfect-depth reps at YOUR tempo: hips fall about ${dip.toFixed(0)} cm below your full-extension line (15% of your height) and come all the way back up to it, identical every rep. Blue = your hip midpoint above the detected floor line, zeroed at the height you HOLD at the top of the clip (feet-down frames only). Read the troughs: a blue bottom above the dashed trough is a shallow rep; bottoms stepping progressively higher are depth lost to fatigue; a wave that never reaches the zero line means you are not standing fully between reps. Frames where the feet leave the floor (a jump in this clip) are left out — a jump is not a squat rep.`;
          }
        }
      }
      const cPrimary = cBody || cAngle;
      if (!cPrimary) { curveDiag.reason = "chart could not be drawn from this data"; return null; }
      const out = { url: cPrimary.toDataURL("image/png"), cap: cBody ? capBody : capAngle };
      if (cBody && cAngle) { out.url2 = cAngle.toDataURL("image/png"); out.cap2 = capAngle; }
      curveDiag.reason = `rendered (${isPush ? "elbow" : "knee"} angle${cBody ? " + body-centre height" : ""}, ${you.length} frames, ${reps.length} reps detected, ideal period ${period.toFixed(2)} s = ${halfDown.toFixed(2)} down + ${halfUp.toFixed(2)} up)`;
      return out;
    }
    curveDiag.reason = `no curve defined for "${rep.mode}"`;
  } catch (e) {
    curveDiag.reason = `curve failed: ${e?.message || e}`;   // a missing graph must never break the report
  }
  return null;
}

function renderReport(rep) {
  $("results").classList.remove("hidden");
  /* The frame-review panel is shown where it is actually needed, not everywhere:
     game/broadcast footage (camera moves make the auto-detection untrustworthy),
     any jump whose grade had to be WITHHELD (confirming two frames is the way
     back to a grade), or when the athlete's own marks are already in play. A clean
     tripod jump squat that validated on its own does not get shown manual marks. */
  const jumpMode = /Jump/.test(rep.mode || "");
  const gameClip = /Jump analysis/i.test(rep.mode || "");
  const reviewNeeded = gameClip || rep.score == null || reviewMarks.takeoffT != null;
  $("reviewPanel").classList.toggle("hidden", !(jumpMode && reviewNeeded));
  if (jumpMode && reviewNeeded) paintMarks();
  if (rep.score == null) {
    /* Lead with what could NOT be measured, and say what happens next — a
       number on an unverified jump is worse than no number. */
    $("scoreBig").textContent = "—";
    if (/Jump/.test(rep.mode || "")) {
    $("gradeLabel").textContent = `${rep.mode} · no grade — jump height unavailable`;
    /* The withheld grade must come with its own way out, right here at the
       headline — a paragraph telling you about a panel you have to find
       yourself is a dead end half the time. */
    $("scoreSummary").innerHTML = `Jump height unavailable · Review takeoff and landing. No validated flight phase was found, so no composite grade is given and every estimate that depends on the rejected measurement (velocity, power, benchmark tier) is withheld. The results below are what this clip still supports — angles and symmetry, each labeled with what it is worth.
      <div class="run-row" style="margin-top:8px"><button class="btn warn" id-goReview>🎯 Confirm takeoff &amp; landing to get a grade</button>
      <span class="note">Two marked frames are enough: the height is then timed between them alone.</span></div>`;
    $("scoreSummary").querySelector("[id-goReview]").onclick = () => {
      $("reviewPanel").classList.remove("hidden");
      $("reviewPanel").scrollIntoView({ behavior: "smooth", block: "center" });
      status("Step to the frame where the feet LEAVE the floor → press ▲ takeoff. Then the first frame the foot is back down → ▼ landing. Then press ▶ Analyze again — it reuses the pose data and re-scores in seconds.");
    };
    } else {
      /* Other modes can withhold too: a burpee clip with zero complete chains
         used to still print a composite, and a good push-up half carried an
         unfinished chain to a B. The halves stay on screen, labeled as halves. */
      $("gradeLabel").textContent = `${rep.mode} · no grade — ${(rep.noGrade || "measurement unavailable").split(" — ")[0]}`;
      $("scoreSummary").textContent = `${rep.noGrade || "Measurement unavailable"}. No composite grade is given, because every figure a chain grade would rest on presumes links this clip never showed. The sub-scores and cues below are the parts this clip still supports, each labeled with what it is worth — partials, not a burpee grade. Retake: one uncut rep showing every link — floor phase → push-up → feet recovered → jump — whole body in frame from the side.`;
    }
  } else {
    $("scoreBig").textContent = rep.score;
    /* Rep-test headline is a COUNT of burpees, not a 0-100 grade — showing it
       inside the grade machinery (gradeFor) would read 14 reps as an "F". */
    $("gradeLabel").textContent = rep.test
      ? `${rep.mode} · ${rep.test.count} of ${rep.test.attempted} chains counted · ${rep.test.pace.toFixed(1)} reps/min`
      : `${rep.mode} · ${gradeFor(rep.score)}`;
    $("scoreSummary").textContent = rep.test
      ? `Big number = completed burpees (push-up AND jump detected) that started inside the ${rep.test.capLabel} window — the clock starts at your first rep, not at video start. Form flags stay on the breakdown rows as warnings; only a MISSING LINK (no push-up or no jump) takes a rep out of the count. Re-test this same length to build the reps-over-time trend in the history panel below.` +
       (rep.test.shortBy > 0.5 ? ` ⚠ This recording stops ${rep.test.shortBy.toFixed(1)} s BEFORE the ${rep.test.capLabel} mark — nothing after the last frame could be counted, so ${rep.test.count} is a FLOOR, not your result. Record with the camera running past the buzzer.` : "")
      : `Composite biomechanics score for the reps in this clip (quality-weighted, not rep count).`;
    /* A clean tripod jump that validated on its own never gets the manual-mark panel
       (it is clutter when the detector is right) — but "the detector is right" is not
       always the athlete's read, and with no way to open the panel the only way back to
       the takeoff frame was reloading the page. One button, only where the panel is
       hidden, and it opens the same review the withheld grade gets. */
    if (/Jump/.test(rep.mode || "") && !rep.test && !/Jump analysis/i.test(rep.mode || "") &&
        reviewMarks.takeoffT == null) {
      $("scoreSummary").insertAdjacentHTML("beforeend",
        ` <div class="run-row" style="margin-top:8px"><button class="btn ghost" id-revealReview>🎯 Check or change the takeoff / landing marks</button>` +
        `<span class="note">The detector got a clean flight here, so the frame-review panel stayed hidden. Open it to step frame by frame and mark the two moments yourself — your marks outrank the detection, and ✕ under any mark resets that one alone. Press ▶ Analyze again afterwards.</span></div>`);
      $("scoreSummary").querySelector("[id-revealReview]").onclick = () => {
        $("reviewPanel").classList.remove("hidden");
        paintMarks();
        $("reviewPanel").scrollIntoView({ behavior: "smooth", block: "center" });
        status("Step ⏴/⏵ one analyzed frame at a time. Mark ① takeoff where the feet leave the floor, ② landing at the first frame the foot is back down, then ▶ Analyze again — it reuses the pose data and re-scores in seconds.");
      };
    }
  }
  /* Baseline comparison FIRST, because the result of it is part of the answer:
     this block pushes a card into rep.feedback and rep.perspective, and it used to run
     AFTER those two panels were rendered — so the baseline appeared in the .txt report
     and the PDF but never on the screen it was written for. An athlete's OWN previous
     attempts are the default yardstick; population scales are context, not the verdict.
     Sessions are compared only when the setup that changes the ruler matches, and only
     metrics BOTH clips measured are diffed — the rest is left out by statement, never
     guessed. */
  try {
    if (rep.score != null) {
      const prov0 = currentProv(rep);
      const prior = loadSessions().filter(x => x.mode === rep.mode && Number.isFinite(x.score) &&
        provDiffs(x.prov, prov0).filter(d => !/^app version: /.test(d)).length === 0).slice(-5);
      if (!prior.length) {
        /* No comparable session is a result too, and it needs a reason: sessions saved
           before the rule set carried a version stamp count as UNKNOWN rules, not as
           today's, and pretending otherwise is how a rule change gets read as fatigue. */
        const dropped = loadSessions().filter(x => x.mode === rep.mode && Number.isFinite(x.score) && provDiffs(x.prov, prov0).length);
        if (dropped.length) {
          /* provDiffs prints `second argument → first`, so pass the OLD session last to
             read it as then → now — the same order the history rows use. */
          const why = provDiffs(prov0, dropped[0].prov);
          rep.feedback.unshift({ level: "info", area: "Baseline paused", t: null,
            tip: `${dropped.length} earlier session${dropped.length > 1 ? "s of" : " of"} this test are stored, but not under this exact setup (${why.slice(0, 3).join(" · ")}). Sessions saved before the scoring rule set carried a version stamp count as unknown rules rather than today's, so the app will not subtract them as if the ruler had never changed — no baseline is quoted this time. From this session on, the stamp is stored and comparisons resume; the older rows stay in the history, labeled.` });
        }
      }
      if (prior.length) {
        const base = prior.reduce((a, x) => a + x.score, 0) / prior.length;
        const d = rep.score - base;
        /* What counts as a change? The workbook's acceptance check is that change labels
           reflect MEASURED repeatability, so the athlete's own repeat-day spread of this
           same test in this same setup sets the threshold: typical error is the SD of
           those scores and a change must clear 1.96·√2·TE to be 95% likely real. Until
           three separate days are stored, the 4-point default stays in force — and the
           card says out loud that the number is the app's assumption, not a measurement. */
        const rb = repeatability(loadSessions(), rep.mode, prov0, rep.score);
        const noise = rb?.sdc95 ? Math.max(2, Math.round(rb.sdc95)) : 4;
        const movers = [];
        for (const k of Object.keys(rep.subs)) {
          const vals = prior.map(x => x.subs ? x.subs[k] : null).filter(Number.isFinite);
          if (!vals.length || rep.subs[k] == null) continue;
          const diff = rep.subs[k] - vals.reduce((a, v) => a + v, 0) / vals.length;
          if (Math.abs(diff) >= noise) movers.push([k, diff]);
        }
        movers.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
        const mv = movers.slice(0, 3).map(([k, v]) => `${k} ${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(0)}`).join(" · ");
        rep.baseline = { n: prior.length, score: base, delta: d };
        rep.feedback.unshift({ level: Math.abs(d) < noise ? "info" : d > 0 ? "good" : "warn", area: "Your baseline", t: null,
          tip: `Your own baseline on this test (${prior.length} prior session${prior.length > 1 ? "s" : ""} stored on this device, same setup): composite ${base.toFixed(0)}; this attempt ${rep.score} (${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(0)}). ${mv ? "Biggest measured changes: " + mv + "." : "No sub-score moved by " + noise + "+ points — this attempt matches your baseline within the noise measured from your own repeats."} Only sub-scores BOTH the baseline clips and this clip measured are compared; anything the older clips could not measure is left out instead of guessed. ${rb?.te
            ? `Repeatability measured from you: ${rb.n} graded attempts on ${rb.days} different days, typical error ${rb.te.toFixed(1)} points, so a change has to clear about ${noise} to be worth believing.`
            : `Only ${rb?.days ?? 1} day of repeats is stored, so the ±${noise} noise floor applied here is the app's default assumption rather than your measurement — two more sessions on different days and this card sizes the noise from your own data.`}` });
        if (Array.isArray(rep.perspective)) rep.perspective.unshift({ tier: "level",
          txt: `Against YOUR OWN previous attempts of this test (baseline ${base.toFixed(0)} from ${prior.length} stored session${prior.length > 1 ? "s" : ""} in the same setup): this attempt scores ${rep.score} (${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(0)}). That self-comparison is the default yardstick; the population figures below are context only.` });
      }
    }
  } catch { /* history is optional, the analysis is not */ }


  /* A sub-score can be null — "not measured" is a result, and it is shown as one rather
     than as a zero-length bar that reads like a catastrophic score. */
  $("subscores").innerHTML = Object.entries(rep.subs).map(([k, v]) =>
    v == null
      ? `<div class="sub"><span>${k}</span><div class="bar"><div class="fill" style="width:0"></div></div><b title="${String(rep.subNotes?.[k] || "not measurable in this clip — its weight was folded into the other sub-scores").replace(/"/g, "'")}" style="cursor:help">n/a</b></div>`
      : `<div class="sub"><span>${k}</span><div class="bar"><div class="fill ${v>=80?'g':v>=60?'y':'r'}" style="width:${v}%"></div></div><b>${v}</b></div>`).join("");

  $("perspective").innerHTML = rep.perspective.map(r =>
    `<p class="persp ${r.tier}">${r.txt}</p>`).join("");

  /* Every number on this page came out of a rule set, and a rule set has a version.
     Printed as a metric, so it reaches the report, the .txt export and the PDF without
     being typed into any of them by hand, and stored with the session so a score can
     always be traced back to the rules that produced it. */
  if (Array.isArray(rep.metrics) && !rep.metrics.some(([k]) => k === "Scoring rules"))
    rep.metrics.push(["Scoring rules", RULES_VERSION,
      "the threshold and weight set that produced this score — two sessions must share it before the app compares their scores, and it travels into the session history and the CSV record"]);

  $("metrics").innerHTML = rep.metrics.map(([k, v, note]) =>
    `<div class="metric"><div class="mk">${k}</div><div class="mv">${v}</div><div class="mn">${note || "&nbsp;"}</div></div>`).join("");

  /* Run stability — the pipeline is not bit-identical between runs: the decoder
     hands over slightly different frames and the frame-to-frame tracker follows
     them slightly differently, so the same clip can score a few points apart.
     Rather than promise precision, the app MEASURES its own spread on the video
     you keep re-running and says what a real change has to clear. */
  if (videoName) {
    const prov0 = currentProv(rep);
    const prior = loadSessions()
      .filter(x => x.mode === rep.mode && x.file === videoName && Number.isFinite(x.score) &&
        provDiffs(x.prov, prov0).filter(d => !/^app version: /.test(d)).length === 0)
      .slice(-4);
    if (prior.length && Number.isFinite(rep.score)) {
      const scores = [...prior.map(x => x.score), rep.score];
      const spread = Math.max(...scores) - Math.min(...scores);
      rep.feedback.push({ level: "info", area: "Run stability", t: null,
        tip: `Analysis ${scores.length} of this exact clip in this exact setup: ${scores.join(" / ")}. Re-runs on reused pose data are identical by design; a spread like this comes from independent captures (tick \u21bb Re-track pose), where decoder timing and the frame-to-frame tracker differ by pixels. Until a change between sessions clears about ${Math.max(4, spread + 1)} points, treat it as measurement noise — confirm with a re-track or a fresh clip before believing a trend that small.` });
    }
  }

  const ico = { good: "🟢", ok: "🟡", warn: "⚠️", bad: "🔴", info: "💡" };
  /* Task 5 — shared frame seeker: pause on the cue's frame with overlay drawn. */
  const seekTo = t => {
    const tt = Math.max(0, t);
    srcVideo.pause();
    srcVideo.currentTime = tt;
    drawOverlayAt(tt);
    $("videoWrap").scrollIntoView({ behavior: "smooth", block: "center" });
  };

  /* Task 7 — per-repetition evidence table, every row seeking to its rep. */
  const rp = $("repPanel"), rt = $("repTable");
  if (Array.isArray(rep.reps) && rep.reps.length) {
    rp.classList.remove("hidden");
    rt.innerHTML = rep.reps.map((x, k) =>
      `<div class="reprow"><button class="seekbtn" data-t="${(+x.t).toFixed(3)}">▶ rep ${k + 1}</button>` +
      `<span class="repcell">${(+x.t).toFixed(2)} s${x.scored ? " · scored" : ""}</span>` +
      x.cells.map(c => `<span class="repcell">${c}</span>`).join("") +
      (x.compliant ? `<span class="repok">✓ form rules met</span>` : `<span class="repno">✗ rejected — ${x.why}</span>`) +
      `</div>`).join("");
    rt.querySelectorAll(".seekbtn").forEach(b => b.onclick = () => seekTo(+b.dataset.t));
  } else rp.classList.add("hidden");

  /* Movement curve — figure-style plots for this mode: the ideal rep shape
     (dashed) overlaid on your measured trace. A mode may return a second view
     (e.g. squats get body-centre height AND knee angle). Skips itself silently
     when the clip doesn't have enough clean data to draw honestly. */
  {
    const cp = $("curvePanel");
    const cu = movementCurve(rep);
    if (cu) {
      cp.classList.remove("hidden");
      const fig = (url, cap, tag) =>
        `<figure style="margin:0 0 14px"><img src="${url}" alt="movement curve ${tag}" style="width:100%;height:auto;border:1px solid #e2e8f0;border-radius:10px">` +
        `${cap ? `<figcaption style="font-size:12.5px;color:#475569;line-height:1.5;margin-top:6px">${cap}</figcaption>` : ""}</figure>`;
      $("curveWrap").innerHTML = fig(cu.url, cu.cap, "1") + (cu.url2 ? fig(cu.url2, cu.cap2, "2") : "");
      $("curveCap").textContent = "Both curves are reconstructed from joint positions in your video, not from a force plate or a goniometer — the SHAPE is the message; treat the exact numbers as estimates.";
    } else {
      cp.classList.add("hidden");
      $("curveWrap").innerHTML = "";
    }
  }

  /* Task 5 — one cue is the priority: the earliest breakdown. Cues that know
     their event frame get a ▶ button that pauses the video on that frame. */
  const firstBad = rep.feedback.findIndex(f => f.level === "bad");
  $("feedback").innerHTML = rep.feedback.map((f, i) => {
    const seek = Number.isFinite(f.t) ? `<button class="seekbtn" data-t="${f.t.toFixed(3)}">▶ show frame</button>` : "";
    const prio = i === firstBad ? `<span class="prio">priority — fix this first</span>` : "";
    return `<div class="fb ${f.level}"><div class="fbh">${ico[f.level]} <b>${f.area}</b> ${prio}${seek}</div><div>${f.tip}</div></div>`;
  }).join("");
  $("feedback").querySelectorAll(".seekbtn").forEach(b => b.onclick = () => seekTo(+b.dataset.t));

  saveSession(rep);   // EVERY attempt is stored, graded or not: an ungraded one carries a blank score plus its reason, never a 0
  renderHistory(rep);

  $("results").scrollIntoView({ behavior: "smooth" });
}

/* ── Player sizing: no browser letterbox math at all ─────────────────────────
   object-fit: contain is UA-computed, and its cropping/zooming of rotated
   phone video is flaky across browsers. Since we know the video's exact
   aspect ratio, size the wrapper to it directly: the element box then IS the
   picture — impossible to crop or zoom, and the overlay maps 1:1. */
function fitPlayer() {
  const v = srcVideo, wrap = $("videoWrap");
  if (!v.videoWidth || !v.videoHeight) return;
  const ratio = v.videoWidth / v.videoHeight;
  const avail = wrap.parentElement ? wrap.parentElement.clientWidth - 44 : 960;   // minus panel padding
  const maxH = Math.min(520, Math.max(320, window.innerHeight * 0.55));
  wrap.style.width = Math.max(220, Math.min(avail, maxH * ratio)) + "px";
  wrap.style.aspectRatio = v.videoWidth + " / " + v.videoHeight;
}
srcVideo.addEventListener("loadedmetadata", fitPlayer);
/* The video element fires its own "resize" whenever its presented size changes
   (rotation metadata applying late, codec switching tracks) — that is exactly the
   moment the wrapper aspect and any painted skeleton go stale. Re-fit and repaint. */
srcVideo.addEventListener("resize", () => {
  fitPlayer();
  if (samples.length) drawOverlayAt(srcVideo.currentTime);
});
window.addEventListener("resize", () => {
  fitPlayer();
  if (samples.length) drawOverlayAt(srcVideo.currentTime);
});
new ResizeObserver(() => {
  fitPlayer();
  /* The wrapper resized → the video-pixel→screen mapping changed. Repaint even
     while paused, or the cached last paint sits visibly off the athlete until
     something else happens to trigger a redraw. */
  if (samples.length) drawOverlayAt(srcVideo.currentTime);
}).observe(srcVideo);

/* skeleton overlay synced to playback */
function paintSkeleton(ctx, p, unit = 1) {
  /* unit = video-pixels per on-screen pixel, so lines/dots keep the same
     visible weight whether the clip is 4K wide or a downscaled portrait. */
  const pairs = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[0,11],[0,12],[0,7],[0,8]];
  ctx.lineWidth = 4 * unit;
  for (const [a, b] of pairs) {
    if (p[a].v < 0.3 || p[b].v < 0.3) continue;
    ctx.strokeStyle = (a+b) % 2 ? "#4ade80" : "#38bdf8";
    ctx.beginPath(); ctx.moveTo(p[a].x, p[a].y); ctx.lineTo(p[b].x, p[b].y); ctx.stroke();
  }
  for (const pt of p.slice(11)) {
    if (pt.v < 0.3) continue;
    ctx.fillStyle = "#fbbf24";
    ctx.beginPath(); ctx.arc(pt.x, pt.y, 5 * unit, 0, 7); ctx.fill();
  }
}
function nearestSample(t) {
  let best = samples[0];
  for (const s of samples) if (Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
  return best;
}
/* Smooth playback: timeupdate fires only ~4-15x/s, and snapping to the
   nearest sampled frame makes the skeleton stutter behind the video.
   Interpolate landmark positions between the two surrounding analyzed
   frames (binary search, samples are time-ordered) and repaint on every
   animation frame while playing. */
function lerpLandmarks(t) {
  const S = samples;
  if (!S.length) return null;
  if (t <= S[0].t) return S[0].pts;
  let last = S.length - 1;
  if (t >= S[last].t) return S[last].pts;
  let lo = 0, hi = last;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (S[m].t <= t) lo = m; else hi = m; }
  const a = S[lo], b = S[hi];
  const f = Math.max(0, Math.min(1, (t - a.t) / Math.max(1e-6, b.t - a.t)));
  const out = new Array(a.pts.length);
  for (let i = 0; i < a.pts.length; i++) {
    const pa = a.pts[i], pb = b.pts[i];
    out[i] = { x: pa.x + (pb.x - pa.x) * f, y: pa.y + (pb.y - pa.y) * f, v: (pa.v + pb.v) / 2 };
  }
  return out;
}
/* The canvas covers the whole video ELEMENT, but object-fit:contain draws the
   picture inside a smaller, centered rectangle (letterboxed). Painting in raw
   video pixels stretched to the element put the skeleton off the athlete —
   wildly so on portrait phone clips. Map video pixels → the contain rect. */
function videoContentRect() {
  const vw = srcVideo.videoWidth, vh = srcVideo.videoHeight;
  const ew = srcVideo.clientWidth, eh = srcVideo.clientHeight;
  if (!vw || !vh || !ew || !eh) return null;
  const s = Math.min(ew / vw, eh / vh);
  const w = vw * s, h = vh * s;
  return { x: (ew - w) / 2, y: (eh - h) / 2, w, h, s };
}
function drawOverlayAt(t) {
  if (!samples.length || !srcVideo.videoWidth) return;
  const rect = videoContentRect();
  if (!rect) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(srcVideo.clientWidth * dpr), h = Math.round(srcVideo.clientHeight * dpr);
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  octx.setTransform(1, 0, 0, 1, 0, 0);
  octx.clearRect(0, 0, overlay.width, overlay.height);
  octx.setTransform(dpr * rect.s, 0, 0, dpr * rect.s, dpr * rect.x, dpr * rect.y);
  const pts = lerpLandmarks(t);
  if (pts) paintSkeleton(octx, pts, 1 / rect.s);
}
/* keep the mapping honest when the window/layout changes */
window.addEventListener("resize", () => { if (samples.length) drawOverlayAt(srcVideo.currentTime); });
new ResizeObserver(() => { if (samples.length) drawOverlayAt(srcVideo.currentTime); }).observe(srcVideo);
srcVideo.addEventListener("timeupdate", () => {
  const w = samplesInfo?.trim;
  // play just the analyzed window: wrap around at its end, never yank a paused scrub
  // (skipped while the clip exporter owns the playhead)
  if (clipRecording) return;
  if (w && !srcVideo.paused && srcVideo.currentTime > w.to) srcVideo.currentTime = w.from;
  /* Only earn the right to show the overlay when there IS an analysis behind it:
     after a mode switch cleared the samples, playing the raw clip must not
     re-reveal the overlay canvas (a leftover paint would flash back). */
  if (samples.length) overlay.classList.remove("hidden");
});
/* Repaint the skeleton on every animation frame while playing: timeupdate is
   far too slow (~4-15 Hz) to look attached to a 30-120 fps video. When the
   video is paused, the timeupdate/seek handlers keep the last paint current. */
(function overlayLoop() {
  if (samples.length && !srcVideo.paused && !clipRecording)
    drawOverlayAt(srcVideo.currentTime);
  requestAnimationFrame(overlayLoop);
})();
/* one fresh paint whenever playback stops (pause, seek-end, ended) */
["pause", "ended", "seeked"].forEach(ev => srcVideo.addEventListener(ev, () => {
  if (samples.length && !clipRecording) drawOverlayAt(srcVideo.currentTime);
}));

/* Vertical (9:16) crop that FOLLOWS the subject — for phone viewing. Per analyzed
   frame, take the visible-landmark bounding box, pad it so headroom at the top of
   a jump is included, expand to 9:16, keep it inside the source frame, then smooth
   center and size over ~0.25 s so the crop glides instead of jittering. The crop
   is computed from every sampled frame at once, so it can look ahead — real
   camera operators do the same, which is why their pans start before the move. */
function subjectCrops(samples, vw, vh) {
  const AR = 9 / 16;
  const raw = samples.map(s => {
    const pts = s.pts.filter(p => p && p.v > 0.3);
    if (pts.length < 4) return { cx: vw / 2, cy: vh / 2, h: vh };
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    const bw = Math.max(...xs) - Math.min(...xs), bh = Math.max(...ys) - Math.min(...ys);
    // height fits the subject with a fifth of slack; width is then fixed by 9:16,
    // so a wide stance that would clip the elbows grows the box back out.
    let h = Math.min(vh, Math.max(vh * 0.45, bh * 1.25, (bw * 1.25) / AR));
    let w = h * AR;
    if (w > vw) { w = vw; h = Math.min(vh, w / AR); }
    return { cx: (Math.max(...xs) + Math.min(...xs)) / 2, cy: (Math.max(...ys) + Math.min(...ys)) / 2, h };
  });
  const n = samples.length;
  const dt = n > 1 ? (samples.at(-1).t - samples[0].t) / (n - 1) : 1 / 30;
  const win = Math.max(1, Math.round(0.125 / Math.max(dt, 1e-6)));      // ±~0.125 s: symmetric glide
  const box = (arr, i) => {
    let a = 0, b = 0;
    for (let k = Math.max(0, i - win); k <= Math.min(n - 1, i + win); k++) { a += arr[k].cx; b += arr[k].cy; }
    const c = Math.min(n - 1, Math.max(0, i + win)) - Math.max(0, i - win) + 1;
    return { cx: a / c, cy: b / c, h: arr[i].h };
  };
  return raw.map((r, i) => {
    const g = box(raw, i);
    const h = Math.min(vh, Math.max(vh * 0.4, r.h));
    const w = h * AR;
    const cx = Math.min(vw - w / 2, Math.max(w / 2, g.cx));              // never crop outside the picture
    const cy = Math.min(vh - h / 2, Math.max(h / 2, g.cy));
    return { x: cx - w / 2, y: cy - h / 2, w, h };
  });
}

/* =========================================================
   ANALYZED-CLIP EXPORT — the report you can send.
   Records ONLY the window that was scored (segment + auto-trim
   applied — the exact frames the landmarks came from), with the
   skeleton, rep verdicts, event markers and a timeline burned
   into the picture. Recorded live off the decoded video, so the
   pixels are the same ones the pose model saw — nothing is
   re-made-up. mp4 when the browser can mux it, webm otherwise.
========================================================= */
let clipBadMime = null;   // a codec that recorded zero bytes gets skipped on later attempts

$("clipBtn").onclick = async () => {
  if (!lastReport || !samples.length) { status("Run an analysis first — the clip exports what was scored.", true); return; }
  if (!window.MediaRecorder || !HTMLCanvasElement.prototype.captureStream) {
    status("This browser cannot record video clips (no MediaRecorder). The PDF and .txt reports still work.", true); return;
  }
  const t0 = samples[0].t, t1 = samples.at(-1).t;
  const btn = $("clipBtn"); btn.disabled = true;
  const wasPaused = srcVideo.paused, wasTime = srcVideo.currentTime, wasRate = srcVideo.playbackRate;

  /* Export canvas. Vertical mode renders 720x1280 and, per frame, blits only the
     subject-tracking 9:16 slice of the source (subjectCrops above), so the phone
     gets a tall shot that follows the athlete instead of a small figure in a wide
     frame. Original mode keeps the source resolution — same pixel space the
     landmarks live in. */
  const vertical = !!$("clipVertical")?.checked;
  const sw = srcVideo.videoWidth || 1280, sh = srcVideo.videoHeight || 720;
  const crops = vertical ? subjectCrops(samples, sw, sh) : null;
  const cropAt = t => crops[samples.indexOf(nearestSample(t))];
  const ecv = document.createElement("canvas");
  ecv.width = vertical ? 720 : sw; ecv.height = vertical ? 1280 : sh;
  const ec = ecv.getContext("2d");
  const W = ecv.width, H = ecv.height, sc = Math.max(1, (vertical ? W : H) / 360);   // HUD scale

  /* rep lookup for the burnt-in verdict badges */
  const reps = Array.isArray(lastReport.reps) ? lastReport.reps : [];
  const repAt = t => { let hit = null; for (const r of reps) if (t >= r.t - 0.05 && (!hit || r.t > hit.t)) hit = r; return hit; };
  /* event markers (Jump puts crouch/takeoff/apex/land on rep.ev) */
  const evs = lastReport.ev && typeof lastReport.ev === "object"
    ? Object.entries(lastReport.ev).map(([k, v]) => [k, v]).filter(([, v]) => Number.isFinite(v)) : [];

  function drawHud(t) {
    /* top banner: what this clip is — short text, maxWidth-clamped so it
       can never run off the edge like the old full-grade string did */
    ec.fillStyle = "rgba(10,12,18,.72)"; ec.fillRect(0, 0, W, 34 * sc);
    ec.fillStyle = "#e8e6e3"; ec.font = `600 ${13 * sc}px system-ui`; ec.textBaseline = "middle";
    ec.fillText(`${lastReport.mode} · app ${APP_VERSION.split(" ")[0]}`, 10 * sc, 17 * sc, W - 150 * sc);
    ec.textAlign = "right"; ec.fillText(t.toFixed(2) + " s", W - 10 * sc, 17 * sc); ec.textAlign = "left";

    /* persistent score card — the rating itself, sized for a phone screen.
       A withheld grade is never burned in as a red zero: the card only
       exists when there is a grade, and the honest headline is already
       printed in the mode banner above. */
    if (lastReport.test) {
      /* No grade to burn into the video: the answer is a COUNT. gradeFor() would read
         "14 reps" as 14 out of 100 and stamp the letter that number earns — an F on a
         conditioning test whose only question was how many she could finish. */
      const uc = Math.min(W, H) / 420;
      const cw2 = Math.min(W * 0.58, 210 * uc), cx = W - cw2 - 8 * uc;
      const cy = 34 * sc + 8 * uc, chh = 80 * uc;
      ec.fillStyle = "rgba(37,99,235,.88)";
      ec.beginPath();
      if (ec.roundRect) ec.roundRect(cx, cy, cw2, chh, 14 * uc); else ec.rect(cx, cy, cw2, chh);
      ec.fill();
      ec.fillStyle = "#fff"; ec.textAlign = "right";
      ec.font = `800 ${46 * uc}px system-ui`;
      ec.fillText(String(lastReport.test.count), cx + cw2 - 12 * uc, cy + 32 * uc);
      ec.font = `600 ${12.5 * uc}px system-ui`;
      ec.fillText(`${lastReport.test.count} REPS · ${lastReport.test.capLabel.toUpperCase()} WINDOW · A COUNT, NOT A GRADE`, cx + cw2 - 12 * uc, cy + 62 * uc, cw2 - 26 * uc);
      ec.textAlign = "left";
    } else if (lastReport.score != null) {
      const uc = Math.min(W, H) / 420;                       // card scale from the frame's short side
      const grade = gradeFor(lastReport.score);
      const gLetter = (grade.trim()[0] || "?").toUpperCase();
      const gWord = (grade.split("\u2014")[1] || grade).trim();
      const cw2 = Math.min(W * 0.58, 210 * uc), cx = W - cw2 - 8 * uc;
      const cy = 34 * sc + 8 * uc, chh = 80 * uc;
      ec.fillStyle = lastReport.score >= 80 ? "rgba(34,197,94,.88)"
        : lastReport.score >= 55 ? "rgba(234,179,8,.88)" : "rgba(220,38,38,.88)";
      ec.beginPath();
      if (ec.roundRect) ec.roundRect(cx, cy, cw2, chh, 14 * uc); else ec.rect(cx, cy, cw2, chh);
      ec.fill();
      ec.fillStyle = "#fff";
      ec.font = `800 ${46 * uc}px system-ui`;
      ec.fillText(gLetter, cx + 12 * uc, cy + chh / 2 + 2 * uc);
      ec.textAlign = "right";
      ec.font = `800 ${36 * uc}px system-ui`;
      ec.fillText(String(lastReport.score), cx + cw2 - 12 * uc, cy + 30 * uc);
      ec.font = `600 ${12.5 * uc}px system-ui`;
      ec.fillText(`SCORE / 100 · ${gWord}`.toUpperCase(), cx + cw2 - 12 * uc, cy + 60 * uc, cw2 - 26 * uc);
      ec.textAlign = "left";
    }

    /* event markers: label the frame it happens on (takeoff/landing/apex/crouch) */
    const NAMES = { takeoffT: "TAKEOFF", landT: "LANDING", apexT: "APEX", crouchT: "BOTTOM", plantT: "PLANT" };
    for (const [k, v] of evs) if (Math.abs(t - v) < 0.12) {
      ec.fillStyle = "rgba(56,189,248,.85)";
      ec.font = `700 ${12 * sc}px system-ui`;
      ec.fillText(NAMES[k] || k, W / 2 - 34 * sc, 58 * sc);
    }
    /* current rep badge: number, cells, verdict */
    const r = repAt(t);
    if (r) {
      const k = reps.indexOf(r) + 1;
      const txt = `rep ${k} · ${(r.cells || []).join(" · ")} ${r.compliant ? "✓" : "✗ " + (r.why || "")}`;
      ec.font = `600 ${12 * sc}px system-ui`;
      const w = Math.min(W - 20 * sc, ec.measureText(txt).width + 16 * sc);
      ec.fillStyle = r.compliant ? "rgba(34,197,94,.82)" : "rgba(220,38,38,.82)";
      ec.fillRect(8 * sc, H - 62 * sc, w, 20 * sc);
      ec.fillStyle = "#fff"; ec.fillText(txt, 16 * sc, H - 52 * sc, w - 12 * sc);
    }
    /* timeline: the analyzed window, reps as ticks, playhead */
    const bar = H - 24 * sc, span = Math.max(0.01, t1 - t0);
    ec.fillStyle = "rgba(255,255,255,.25)"; ec.fillRect(8 * sc, bar, W - 16 * sc, 3 * sc);
    for (const rp of reps) {
      ec.fillStyle = rp.compliant ? "#4ade80" : "#f87171";
      ec.fillRect(8 * sc + (rp.t - t0) / span * (W - 16 * sc), bar - 3 * sc, 2 * sc, 9 * sc);
    }
    ec.fillStyle = "#fbbf24";
    ec.fillRect(8 * sc + Math.max(0, Math.min(1, (t - t0) / span)) * (W - 16 * sc), bar - 4 * sc, 3 * sc, 11 * sc);
  }

  const mime = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm"]
    .filter(m => m !== clipBadMime)      // skip whatever recorded zero bytes last time
    .find(m => MediaRecorder.isTypeSupported(m)) || "";
  const stream = ecv.captureStream(30);
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 10_000_000 } : undefined);
  const chunks = [];
  rec.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data); };
  const stopped = new Promise(res => rec.onstop = res);

  /* one paint pass: decoded video frame + skeleton + HUD */
  const paint = () => {
    const t = srcVideo.currentTime;
    if (crops) {
      const c = cropAt(t);
      ec.drawImage(srcVideo, c.x, c.y, c.w, c.h, 0, 0, W, H);
      /* landmarks are SOURCE-pixel coordinates: map them through the crop so the
         skeleton lands exactly on the athlete inside the vertical slice. */
      ec.setTransform(W / c.w, 0, 0, H / c.h, -c.x * W / c.w, -c.y * H / c.h);
      const ptsC = lerpLandmarks(t); if (ptsC) paintSkeleton(ec, ptsC);
      ec.setTransform(1, 0, 0, 1, 0, 0);
    } else {
      ec.drawImage(srcVideo, 0, 0, W, H);
      /* same coordinate-space care as the crop branch: landmarks are source
         pixels; the export canvas may be a different size. */
      ec.setTransform(W / srcVideo.videoWidth, 0, 0, H / srcVideo.videoHeight, 0, 0);
      const ptsF = lerpLandmarks(t); if (ptsF) paintSkeleton(ec, ptsF, srcVideo.videoWidth / W);
      ec.setTransform(1, 0, 0, 1, 0, 0);
    }
    drawHud(t);
  };

  status("Recording the analyzed window in real time — keep this tab visible…");
  clipRecording = true;
  srcVideo.pause(); srcVideo.playbackRate = 1;
  let iv = 0, stopAsap = false, finish = () => {};
  try {
    /* Seek ONLY when we need to: assigning currentTime its own value fires no
       'seeked' event, and waiting for one would hang forever — that was the
       missing-download bug. A slow decoder gets 2 s, then paints anyway. */
    if (Math.abs(srcVideo.currentTime - t0) > 0.005) {
      srcVideo.currentTime = t0;
      await new Promise(r => {
        const done = () => { clearTimeout(to); r(); };
        const to = setTimeout(done, 2000);
        srcVideo.addEventListener("seeked", done, { once: true });
      });
    }
    paint();

    /* Paint loop drives the stream. The wall-clock deadline is the honest escape
       hatch: a hidden tab or a stalled decoder must end the file, not hang it. */
    const budget = (t1 - t0) * 1000 * 3 + 8000;
    const t0wall = Date.now();
    const finished = new Promise(res => finish = res);
    const loop = () => {
      paint();
      if (srcVideo.currentTime >= t1 || srcVideo.ended || Date.now() - t0wall > budget) stopAsap = true;
      if (stopAsap) { finish(); return; }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    rec.start(250);
    try { await srcVideo.play(); }   // muted + user gesture: should never reject; if it does, say so
    catch (e) { stopAsap = true; finish(); status("The browser refused to play the video, so nothing was recorded.", true); }
    iv = setInterval(() => {
      const pct = Math.max(0, Math.min(100, Math.round((srcVideo.currentTime - t0) / Math.max(0.01, t1 - t0) * 100)));
      if (Date.now() - t0wall > budget) { stopAsap = true; finish(); return; }
      status(`Recording analyzed clip… ${pct}%`);
    }, 400);
    srcVideo.addEventListener("ended", () => { stopAsap = true; finish(); }, { once: true });
    await finished;
    clearInterval(iv); iv = 0;
    srcVideo.pause();
    try { rec.stop(); } catch (e) {}
    await stopped;

    /* Save — with an honest failure path: zero bytes is a bug to name, not silence. */
    const bytes = chunks.reduce((n, c) => n + c.size, 0);
    if (!bytes) {
      clipBadMime = mime;   // don't offer the same dead codec again next click
      status(`The recorder produced no video data (codec: ${mime || "browser default"}). Try once more — the app will fall back to another format; if it repeats, the PDF report still holds everything the numbers show.`, true);
    } else {
      const ext = mime.includes("mp4") ? "mp4" : "webm";
      const name = `JumpLab ${(lastReport.mode || "").replace(/[^\w -]/g, "").replace(/\s+/g, "-").toLowerCase()} ${t0.toFixed(1)}-${t1.toFixed(1)}s${vertical ? "-9x16" : ""}.${ext}`;
      const url = URL.createObjectURL(new Blob(chunks, { type: mime || "video/webm" }));
      const a = document.createElement("a");
      a.href = url; a.download = name;
      document.body.appendChild(a); a.click(); a.remove();       // detached anchors are blocked by some browsers
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
      status(`Clip saved — ${name} (${(bytes / 1e6).toFixed(1)} MB) · only the analyzed window (${(t1 - t0).toFixed(1)} s), skeleton and verdicts burnt in${vertical ? " · vertical 9:16 crop following the subject" : ""}${mime.includes("mp4") ? "" : " · webm because this browser cannot mux mp4"}.`);
    }
  } catch (e) {
    status("Clip export failed: " + (e && e.message ? e.message : e) + " — the report and its numbers are unaffected.", true);
  } finally {
    if (iv) clearInterval(iv);
    clipRecording = false;
    srcVideo.pause();
    srcVideo.currentTime = wasTime; if (!wasPaused) srcVideo.play(); srcVideo.playbackRate = wasRate;
    btn.disabled = false;
  }
};

$("exportBtn").onclick = () => {
  if (!lastReport) return;
  const r = lastReport;
  const txt = [
    `JumpLab report — ${r.mode} — ${new Date().toLocaleString()}`,
    lastCfg ? `Athlete: ${showLb(lastCfg.bodyweightKg)} BW + ${showLb(lastCfg.loadKg)} load · ${showFtIn(lastCfg.heightCm)} tall · ${lastCfg.level} · ${lastCfg.sport}` : "",
    samplesInfo ? `Sampling: ${samplesInfo.frames} poses @ ~${samplesInfo.effective} fps (source ${samplesInfo.source || "unknown"} fps)` +
      (samplesInfo.trim ? ` · window ${samplesInfo.trim.from.toFixed(2)}-${samplesInfo.trim.to.toFixed(2)} s (${samplesInfo.trim.trimmed.toFixed(1)} s dead time cut, ${samplesInfo.trim.how})` : "") : "",
    headlineLine(r), "",
    "SUB-SCORES", ...Object.entries(r.subs).map(([k, v]) => `  ${k}: ${v == null ? `not measured here${r.subNotes?.[k] ? " — " + r.subNotes[k] : ""} (weight folded into the rest)` : v}`), "",
    "METRICS", ...r.metrics.map(([k, v, n]) => `  ${k}: ${v} ${n ? "(" + n + ")" : ""}`), "",
    "PERSPECTIVE", ...r.perspective.map(p => "  • " + p.txt), "",
    "COACHING FEEDBACK", ...r.feedback.map(f => `  [${f.level.toUpperCase()}] ${f.area}: ${f.tip}`)
  ].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([txt], { type: "text/plain" }));
  a.download = "jumplab-report.txt"; a.click();
};

/* =========================================================
   PDF REPORT EXPORT
   jsPDF is pulled from the CDN the first time it is needed — the page
   itself never waits on it. The document is rebuilt from lastReport,
   the same object the page renders, so PDF and screen always agree.
========================================================= */
/* The headline a report leads with. On a rep test it is a COUNT of completed burpees in
   a window; everywhere else it is a 0-100 quality grade, and it can be withheld. The
   screen says which in words (renderReport's headline block); until now the exports did
   not — they ran the count through gradeFor(), so 14 burpees printed "14/100" with the
   letter that score earns, and a withheld grade printed "null/100". Every text surface
   goes through here so the three of them cannot drift apart again. */
const headlineLine = r => r.test
  ? `Result: ${r.test.count} completed reps in the ${r.test.capLabel} window — a COUNT, not a /100 grade (pace ${r.test.pace.toFixed(1)} reps/min${r.test.shortBy > 0.5 ? `; the video ends ${r.test.shortBy.toFixed(1)} s before the mark, so this count is a floor` : ""})`
  : r.score == null
  ? `Score: none — ${/Jump/.test(r.mode || "") ? "jump height unavailable, review takeoff and landing" : (r.noGrade || "measurement unavailable")}`
  : `Score: ${r.score}/100 · ${gradeFor(r.score)}`;
const gradeFor = score =>
  score >= 90 ? "S — Elite mechanics" : score >= 80 ? "A — Excellent" :
  score >= 70 ? "B — Good, fine-tune below" : score >= 55 ? "C — Fair, fix priority items" : "D — Rebuild the pattern";

/* jsPDF's standard fonts are WinAnsi-encoded: map the arrows, ticks and
   emoji the coaching text uses onto ASCII, then drop anything left that
   the font could not draw, so the PDF never shows garbled boxes. */
const pdfSafe = s => String(s)
  .replace(/[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE0F}\u{200D}]/gu, "")
  .replace(/→|⟶/g, "->").replace(/←|⟵/g, "<-").replace(/↑/g, "^").replace(/↓/g, "v")
  .replace(/[≈]/g, "~").replace(/≥/g, ">=").replace(/≤/g, "<=").replace(/±/g, "+/-")
  .replace(/✓/g, "(ok)").replace(/✗|✘/g, "(no)").replace(/×/g, "x")
  .replace(/[^\x09\x0A\x0D\x20-\x7E\xA0-\xFF\u2018\u2019\u201C\u201D\u2013\u2014\u2026]/g, "");

let pdfBusy = false;
const loadPdfLib = () => loadPdfLib.p ??= new Promise((res, rej) => {
  const s = document.createElement("script");
  s.src = "https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js";
  s.onload = () => res(window.jspdf.jsPDF);
  s.onerror = () => { loadPdfLib.p = null; rej(new Error("PDF library failed to download — check the connection and try again.")); };
  document.head.appendChild(s);
});


/* Charts must go into the PDF as JPEG, not the PNG the screen uses. jsPDF copies
   JPEG bytes straight through, but for a PNG — whose canvas export always carries
   an alpha channel — it unpacks the pixels and stores raw scanlines plus a second
   soft-mask image, which turned a 70 KB graph into 1.2 MB of report. Flattening
   onto white first is required, since JPEG has no transparency, and at q0.92 the
   lines and labels come out identical to the screen at the size we print them. */
function chartForPdf(dataUrl) {
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => {
      const c = document.createElement("canvas");
      c.width = im.naturalWidth || im.width;
      c.height = im.naturalHeight || im.height;
      const g = c.getContext("2d");
      g.fillStyle = "#ffffff";
      g.fillRect(0, 0, c.width, c.height);
      g.drawImage(im, 0, 0);
      res(c.toDataURL("image/jpeg", 0.92));
    };
    im.onerror = () => rej(new Error("chart image would not load"));
    im.src = dataUrl;
  });
}

/* ── Snapshot frames for the PDF ───────────────────────────────────────────
   Each feedback cue carries the clip time (f.t) it was judged at. For the
   report we pause on that exact frame, blit the decoded picture plus the
   interpolated skeleton onto an offscreen canvas, and hand jsPDF a JPEG.
   The seek borrows the exporter's playhead lock (clipRecording) so the
   trim-loop and overlay repaints cannot yank the playhead mid-shot. */
async function captureReportSnapshots(feedback) {
  const map = new Map();
  const v = srcVideo;
  if (!v.videoWidth || !samples.length) return map;
  const prio = { bad: 0, warn: 1, ok: 2, good: 3, info: 4 };
  const dur = isFinite(v.duration) ? v.duration : Infinity;
  const cands = feedback
    .filter(f => Number.isFinite(f.t) && f.t >= 0 && f.t <= dur)
    .sort((a, b) => (prio[a.level] ?? 9) - (prio[b.level] ?? 9));
  const picks = [];
  for (const f of cands) {
    if (picks.length >= 5) break;                                // keep the PDF svelte
    if (picks.some(p => Math.abs(p.t - f.t) < 0.12)) continue;  // same moment twice
    picks.push(f);
  }
  picks.sort((a, b) => a.t - b.t);                              // seek forward, cheap seeks
  if (!picks.length) return map;

  const wasPaused = v.paused, prevT = v.currentTime;
  clipRecording = true;
  v.pause();
  try {
    for (const [n, f] of picks.entries()) {
      status(`Capturing coaching snapshots for the PDF… ${n + 1}/${picks.length}`);
      const t = Math.max(0, Math.min(dur - 0.001, f.t));
      try {
        if (Math.abs(v.currentTime - t) > 0.004) {
          const seeked = waitEvent(v, "seeked");
          v.currentTime = t;
          await withTimeout(seeked, 8000, "Snapshot seek");
        }
      } catch { continue; }                       // this frame never arrived — skip it
      const vw = v.videoWidth, vh = v.videoHeight;
      if (!vw || !vh) continue;
      const s = Math.min(1, 960 / vw);            // cap width so the PDF stays small
      const c = document.createElement("canvas");
      c.width = Math.round(vw * s); c.height = Math.round(vh * s);
      const cx = c.getContext("2d");
      try { cx.drawImage(v, 0, 0, c.width, c.height); } catch { continue; }
      const pts = lerpLandmarks(t);
      if (pts) { cx.setTransform(s, 0, 0, s, 0, 0); paintSkeleton(cx, pts, 1 / s); cx.setTransform(1, 0, 0, 1, 0, 0); }
      map.set(f, { url: c.toDataURL("image/jpeg", 0.82), w: c.width, h: c.height, t });
    }
  } finally {
    clipRecording = false;
    try { v.currentTime = prevT; } catch { /* best effort */ }
    if (!wasPaused) v.play().catch(() => {});
    status("Building PDF report…");
  }
  return map;
}

$("pdfBtn").onclick = async () => {
  if (!lastReport || pdfBusy) return;
  pdfBusy = true; $("pdfBtn").disabled = true;
  try {
    status("Building PDF report…");
    const JsPDF = await loadPdfLib();
    const snaps = await captureReportSnapshots(lastReport.feedback || []);
    /* If no cue carried a clip time, fall back to the rep moments themselves
       so every report gets at least one picture of the actual movement. */
    let keyFrames = new Map();
    if (!snaps.size) {
      const reps = Array.isArray(lastReport.reps) ? lastReport.reps : [];
      let kt = reps.filter(x => Number.isFinite(+x.t)).slice(0, 3)
        .map((x, k) => ({ level: "info", area: `Reference frame ${k + 1}`, t: +x.t }));
      if (!kt.length && samplesInfo?.trim)
        kt = [{ level: "info", area: "Reference frame", t: (samplesInfo.trim.from + samplesInfo.trim.to) / 2 }];
      keyFrames = await captureReportSnapshots(kt);
    }
    const doc = new JsPDF({ unit: "mm", format: "a4" });
    const W = 210, H = 297, M = 14, r = lastReport;
    const ink = [30, 41, 59], body = [51, 65, 85], sub = [100, 116, 139];
    const lvCol = { good: [22, 163, 74], ok: [202, 138, 4], warn: [234, 88, 12], bad: [220, 38, 38], info: [71, 85, 105] };
    const setFill = c => doc.setFillColor(c[0], c[1], c[2]);
    const setText = c => doc.setTextColor(c[0], c[1], c[2]);
    const wrap = (t, w) => doc.splitTextToSize(pdfSafe(t), w);
    let y = 0;
    const need = h => { if (y + h > H - 18) { doc.addPage(); y = M; } };
    const section = t => {
      need(16);
      doc.setFont("helvetica", "bold"); doc.setFontSize(11.5); setText(ink);
      doc.text(pdfSafe(t), M, y);
      y += 1.6; setFill([30, 41, 59]); doc.rect(M, y, 26, 0.7, "F");
      y += 5.4;
    };

    /* header band */
    setFill([30, 41, 59]); doc.rect(0, 0, W, 26, "F");
    doc.setTextColor(255, 255, 255); doc.setFont("helvetica", "bold"); doc.setFontSize(16);
    doc.text("JumpLab", M, 11.5);
    doc.setFont("helvetica", "normal"); doc.setFontSize(10.5);
    doc.text(pdfSafe(r.mode), M, 19);
    doc.setFontSize(8.5); doc.setTextColor(148, 163, 184);
    doc.text(new Date().toLocaleString(), W - M, 11.5, { align: "right" });
    doc.text("single-camera biomechanics report", W - M, 19, { align: "right" });
    y = 34;

    /* athlete & sampling provenance */
    doc.setFontSize(8.5); setText(sub);
    for (const m of [
      lastCfg ? `Athlete: ${showLb(lastCfg.bodyweightKg)} bodyweight + ${showLb(lastCfg.loadKg)} load  |  ${showFtIn(lastCfg.heightCm)} tall  |  ${lastCfg.level}  |  ${lastCfg.sport}` : "",
      `Method: ${MODEL_NAME} pose landmarks + rule-based scoring (nothing learns from your videos)  |  app ${APP_VERSION}  |  scoring rules ${RULES_VERSION}  |  ${lastCfg?.view ?? "?"} view${lastCfg?.variant && lastCfg.variant !== "auto" ? "  |  position filter: " + lastCfg.variant : ""}`,
      samplesInfo ? `Sampling: ${samplesInfo.frames} poses at ~${samplesInfo.effective} fps (source ${samplesInfo.source || "unknown"} fps)` +
        (samplesInfo.trim ? `  |  analyzed window ${samplesInfo.trim.from.toFixed(2)}-${samplesInfo.trim.to.toFixed(2)} s (${samplesInfo.trim.trimmed.toFixed(1)} s of dead time cut: ${samplesInfo.trim.how})` : "") : "",
      r.manualUsed ? `Jump events: athlete-confirmed${r.manualUsed.plantT != null ? `  |  plant ${(+r.manualUsed.plantT).toFixed(3)} s` : ""}  |  takeoff ${(+r.manualUsed.takeoffT).toFixed(3)} s  |  landing ${(+r.manualUsed.landT).toFixed(3)} s (file time — the flight was timed between these frames)` : ""
    ].filter(Boolean)) { doc.text(pdfSafe(m), M, y); y += 4.6; }

    /* score card */
    y += 3; need(30);
    setFill([241, 245, 249]); doc.roundedRect(M, y, W - 2 * M, 26, 3, 3, "F");
    setText(ink); doc.setFont("helvetica", "bold"); doc.setFontSize(30);
    if (r.test) {
      /* A rep test has no quality grade to print. The count IS the result, the word
         "score" is taken out of it on purpose, and a truncated clip is named here too —
         a paper copy is exactly where a floor gets read as a result. */
      doc.text(String(r.test.count), M + 6, y + 17.5);
      doc.setFontSize(12);
      doc.text(pdfSafe(`${r.test.capLabel} rep test · ${r.test.count} of ${r.test.attempted} complete chains counted · ${r.test.pace.toFixed(1)} reps/min`), 46, y + 11.5);
      doc.setFont("helvetica", "normal"); doc.setFontSize(8.5); setText(sub);
      doc.text(wrap("This headline is a REPS COUNT, not a 0-100 quality grade: a rep counts when it has both links (floor phase and a feet-off-floor jump) and starts before the clock ends, so there is no letter grade and no pass mark attached to it." + (r.test.shortBy > 0.5 ? ` ⚠ The video ends ${r.test.shortBy.toFixed(1)} s BEFORE the ${r.test.capLabel} mark — nothing after the last frame could be counted, so this count is a FLOOR. Re-record with the camera running past the buzzer.` : ""), W - 2 * M - 36), 46, y + 17);
    } else if (r.score == null) {
      doc.text("—", M + 6, y + 17.5);
      doc.setFontSize(11);
      doc.text(pdfSafe(/Jump/.test(r.mode || "") ? "no grade — jump height unavailable"
        : `no grade — ${(r.noGrade || "measurement unavailable").split(" — ")[0]}`), 46, y + 11.5);
      doc.setFont("helvetica", "normal"); doc.setFontSize(8.5); setText(sub);
      doc.text(wrap(/Jump/.test(r.mode || "")
        ? "Jump height unavailable · Review takeoff and landing: no validated flight phase, so no composite grade is given and every estimate that depends on the rejected measurement is withheld. The sub-scores and cues below are what this clip still supports."
        : `${r.noGrade || "Measurement unavailable"}. No composite grade is given; the sub-scores and cues below are the parts this clip still supports, labeled as partials — an incomplete chain is not a burpee grade.`, W - 2 * M - 36), 46, y + 17);
    } else {
      doc.text(String(r.score), M + 6, y + 17.5);
      doc.setFontSize(12);
      doc.text(pdfSafe(gradeFor(r.score)), 46, y + 11.5);
      doc.setFont("helvetica", "normal"); doc.setFontSize(8.5); setText(sub);
      doc.text(wrap("Composite biomechanics score for the reps in this clip (quality-weighted, not rep count).", W - 2 * M - 36), 46, y + 17);
    }
    y += 32;

    /* sub-score bars */
    section("Sub-scores");
    const barX = M + 62, barW = W - 2 * M - 74;
    doc.setFontSize(9);
    for (const [k, v] of Object.entries(r.subs)) {
      need(7);
      doc.setFont("helvetica", "normal"); setText(ink);
      doc.text(pdfSafe(k), M, y + 3.6);
      if (v == null) {
        doc.setFont("helvetica", "italic"); setText([120, 113, 108]);
        doc.text(pdfSafe("not measured — " + (r.subNotes?.[k] || "its weight was folded into the other sub-scores")), barX, y + 3.6);
        y += 7; continue;
      }
      setFill([226, 232, 240]); doc.roundedRect(barX, y, barW, 4, 2, 2, "F");
      setFill(v >= 80 ? [34, 197, 94] : v >= 60 ? [234, 179, 8] : [239, 68, 68]);
      doc.roundedRect(barX, y, Math.max(4, barW * v / 100), 4, 2, 2, "F");
      doc.setFont("helvetica", "bold"); setText(ink);
      doc.text(String(v), W - M, y + 3.6, { align: "right" });
      y += 7;
    }
    y += 3;

    /* metrics table */
    section("Measured metrics");
    doc.setFontSize(8.6);
    for (const [k, v, note] of r.metrics) {
      const noteL = wrap(note || "", W - M - (M + 118));
      const h = Math.max(6.2, noteL.length * 3.4 + 2.8);
      need(h);
      doc.setFont("helvetica", "bold"); setText(ink); doc.text(pdfSafe(k), M, y + 3.6);
      setText([37, 99, 235]); doc.text(pdfSafe(v), M + 78, y + 3.6);
      doc.setFont("helvetica", "normal"); setText(sub);
      if (noteL[0]) doc.text(noteL, M + 118, y + 3.6);
      y += h - 0.8;
      doc.setDrawColor(226, 232, 240); doc.setLineWidth(0.2); doc.line(M, y, W - M, y);
      y += 1.6;
    }
    y += 3;

    /* Movement curve — the SAME figure the screen draws (ideal template dashed
       over the measured trace), rebuilt here from the same samples through the
       same function, so the PDF and the page can never disagree. Embedded as a
       JPEG at full page width, caption wrapped underneath. If the clip had too
       little clean data for an honest graph, movementCurve returns null and the
       section is simply absent — a missing graph must never cost the report. */
    let curve = null;
    try { curve = movementCurve(r); } catch { curve = null; }
    if (curve && typeof curve.url === "string" && curve.url.startsWith("data:image")) {
      const iw = W - 2 * M, ih = iw * 0.58;                 // chart canvases are 1000x580
      need(16 + ih + 8);                                    // keep heading with its figure
      section("Movement curve — you vs. ideal");
      for (const g of [{ url: curve.url, cap: curve.cap },
                       ...(curve.url2 ? [{ url: curve.url2, cap: curve.cap2 }] : [])]) {
        try {
          const capL = wrap(g.cap || "", W - 2 * M);
          need(ih + 6 + capL.length * 3.3 + 5);          // figure keeps its caption with it
          doc.addImage(await chartForPdf(g.url), "JPEG", M, y, iw, ih);
          doc.setDrawColor(226, 232, 240); doc.setLineWidth(0.3); doc.rect(M, y, iw, ih);
          y += ih + 2.6;
          doc.setFont("helvetica", "normal"); doc.setFontSize(8.2); setText(sub);
          doc.text(capL.map(pdfSafe), M, y + 2.4);
          y += capL.length * 3.3 + 5;
        } catch { /* an image that will not embed must not sink the report */ }
      }
      y += 2;
    }

    /* repetition breakdown — every rep listed, rejected ones name their rule.
       The evidence is a variable number of measures now (a push-up row carries five), so
       nothing may be placed at a fixed column: the cells wrap under themselves and the
       verdict gets its own line, or a long "why" would run off the page edge. */
    if (Array.isArray(r.reps) && r.reps.length) {
      section("Repetition breakdown");
      doc.setFontSize(8.4);
      for (const [k, x] of r.reps.entries()) {
        const cellL = wrap(pdfSafe((x.cells || []).join("  \u00b7  ")), W - 2 * M - 46);
        const vL = wrap(pdfSafe(x.compliant ? "form rules met" : "REJECTED \u2014 " + (x.why || "rule not met")), W - 2 * M - 46);
        const rows = Math.max(cellL.length, 1) + vL.length;
        need(3.4 + rows * 3.5 + 3);
        doc.setFont("helvetica", "bold"); setText(ink);
        doc.text(pdfSafe(`Rep ${k + 1} @ ${(+x.t).toFixed(2)} s${x.scored ? " (scored)" : ""}`), M, y + 3.4);
        doc.setFont("helvetica", "normal"); setText([100, 116, 139]);
        doc.text(cellL, M + 46, y + 3.4);
        y += Math.max(cellL.length, 1) * 3.5;
        doc.setFont("helvetica", "bold"); setText(x.compliant ? [22, 163, 74] : [220, 38, 38]);
        doc.text(vL, M + 46, y + 3.4);
        y += vL.length * 3.5 + 2.4;
      }
      y += 3;
    }

    /* perspective */
    section("Perspective — where this puts you");
    doc.setFontSize(8.8); setText(body);
    for (const p of r.perspective) {
      /* the pass criterion is not commentary: it gets a bold face and its own rule colour */
      const isRule = p.tier === "rule";
      doc.setFont("helvetica", isRule ? "bold" : "normal");
      const L = wrap(p.txt, W - 2 * M - 5);
      const ph = L.length * 3.8 + 2.6;
      need(ph);
      setFill(isRule ? [217, 119, 6] : [30, 41, 59]); doc.rect(M, y - 0.6, 1.4, ph, "F");
      setText(isRule ? [15, 23, 42] : body);
      doc.text(L, M + 4, y + 2.8);
      y += ph + 1.4;
    }
    y += 3;

    /* Coaching feedback — each cue that has a snapshot is shown WITH the frame
       it was judged on (picture + skeleton), text flowing beside it. */
    const placeItem = (f, img) => {
      const title = f.area + (Number.isFinite(f.t) ? `  @ ${f.t.toFixed(2)} s` : "");
      const badge = iy => {
        setFill(lvCol[f.level] || lvCol.info);
        doc.roundedRect(M, iy, 16, 4.6, 2, 2, "F");
        doc.setTextColor(255, 255, 255); doc.setFont("helvetica", "bold"); doc.setFontSize(7.2);
        doc.text(f.level.toUpperCase(), M + 8, iy + 3.2, { align: "center" });
        setText(ink); doc.setFont("helvetica", "bold"); doc.setFontSize(9.2);
        doc.text(pdfSafe(title), M + 20, iy + 3.5);
      };
      if (img) {
        /* fit the frame inside a 92 x 60 mm box, text takes the rest of the line */
        const ar = img.w / img.h;
        let iw = Math.min(92, 60 * ar), ih = iw / ar;
        if (ih > 60) { ih = 60; iw = ih * ar; }
        const tw = Math.max(45, W - 2 * M - iw - 5);
        const L2 = wrap(f.tip || "", tw);
        const ph = 6.4 + Math.max(ih, L2.length * 3.6) + 4.0;
        need(ph + 2);
        badge(y);
        y += 6.4;
        doc.addImage(img.url, "JPEG", M, y, iw, ih);
        doc.setDrawColor(203, 213, 225); doc.setLineWidth(0.3); doc.rect(M, y, iw, ih);
        doc.setFont("helvetica", "normal"); doc.setFontSize(8.7); setText(body);
        doc.text(L2, M + iw + 5, y + 2.8);
        y += Math.max(ih, L2.length * 3.6) + 3.4;
      } else {
        const L = wrap(f.tip || "", W - 2 * M);
        const ph = 6.4 + L.length * 3.6 + 2.6;
        need(ph);
        badge(y);
        y += 6.4;
        doc.setFont("helvetica", "normal"); doc.setFontSize(8.7); setText(body);
        doc.text(L, M, y + 2.8);
        y += L.length * 3.6 + 3.4;
      }
    };
    section("Coaching feedback");
    for (const f of r.feedback) placeItem(f, snaps.get(f));
    if (keyFrames.size) {
      section("Key frames from your clip");
      doc.setFontSize(8.6); setText(sub);
      const cap = wrap("Frames from your clip at the analyzed moments, with the tracked joints overlaid.", W - 2 * M);
      need(cap.length * 3.6 + 8);
      doc.text(cap, M, y + 2.8); y += cap.length * 3.6 + 2.5;
      for (const [f, img] of keyFrames) placeItem(f, img);
    }

    /* footer on every page + save */
    const pages = doc.getNumberOfPages();
    for (let i = 1; i <= pages; i++) {
      doc.setPage(i);
      doc.setFontSize(7.2); setText([148, 163, 184]);
      doc.text("Estimates from 2-D video analysis - coaching-level approximations, not lab-grade data. Not medical advice.  Generated by JumpLab.", M, H - 8);
      doc.text(`${i} / ${pages}`, W - M, H - 8, { align: "right" });
    }
    doc.save(`jumplab-report-${new Date().toISOString().slice(0, 10)}.pdf`);
    status("PDF report saved — check your downloads.");
  } catch (e) {
    status(e && e.message ? e.message : String(e), true);
  } finally {
    pdfBusy = false; $("pdfBtn").disabled = false;
  }
};

/* =========================================================
   MAIN
========================================================= */
let clipRecording = false;   // owns the playhead while the clip exporter runs
let lastCfg = null;
let running = false;

$("cancelBtn").onclick = () => {
  cancelRequested = true;
  status("Cancelling after the current frame…", true);
};

/* Read-only debug hook — also what the repo's browser tests read. The module's own
   bindings are private by design; this exposes just enough to check what a report
   was actually built from. */
window.__jl = {
  get samples() { return samples; },
  get samplesInfo() { return samplesInfo; },
  get delegate() { return delegateInUse; },
  get detectedFps() { return detectedFps; },
  get video() { return srcVideo; },
  findWindow, bodyScale
};

/* ── Review-the-frames panel — athlete-confirmed jump events (game footage) ─
   A shaky or zooming broadcast camera fools the automatic foot-height
   detector; a human scrubbing the frames does not. Marks taken here ride into
   analyzeJump as cfg.manual and OUTRANK detection: the confirmed timestamps
   then flow into the score, the rep table, the graphs, the clip export and
   the PDF alike, so the app and the report can never disagree about which
   frames the flight was timed between. */
const reviewMarks = { plantT: null, takeoffT: null, landT: null };
/* A mark is a decision about two frames, and athletes get them wrong — the old
   design offered only Clear marks (all three at once) and "press ① again", which
   had a trap in it: re-marking the takeoff PAST an existing landing leaves a pair
   the scorer refuses to use (analyzeJump needs landing > takeoff), so the clip fell
   back to the auto-detector and the takeoff looked un-fixable except by reloading
   the page. Now every mark resets on its own, and an ordering that would void the
   pair drops the stale half and says so instead of failing silently. */
let marksNote = "";
const MARK_LABEL = { takeoffT: "takeoff", landT: "landing", plantT: "plant" };
function setMark(key, t) {
  marksNote = "";
  reviewMarks[key] = t;
  if (key === "takeoffT" && reviewMarks.landT != null && reviewMarks.landT <= t + 0.02) {
    const was = reviewMarks.landT;
    reviewMarks.landT = null;
    marksNote = `Takeoff reset to ${t.toFixed(3)} s. The landing mark was at ${was.toFixed(3)} s — ` +
      `at or before the new takeoff, and a flight timed backwards is not a jump, so the landing was ` +
      `cleared for you. Step ⏵ to the first frame the foot is back down and press ② ▼ landing. ` +
      `(Marks out of order are IGNORED entirely and the app reverts to its own detection — that is ` +
      `the usual reason a takeoff seems impossible to change.)`;
  }
  if (key === "plantT" && reviewMarks.takeoffT != null && t >= reviewMarks.takeoffT) {
    reviewMarks.plantT = null;
    marksNote = `A plant mark has to sit BEFORE the takeoff (${reviewMarks.takeoffT.toFixed(3)} s) — it is the last foot contact ` +
      `of the approach. What you just pressed was after it, so nothing was stored; step ⏴ back to that contact frame and press 👣 again.`;
  }
  frameEcho(); paintMarks();
}
function clearMark(key) {
  marksNote = "";
  reviewMarks[key] = null;
  if (key === "takeoffT" && reviewMarks.landT != null) {
    reviewMarks.landT = null;
    marksNote = `Takeoff cleared — and the landing with it, because a landing with nothing to time from scores nothing. ` +
      `Step ⏴/⏵ to the first frame the feet are off the floor and press ① ▲ takeoff, then mark ② ▼ landing after it. ` +
      `Press ▶ Analyze again when both are set.`;
  } else {
    const lab = MARK_LABEL[key];
    marksNote = `${lab[0].toUpperCase()}${lab.slice(1)} mark cleared — the button reads — again. ` +
      (key === "plantT"
        ? "The approach-rhythm cue goes back to n/a; press ▶ Analyze again to re-score without it."
        : `Step ⏴/⏵ to the right ${lab} frame and press ${key === "takeoffT" ? "① ▲ takeoff" : "② ▼ landing"}` +
          ` at the player position to replace it, then ▶ Analyze again.`);
  }
  frameEcho(); paintMarks();
}
function clearReviewMarks(announced) {
  reviewMarks.plantT = reviewMarks.takeoffT = reviewMarks.landT = null;
  marksNote = announced
    ? "All marks cleared — the app is back to what the camera detected on its own. Re-mark from the player position, or press ▶ Analyze again to re-score with no manual marks. Neither needs a page reload."
    : "";
  paintMarks();
}
function paintMarks() {
  const fmt = v => v == null ? "—" : v.toFixed(3) + " s";
  $("markTakeBtn").textContent = `① ▲ takeoff: ${fmt(reviewMarks.takeoffT)}`;
  $("markLandBtn").textContent = `② ▼ landing: ${fmt(reviewMarks.landT)}`;
  $("markPlantBtn").textContent = `👣 plant (optional): ${fmt(reviewMarks.plantT)}`;
  /* Per-mark reset chips appear only under marks that exist — a row of ✕ buttons
     for blanks would be noise, and the point is "undo THIS one" without touching
     the frames that were right. */
  $("markResetRow").classList.toggle("hidden",
    reviewMarks.plantT == null && reviewMarks.takeoffT == null && reviewMarks.landT == null);
  $("clearTakeBtn").classList.toggle("hidden", reviewMarks.takeoffT == null);
  $("clearLandBtn").classList.toggle("hidden", reviewMarks.landT == null);
  $("clearPlantBtn").classList.toggle("hidden", reviewMarks.plantT == null);
  /* One step at a time: landing is meaningless before a takeoff exists to time from,
     and marking both on the same frame (the old 0-ms trap) should be impossible. */
  const landBtn = $("markLandBtn");
  landBtn.disabled = reviewMarks.takeoffT == null;
  landBtn.title = reviewMarks.takeoffT == null ? "Set the takeoff first" : "The first frame the foot is back on the floor";
  const e = $("reviewEcho");
  if (!e) return;
  e.classList.remove("warnrow");
  if (marksNote) { e.classList.add("warnrow"); e.textContent = "⚠ " + marksNote; return; }
  if (reviewMarks.takeoffT == null) {
    e.textContent = "Step ⏴/⏵ to the FIRST frame where the feet are visibly off the floor → press ① ▲ takeoff. Then step forward to the first frame the foot is back down → press ② ▼ landing. Then press ▶ Analyze again — it reuses the pose data and re-scores in seconds.";
  } else if (reviewMarks.landT == null) {
    e.textContent = `Takeoff set at ${reviewMarks.takeoffT.toFixed(3)} s. Now step ⏵ forward to the FIRST frame the foot is back on the floor, then press ② ▼ landing. (Wrong takeoff frame? Step ⏴/⏵ back to the right one and press ① again — or ✕ reset takeoff to start that mark over without losing anything else.)`;
  } else {
    const ms = (reviewMarks.landT - reviewMarks.takeoffT) * 1000;
    if (ms <= 0) {
      e.classList.add("warnrow");
      e.textContent = `⚠ Your two marks are at the same spot — ${ms.toFixed(0)} ms of flight is not a jump, and the app will not score it as one. The usual cause: landing pressed before stepping forward. Step ⏵ to the first frame the foot is back down and press ② ▼ landing again — the takeoff mark stays where it is.`;
    } else if (ms > 1200) {
      e.classList.add("warnrow");
      e.textContent = `⚠ ${ms.toFixed(0)} ms of flight implies a ~1 m jump — not human. Either one mark is on the wrong frame, or this is slow-motion footage: set the Clip speed selector to ½ or ¼ first, then re-mark both frames.`;
    } else if (ms < 100) {
      e.textContent = `Flight ${ms.toFixed(0)} ms — that is a small hop, near the limit of what the frame rate can time (each frame is ~33 ms at 30 fps). If the feet clearly left the floor higher than that, re-check both marks.`;
    } else {
      e.textContent = `Flight ${ms.toFixed(0)} ms ✓ — takeoff ${reviewMarks.takeoffT.toFixed(3)} s → landing ${reviewMarks.landT.toFixed(3)} s. Press ▶ Analyze again to re-score with these marks — the run reuses the pose data already tracked, so it takes a second.`;
    }
  }
}
function frameStep(dt) {
  const fps = (samplesInfo && samplesInfo.effective) || Math.min(60, +($("fpsSel").value) || 30);
  srcVideo.pause();
  srcVideo.currentTime = Math.max(0, Math.min((srcVideo.duration || 1e9) - 1e-3, srcVideo.currentTime + dt / fps));
  try { drawOverlayAt(srcVideo.currentTime); } catch { /* overlay before the first analysis — the video picture steps alone */ }
}
function frameEcho() { const e = $("frameEcho"); if (e) e.textContent = srcVideo.currentTime.toFixed(3) + " s"; }
$("stepBackBtn").onclick = () => frameStep(-1);
$("stepFwdBtn").onclick = () => frameStep(1);
/* Every mark reads the playhead, so the playhead stops first: while the clip is
   playing, currentTime keeps moving between the frame she looked at and the
   timestamp setMark stores. frameStep() already pauses for the same reason. */
const markAt = key => { srcVideo.pause(); setMark(key, srcVideo.currentTime); };
$("markPlantBtn").onclick = () => markAt("plantT");
$("markTakeBtn").onclick = () => markAt("takeoffT");
$("markLandBtn").onclick = () => markAt("landT");
$("clearMarksBtn").onclick = () => clearReviewMarks(true);
$("clearTakeBtn").onclick = () => clearMark("takeoffT");
$("clearLandBtn").onclick = () => clearMark("landT");
$("clearPlantBtn").onclick = () => clearMark("plantT");
srcVideo.addEventListener("seeked", frameEcho);

async function runAnalysis() {
  if (running) return;              // two passes interleaving random seeks wreck both
  running = true;
  cancelRequested = false;
  const runT0 = performance.now();   // whole-analysis wall time, saved with the session (ENG-04)
  $("analyzeBtn").disabled = true;
  $("cancelBtn").classList.remove("hidden");
  try {
    $("results").classList.add("hidden");
    /* Bodyweight is an INPUT to the measurement, not a preference: it scales the load
       penalty and the load-scaled height target, and it is stored in the session's
       provenance. The old expression (value || 165) could not tell a typed-in 165 from
       an erased box, so an emptied field scored the clip against a weight she
       never entered and then reported that weight as if she had. Blank stops the run —
       and it stops it BEFORE the pose model downloads, because a blocked run should not
       cost 10 MB of bandwidth first. */
    const bwRaw = String($("bodyweightLb").value ?? "").trim();
    if (bwRaw === "" || !Number.isFinite(+bwRaw) || +bwRaw <= 0) {
      status("Bodyweight is blank or not a number. It is an input to the measurement (load penalty, load-scaled target), not a preference — type it in, or press Reset for the 165 lb default. Nothing was measured.", true);
      return;
    }
    status("Analyzing…");
    await ensureModel();
    const lb = +bwRaw;
    const loadLb = +$("loadLb").value || 0;
    const cfg = lastCfg = {
      bodyweightKg: lbToKg(lb),
      loadKg: lbToKg(loadLb),
      level: $("level").value,
      heightCm: heightCmFromInputs(),
      sport: $("sport").value,
      view: $("view").value,
      variant: (activeTab === "burpee" ? $("burpeeVariant").value : $("pushupVariant").value) || "auto",   // push-up position filter (Push-Up and Burpee tabs)
      testSec: activeTab === "burpee" ? (Number($("burpeeTask").value) || 0) : 0,   // burpee rep test: 0 = form grading, >0 = timed test, -1 = all-out whole clip
      /* The athlete rep counter, FORM mode only. A timed rep test reports a COUNT of
         what happened inside its window, so the declaration must not reach it — it
         would quietly shorten the window the count is measured in. Positive integers
         only; anything else stays null = "not declared", graded on what was detected.
         The declaration also rides in provenance, so a declared grade is never
         compared silently against a detected one. */
      repsDeclared: activeTab === "burpee" && !(Number($("burpeeTask").value) || 0)
        ? (Number.isFinite(+$("burpeeReps").value) && +$("burpeeReps").value > 0 ? Math.floor(+$("burpeeReps").value) : null) : null,
      squatProtocol: $("squatProtocol").value || "normal",   // squat protocol filter
      /* A slow-motion FILE is time-stretched — 240 fps shot written into a 120 fps
         file plays at ½ speed — so one of its file seconds is worth only 0.5 REAL
         seconds. The analyzers read timeScale as exactly that ratio (tFlight = file
         seconds × kT), which is the selector's own value. Dividing by it inverted the
         correction: a ¼-speed clip got kT = 4 instead of 0.25, flight time came out
         16× long, and jump height, which goes as t², 256× too tall. */
      timeScale: +($("clipSpeed").value) || 1,   // real seconds per file second
      manual: reviewMarks.takeoffT != null && reviewMarks.landT != null
        ? { plantT: reviewMarks.plantT, takeoffT: reviewMarks.takeoffT, landT: reviewMarks.landT } : null   // Review-panel confirmed frames
    };
    const aMode = activeTab === "pushup" ? "pushup" : activeTab === "squat" ? "squat" : activeTab === "burpee" ? "burpee" : "jump";
    /* Same video + same capture settings = same pose data, reused. Anything
       that changes WHICH frames get landmarked changes the key and forces a
       fresh pass. Analysis-only settings (protocol, position filter, view,
       level, clip speed) re-run instantly on the cached pose data. */
    const sampKey = `${videoName ?? "clip"}|${(srcVideo.duration || 0).toFixed(2)}|${$("fpsSel").value}|${$("trimChk").checked ? "trim" : "full"}|${aMode}`;
    if (!$("retrackChk").checked && poseCache && poseCache.key === sampKey) {
      samples = poseCache.samples;
      samplesInfo = poseCache.info;
      setProgress(1, "Reusing the pose data already tracked for this clip — same frames, same numbers. Tick \u21bb Re-track pose to landmark the video again from scratch.");
    } else {
      samples = await sampleVideo(+$("fpsSel").value, aMode, $("trimChk").checked);
      /* ONLY a pass that produced something is cacheable. The cancelled pass hands back
         the empty list it bails out with, and storing THAT under the clip's key made
         the next press read the cache, find nothing, and print a false verdict about
         footage that had already been tracked. */
      if (samples.length && !cancelRequested) poseCache = { key: sampKey, samples, info: samplesInfo };
    }
    if (!samples.length) {
      /* A .MOV, an undecodable track, or a browser with no QuickTime support —
         in every one of those cases conversion is more likely the fix than a
         retake, so offer the button right here. */
      if (!srcVideo.videoWidth || /\.mov$/i.test(videoName || "") || srcVideo.canPlayType("video/quicktime") === "")
        $("convertBtn").classList.remove("hidden");
      throw cancelRequested
        ? "Cancelled — nothing to report."
        : "No usable frames were decoded or no person was detected. If this is an iPhone .MOV (H.265/HEVC) clip, press the 🔁 Convert button to rebuild it as MP4 in your browser — otherwise use a clip where the whole body is visible and reasonably large in frame.";
    }

    /* Task 3 — recording quality is checked BEFORE scoring. An unmeasurable
       clip fails here with a concrete retake instruction, rather than producing
       a number that quietly rests on hidden joints or a moving camera. */
    const gate = qualityGate(samples, cfg, aMode === "pushup" ? "pushup" : aMode === "burpee" ? "burpee" : "jump");
    cfg.viewDetected = gate.view;
    if (gate.blockers.length) throw gate.blockers.join(" ");

    lastReport = aMode === "pushup" ? analyzePushUp(samples, cfg)
      : aMode === "squat" ? analyzeSquat(samples, cfg)
      : aMode === "burpee" ? analyzeBurpee(samples, cfg)
      : analyzeJump(samples, { ...cfg, view: cfg.view });
    if (lastReport.test) {
      /* The analyzer can only see the frames it was handed; the sampler knows how far the
         camera actually watched. passTo is the last second the landmarking pass reached,
         measured BEFORE auto-trim cut the dead tail, so a clip recorded to the buzzer
         cannot be accused of stopping early because its last 15 s were quiet. This can
         only relax the analyzer's floor, never create one. */
      const kTt = cfg.timeScale || 1;
      const watchedTo = Math.max(samplesInfo.passTo ?? 0, samples.length ? samples[samples.length - 1].t : 0);
      lastReport.test.shortBy = Math.max(0, lastReport.test.dur - Math.max(0, (watchedTo - lastReport.test.t0) * kTt));
    }
    lastReport.tab = aMode;   // which tab made this report — the tab switcher only shows a report on its own tab
    lastReport.gate = gate;
    {
      const lines = [...gate.warns.map(w => "⚠ " + w), ...gate.unavailable.map(u => "Not fully supported: " + u + ".")];
      lastReport.feedback.unshift({
        level: lines.length ? "warn" : "good", area: "Recording quality", t: null,
        tip: lines.length
          ? lines.join("  ") + (gate.warns.length ? "  Score what this clip can still show, but retest with a cleaner clip before trusting a number." : "  The angle-based results stay valid; only the affected measurements are discounted.")
          : "Passed: full body in frame, required joints visible, framing stable, camera view matches the profile, and a complete repetition was recorded — this is the best data the clip can give."
      });
    }
    lastReport.procMs = Math.round(performance.now() - runT0);   // stamped before saveSession reads it
    renderReport(lastReport);
    status(`Done. Analyzed ${samples.length} poses at ~${samplesInfo.effective} fps (${(lastReport.procMs / 1000).toFixed(1)} s on this machine)` +
      (samplesInfo.source ? ` (source: ${samplesInfo.source} fps)` : "") +
      (samplesInfo.capped ? ` — your ${samplesInfo.requested} fps choice was capped at the file's own frame rate.` : "") +
      (!samplesInfo.capped && samplesInfo.source && samplesInfo.effective && samplesInfo.effective < samplesInfo.source * 0.9
        ? ` — ${samplesInfo.effective} of the file's ${samplesInfo.source} frames per second were analyzed: this machine could not track every frame inside the time budget.` : "") +
      (samplesInfo.trim ? ` Cut ${samplesInfo.trim.trimmed.toFixed(1)} s of dead time (${samplesInfo.trim.how}); playing that window only.` : "") +
      (samplesInfo.budgetHit ? ` ⚠ PARTIAL RESULT: the time budget ran out, so these numbers come only from the frames it reached.` : "") +
      (samplesInfo.truncated > 0.5 ? ` ⚠ Only the first ${MAX_CLIP} s of this ${Math.round(samplesInfo.truncated + MAX_CLIP)} s clip was sampled — re-cut the file around the rep to analyze the rest.` : "") +
      " Scrub the video to see the tracked skeleton overlay.");
    /* The clip decoded, so any 🔁 Convert offer from an earlier failure is stale, and a
       stale one invites re-converting a clip that is already analyzed. */
    $("convertBtn").classList.add("hidden");
    if (samplesInfo.trim) { srcVideo.currentTime = samplesInfo.trim.from; srcVideo.play().catch(() => {}); }
    else srcVideo.play().catch(() => {});
  } catch (e) {
    const msg = typeof e === "string" ? e : (e && e.message) || String(e);
    if (/Packet timestamp|Graph has errors|CalculatorGraph|InputStreamHandler/i.test(msg)) {
      // The WASM graph is poisoned after this error; rebuild it before the next try.
      try { landmarker?.close?.(); } catch (ignored) { /* already dead */ }
      landmarker = null;
      status("Pose model hit an internal graph error and was reset — press ▶ Analyze to retry. If it repeats, shorten the clip or untick ✂ Auto-trim.", true);
    } else {
      status(msg + (typeof e === "string" ? "" :
        " — unexpected app error (not a verdict on your footage). Ctrl+Shift+R to reload fresh code and press Analyze again; if it returns, the athlete leaving the frame mid-rep is the usual trigger and the next release will name it as such."), true);
    }
    /* A run that ended in a message instead of a report still entered the trial
       flow — it goes in the failure ledger with a named cause (user cancels don't). */
    if (!/cancelled/i.test(msg)) { try { logFailure(activeTab, msg); renderFailures(); } catch { /* the ledger is optional */ } }
    console.error(e);
  } finally {
    running = false;
    cancelRequested = false;
    $("analyzeBtn").disabled = !srcVideo.src;
    $("cancelBtn").classList.add("hidden");
    /* setProgress hides the bar when it reaches 1, and a run that ends early never
       gets there: a cancelled or blocked run used to leave a half-full progress bar
       under its own error message, reading as "still working". */
    $("progressWrap").classList.add("hidden");
  }
}

/* The click handler stores the run's promise: fileInput.onchange waits for it rather
   than replacing srcVideo.src while the sampler is mid-seek on the OLD clip, which
   produced stalled decodes and sample timestamps taken from two videos at once. */
$("analyzeBtn").onclick = () => { runPromise = runAnalysis(); };

initHeightSelects();
try { renderFailures(); } catch { /* ledger panel not shown yet — it renders on the next result anyway */ }

/* Diagnostics handle. app.js is a module, so nothing outside it — including a
   test harness or a developer console — can otherwise see what was measured.
   Read-only getters, no side effects: window.JumpLab.samples, .lastCfg,
   .report, .movementCurve(report) tell you exactly why a graph did or didn't
   render. Safe to ignore in normal use. */
window.JumpLab = {
  version: APP_VERSION,
  movementCurve, hipForceTrace, hipKinematics, chartCanvas, bodyScale, curveDiag, pushFigures,
  get samples() { return samples; },
  get samplesInfo() { return samplesInfo; },
  get lastCfg() { return lastCfg; },
  get report() { return lastReport; },
};
