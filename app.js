import { FallDetector, HitDetector } from './detectors.js';

const LANDMARK_INDEX_MAP = {
  nose: 0,
  left_shoulder: 11,
  right_shoulder: 12,
  left_elbow: 13,
  right_elbow: 14,
  left_wrist: 15,
  right_wrist: 16,
  left_hip: 23,
  right_hip: 24,
  left_knee: 25,
  right_knee: 26,
  left_ankle: 27,
  right_ankle: 28,
};

const LANDMARK_LABELS = {
  nose: 'Nose',
  left_shoulder: 'Left shoulder',
  right_shoulder: 'Right shoulder',
  left_elbow: 'Left elbow',
  right_elbow: 'Right elbow',
  left_wrist: 'Left wrist',
  right_wrist: 'Right wrist',
  left_hip: 'Left hip',
  right_hip: 'Right hip',
  left_knee: 'Left knee',
  right_knee: 'Right knee',
  left_ankle: 'Left ankle',
  right_ankle: 'Right ankle',
};

const EDGES = [
  ['left_shoulder', 'right_shoulder'],
  ['left_shoulder', 'left_elbow'],
  ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'],
  ['right_elbow', 'right_wrist'],
  ['left_shoulder', 'left_hip'],
  ['right_shoulder', 'right_hip'],
  ['left_hip', 'right_hip'],
  ['left_hip', 'left_knee'],
  ['left_knee', 'left_ankle'],
  ['right_hip', 'right_knee'],
  ['right_knee', 'right_ankle'],
  ['nose', 'left_shoulder'],
  ['nose', 'right_shoulder'],
];

const STATE_COLORS = {
  'NO PERSON': '#4b5563',
  NORMAL: '#16a34a',
  MOVING: '#2563eb',
  SITTING: '#d97706',
  'POSSIBLE FALL': '#ea580c',
  'FALL DETECTED': '#dc2626',
  'HIT DETECTED': '#dc2626',
};

const video = document.getElementById('video');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const statusBadge = document.getElementById('statusBadge');
const alertBanner = document.getElementById('alertBanner');
const debugBox = document.getElementById('debugBox');
const mFall = document.getElementById('mFall');
const mHit = document.getElementById('mHit');
const mPeople = document.getElementById('mPeople');
const mFps = document.getElementById('mFps');
const btnCam = document.getElementById('btnCam');
const btnControls = document.getElementById('btnControls');
const controlPanel = document.getElementById('controlPanel');
const btnFlip = document.getElementById('btnFlip');
const btnStopAlarm = document.getElementById('btnStopAlarm');
const rngSens = document.getElementById('rngSens');
const rngCool = document.getElementById('rngCool');
const lblSens = document.getElementById('lblSens');
const lblCool = document.getElementById('lblCool');
const chkHit = document.getElementById('chkHit');
const chkDebug = document.getElementById('chkDebug');

const fallDetector = new FallDetector();
const hitDetector = new HitDetector();

let poseLandmarker = null;
let poseModelPromise = null;
let stream = null;
let facingMode = 'environment';
let running = false;
let lastVideoTime = -1;
let fpsFrames = 0;
let fpsLastTime = performance.now();

// Web Audio API siren so it works on mobile without external audio issues
let audioCtx = null;
let alarmTimer = null;

function ensureAudioUnlocked() {
  if (!audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) audioCtx = new AudioCtx();
  }
  if (audioCtx && audioCtx.state === 'suspended') {
    audioCtx.resume();
  }
}

function playBeepOnce() {
  if (!audioCtx) return;
  const now = audioCtx.currentTime;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = 'sawtooth';
  osc.frequency.setValueAtTime(1046.5, now);
  osc.frequency.setValueAtTime(784.0, now + 0.15);
  gain.gain.setValueAtTime(0.35, now);
  gain.gain.exponentialRampToValueAtTime(0.01, now + 0.35);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start(now);
  osc.stop(now + 0.36);
}

function startAlarm() {
  ensureAudioUnlocked();
  if (alarmTimer) return;
  playBeepOnce();
  alarmTimer = setInterval(playBeepOnce, 800);
}

function stopAlarm() {
  if (alarmTimer) {
    clearInterval(alarmTimer);
    alarmTimer = null;
  }
}

async function initModel() {
  statusBadge.textContent = 'LOADING AI MODEL...';
  const { FilesetResolver, PoseLandmarker } = await import(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs'
  );
  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm'
  );
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: './assets/models/pose_landmarker_lite.task',
      delegate: 'GPU',
    },
    runningMode: 'VIDEO',
    numPoses: 4,
    minPoseDetectionConfidence: 0.45,
    minPosePresenceConfidence: 0.45,
    minTrackingConfidence: 0.45,
  });
  statusBadge.textContent = 'READY - TAP START CAMERA';
}

async function startCamera() {
  ensureAudioUnlocked();
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    running = true;
    btnCam.textContent = 'Stop Camera';
    video.style.transform = facingMode === 'user' ? 'scaleX(-1)' : 'none';
  } catch (err) {
    statusBadge.textContent = 'CAMERA ERROR';
    setControlsVisible(true);
    alert('Camera access failed: ' + err.message);
    return;
  }

  try {
    await loadPoseModel();
  } catch (err) {
    showModelLoadError(err);
    return;
  }

  requestAnimationFrame(processFrame);
}

function loadPoseModel() {
  if (!poseModelPromise) {
    poseModelPromise = initModel().catch((err) => {
      poseModelPromise = null;
      throw err;
    });
  }
  return poseModelPromise;
}

function showModelLoadError(err) {
  statusBadge.textContent = 'MODEL LOAD ERROR';
  debugBox.classList.add('active');
  debugBox.textContent = String(err);
  setControlsVisible(true);
}

function setControlsVisible(visible) {
  controlPanel.hidden = !visible;
  btnControls.setAttribute('aria-expanded', String(visible));
  btnControls.textContent = visible ? 'Hide Controls' : 'Show Controls';
}

function stopCamera() {
  running = false;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  btnCam.textContent = 'Start Camera';
  statusBadge.textContent = 'CAMERA STOPPED';
  statusBadge.style.background = '#4b5563';
}

function drawSkeletons(observations, anyAlarm) {
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const mirror = facingMode === 'user';

  observations.forEach((obs, idx) => {
    const color = anyAlarm ? '#ef4444' : idx === 0 ? '#22c55e' : '#f59e0b';
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;

    for (const [aName, bName] of EDGES) {
      const a = obs.landmarks[aName];
      const b = obs.landmarks[bName];
      if (!a || !b || a.visibility < 0.4 || b.visibility < 0.4) continue;
      const ax = (mirror ? 1 - a.x : a.x) * canvas.width;
      const ay = a.y * canvas.height;
      const bx = (mirror ? 1 - b.x : b.x) * canvas.width;
      const by = b.y * canvas.height;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }

    for (const [name, pt] of Object.entries(obs.landmarks)) {
      if (pt.visibility < 0.4) continue;
      const px = (mirror ? 1 - pt.x : pt.x) * canvas.width;
      const py = pt.y * canvas.height;
      ctx.fillStyle = name.includes('wrist') ? '#fb923c' : color;
      ctx.beginPath();
      ctx.arc(px, py, name.includes('wrist') ? 6 : 4, 0, Math.PI * 2);
      ctx.fill();

      const label = LANDMARK_LABELS[name];
      if (!label) continue;

      ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      ctx.textBaseline = 'middle';
      const textWidth = ctx.measureText(label).width;
      const labelWidth = textWidth + 10;
      const labelHeight = 20;
      let labelX = px + 7;
      let labelY = py - 12;

      if (labelX + labelWidth > canvas.width) {
        labelX = px - labelWidth - 7;
      }
      if (labelY - labelHeight / 2 < 0) {
        labelY = py + 14;
      }

      ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
      ctx.fillRect(labelX, labelY - labelHeight / 2, labelWidth, labelHeight);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, labelX + 5, labelY);
    }

    const shoulder = obs.landmarks.left_shoulder?.visibility >= 0.4
      ? obs.landmarks.left_shoulder
      : obs.landmarks.right_shoulder;
    if (shoulder?.visibility >= 0.4) {
      const px = (mirror ? 1 - shoulder.x : shoulder.x) * canvas.width;
      const py = shoulder.y * canvas.height;
      const label = `Person ${idx + 1}`;
      ctx.font = '800 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      const textWidth = ctx.measureText(label).width;
      const labelWidth = textWidth + 14;
      let labelX = px - labelWidth / 2;
      const labelY = Math.max(12, py - 22);
      if (labelX < 0) labelX = 0;
      if (labelX + labelWidth > canvas.width) labelX = canvas.width - labelWidth;

      ctx.fillStyle = color;
      ctx.fillRect(labelX, labelY - 10, labelWidth, 22);
      ctx.fillStyle = '#ffffff';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, labelX + 7, labelY + 1);
    }
  });
}

function processFrame() {
  if (!running) return;
  const nowPerf = performance.now();
  fpsFrames++;
  if (nowPerf - fpsLastTime >= 500) {
    mFps.textContent = ((fpsFrames * 1000) / (nowPerf - fpsLastTime)).toFixed(1);
    fpsFrames = 0;
    fpsLastTime = nowPerf;
  }

  if (video.currentTime !== lastVideoTime && video.readyState >= 2) {
    lastVideoTime = video.currentTime;
    const nowSec = nowPerf / 1000;
    const res = poseLandmarker.detectForVideo(video, nowPerf);

    const observations = (res.landmarks || []).map((lmList, idx) => {
      const landmarks = {};
      for (const [name, lmIdx] of Object.entries(LANDMARK_INDEX_MAP)) {
        const lm = lmList[lmIdx];
        if (lm) {
          landmarks[name] = {
            x: lm.x,
            y: lm.y,
            visibility: lm.visibility ?? 1.0,
          };
        }
      }
      return { timestamp: nowSec, detected: true, personIndex: idx, landmarks };
    });

    const primary = observations[0] || {
      timestamp: nowSec,
      detected: false,
      personIndex: 0,
      landmarks: {},
    };

    const fRes = fallDetector.update(primary);
    const hRes = hitDetector.update(observations, nowSec);

    if (fRes.newlyTriggered || hRes.newlyTriggered) startAlarm();
    if (fRes.autoCleared && !hRes.hitDetected) stopAlarm();

    const anyAlarm = fRes.alarmActive || hRes.hitDetected;
    drawSkeletons(observations, anyAlarm);

    const dispState =
      hRes.hitDetected && !fRes.alarmActive ? 'HIT DETECTED' : fRes.state;
    statusBadge.textContent = dispState;
    statusBadge.style.background = STATE_COLORS[dispState] || '#4b5563';

    mFall.textContent = fRes.fallScore;
    mHit.textContent = hRes.hitScore;
    mPeople.textContent = hRes.peopleCount;

    if (anyAlarm) {
      alertBanner.classList.add('active');
      alertBanner.textContent =
        fRes.alarmActive && hRes.hitDetected
          ? '⚠️ FALL & HIT DETECTED'
          : hRes.hitDetected
            ? '⚠️ POSSIBLE HIT DETECTED'
            : '⚠️ FALL DETECTED';
    } else {
      alertBanner.classList.remove('active');
    }

    if (chkDebug.checked) {
      debugBox.textContent =
        `Angle: ${fRes.torsoAngleDeg} deg | VertV: ${fRes.verticalVelocity}/s | Dwell: ${fRes.groundDwellElapsed}s\n` +
        `WristV: ${hRes.wristVelocity}/s | Reason: ${hRes.hitDetected ? hRes.reason : fRes.reason}`;
    }
  }
  requestAnimationFrame(processFrame);
}

btnCam.addEventListener('click', () => {
  if (running) stopCamera();
  else startCamera();
});

btnControls.addEventListener('click', () => {
  const isExpanded = btnControls.getAttribute('aria-expanded') === 'true';
  setControlsVisible(!isExpanded);
});

btnFlip.addEventListener('click', () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  if (running) startCamera();
});

btnStopAlarm.addEventListener('click', () => {
  const now = performance.now() / 1000;
  stopAlarm();
  fallDetector.dismissAlarm(now);
  hitDetector.dismissAlarm(now);
  alertBanner.classList.remove('active');
});

rngSens.addEventListener('input', () => {
  const v = parseFloat(rngSens.value);
  lblSens.textContent = `${v.toFixed(2)}x`;
  fallDetector.setSensitivity(v);
  hitDetector.setSensitivity(v);
});

rngCool.addEventListener('input', () => {
  const v = parseFloat(rngCool.value);
  lblCool.textContent = `${v}s`;
  fallDetector.setCooldown(v);
  hitDetector.setCooldown(v);
});

chkHit.addEventListener('change', () => {
  hitDetector.setEnabled(chkHit.checked);
});

chkDebug.addEventListener('change', () => {
  debugBox.classList.toggle('active', chkDebug.checked);
});

loadPoseModel().catch(showModelLoadError);
