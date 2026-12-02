const desktopGate = document.getElementById("desktop-gate");
const rotateGate = document.getElementById("rotate-gate");
const fit = document.getElementById("fit");
const screen = document.getElementById("screen");
const camera = document.getElementById("camera");
const mesh = document.getElementById("mesh");
const apeCanvas = document.getElementById("ape");
const grab = document.getElementById("grab");
const flash = document.getElementById("flash");
const shutter = document.getElementById("shutter");
const thumb = document.getElementById("thumb");
const flip = document.getElementById("flip");
const notice = document.getElementById("notice");
const noticeText = document.getElementById("notice-text");
const retry = document.getElementById("retry");
const rec = document.getElementById("rec");
const recTime = document.getElementById("rec-time");
const apeButtons = [...document.querySelectorAll(".ape")];
const modeButtons = [...document.querySelectorAll(".mode")];

const grabCtx = grab.getContext("2d");
const meshCtx = mesh.getContext("2d");

const VISION_URL = "./vendor/mediapipe/tasks-vision.esm.js";
const VISION_WASM = "./vendor/mediapipe/wasm";
const FACE_MODEL = "./vendor/mediapipe/face_landmarker.task";
const APE_MODELS = {
  al: "assets/Ape_2_opt.glb?v=1", // pineapple
  dav: "assets/Ape_glasses_opt.glb?v=1", // original smile morph, lower strength
};
const FACE_HOLD_MS = 280;

// Per-ape mask fit. Glasses export is normalized taller, so shrink to match face.
const APE_FIT = {
  al: { scale: 1.15, push: 0.035, lift: 0 },
  // Eyes mesh sits low on this export; lift pins the lenses onto the user's eyes.
  // Original smile shape is fine — keep influence low so teeth stay under the lip.
  dav: { scale: 1.55, push: 0.02, lift: 0.08, smileMax: 0.28 },
};

// Head follow — locked like a high-end mask, not a bobblehead.
// Cheek yaw used to be applied at full strength on top of the landmark basis,
// then almost unsmoothed (slerp 0.94), so small landmark jitter flung the head.
const CHEEK_YAW_GAIN = 0.88;
const HEAD_PITCH_GAIN = 0.8;
const HEAD_ROLL_GAIN = 0.55;
const YAW_SOFT_LIMIT = 1.1; // ~63°
const PITCH_SOFT_LIMIT = 0.7; // ~40°
const ROLL_SOFT_LIMIT = 0.35; // ~20°

// One Euro: rotation a bit more damped than position; scale most stable.
// Speeds are normalized (position in face-sizes/s, rotation in rad/s).
const POSE_POS_MINCUTOFF = 2.6;
const POSE_POS_BETA = 4.0;
const POSE_ROT_MINCUTOFF = 2.0;
const POSE_ROT_BETA = 4.5;
const POSE_SCALE_MINCUTOFF = 1.4;
const POSE_SCALE_BETA = 1.5;
const POSE_DERIV_CUTOFF = 1.0;

// MediaPipe blendshape names → possible morph target names on each ape GLB.
const MORPH_ALIASES = {
  jawOpen: ["jawOpen"],
  jawForward: ["jawForward"],
  jawLeft: ["jawLeft"],
  jawRight: ["jawRight"],
  mouthSmileLeft: ["mouthSmileLeft", "mouthSmile_L"],
  mouthSmileRight: ["mouthSmileRight", "mouthSmile_R"],
  mouthFrownLeft: ["mouthFrownLeft", "mouthFrown_L"],
  mouthFrownRight: ["mouthFrownRight", "mouthFrown_R"],
  mouthStretchLeft: ["mouthStretchLeft", "mouthStretch_L"],
  mouthStretchRight: ["mouthStretchRight", "mouthStretch_R"],
  mouthPucker: ["mouthPucker"],
  mouthFunnel: ["mouthFunnel"],
  mouthClose: ["mouthClose"],
  mouthRollUpper: ["mouthRollUpper"],
  mouthRollLower: ["mouthRollLower"],
  mouthLeft: ["mouthLeft"],
  mouthRight: ["mouthRight"],
  eyeBlinkLeft: ["eyeBlinkLeft", "eyeBlink_L"],
  eyeBlinkRight: ["eyeBlinkRight", "eyeBlink_R"],
  eyeSquintLeft: ["eyeSquintLeft", "eyeSquint_L"],
  eyeSquintRight: ["eyeSquintRight", "eyeSquint_R"],
  eyeWideLeft: ["eyeWideLeft", "eyeWide_L"],
  eyeWideRight: ["eyeWideRight", "eyeWide_R"],
  browDownLeft: ["browDownLeft"],
  browDownRight: ["browDownRight"],
  browOuterUpLeft: ["browOuterUpLeft"],
  browOuterUpRight: ["browOuterUpRight"],
  browInnerUp: ["browInnerUp"],
  cheekSquintLeft: ["cheekSquintLeft"],
  cheekSquintRight: ["cheekSquintRight"],
};

const MORPH_ALIAS_ENTRIES = Object.entries(MORPH_ALIASES);

let facing = "user";
let mode = "photo";
let stream = null;
let recorder = null;
let audioStream = null;
let chunks = [];
let recording = false;
let drawTimer = 0;
let recStarted = 0;
let recTicker = 0;
let lastBlob = null;
let lastUrl = "";
let lastName = "";
let opening = false;
let shown = "";
let lastFitKey = "";
let faceApi = null;
let drawing = null;
let tracker = null;
let trackerPromise = null;
let tracking = false;
let trackFrame = 0;
let lastVideoTime = -1;
let lastStamp = 0;
let smoothed = null;
let THREE = null;
let gltfLoader = null;
let apeScene = null;
let apeCamera = null;
let apeRenderer = null;
let apeRig = null;
let apeAnchor = null;
let apeReady = false;
let apeHasPose = false;
let apePromise = null;
let apeMorphs = [];
let apeBindings = [];
let apeEyeMeshes = [];
let shapeWeights = {};
let apeChoice = "al";
let apeTicket = 0;
let faceLostAt = 0;
const apeCache = { al: null, dav: null };
const blendScores = {};
const poseFilter = {
  ready: false,
  time: 0,
  position: null,
  quaternion: null,
  scale: 0,
  posSpeed: 0,
  rotSpeed: 0,
  scaleSpeed: 0,
};
let scratch = null;

function viewportBox() {
  const viewport = window.visualViewport;
  if (!viewport) {
    return { width: window.innerWidth, height: window.innerHeight, top: 0, left: 0 };
  }
  return {
    width: viewport.width,
    height: viewport.height,
    top: viewport.offsetTop,
    left: viewport.offsetLeft,
  };
}

function phoneLayout() {
  const box = viewportBox();
  const coarse = window.matchMedia("(pointer: coarse)").matches;
  const shortest = Math.min(box.width, box.height);
  const mobileUa = /iPhone|iPod|Android.+Mobile|Windows Phone/i.test(navigator.userAgent);
  return (coarse || mobileUa) && shortest <= 540;
}

function isLocalHost() {
  const host = location.hostname;
  return host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]";
}

// Audit copy only: the live Dropbox app stays phone-only.
// Localhost (this preview) and ?preview=1 / ?desktop=1 let Arnaud review on a Mac.
function allowDesktopPreview() {
  const query = new URLSearchParams(location.search);
  if (query.has("desktop") || query.has("preview")) return true;
  return isLocalHost();
}

function layoutState() {
  const box = viewportBox();
  if (allowDesktopPreview()) return "app";
  if (!phoneLayout()) return "desktop";
  if (box.width > box.height) return "rotate";
  return "app";
}

function fitScreen() {
  const box = viewportBox();
  const key = `${box.top}|${box.left}|${box.width}|${box.height}`;
  if (key === lastFitKey && fit.style.width) return;
  lastFitKey = key;
  fit.style.top = `${box.top}px`;
  fit.style.left = `${box.left}px`;
  fit.style.right = "auto";
  fit.style.bottom = "auto";
  fit.style.width = `${box.width}px`;
  fit.style.height = `${box.height}px`;
  screen.style.transform = "none";
  fit.style.paddingBottom = "0";
}

function show(state) {
  const changed = state !== shown;
  shown = state;
  desktopGate.hidden = state !== "desktop";
  rotateGate.hidden = state !== "rotate";
  fit.hidden = state !== "app";
  if (state === "app") {
    fitScreen();
    if (changed || !stream) openCamera();
  } else if (changed) {
    stopRecording();
    stopCamera();
  }
}

function showNotice(message) {
  noticeText.textContent = message;
  notice.hidden = false;
}

function hideNotice() {
  notice.hidden = true;
}

function stopCamera() {
  stopTracking();
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  camera.srcObject = null;
  shutter.disabled = true;
}

async function openCamera() {
  if (opening || fit.hidden) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    showNotice("This browser can’t open the camera. Use Safari or Chrome on your phone.");
    return;
  }

  opening = true;
  shutter.disabled = true;
  stopCamera();

  try {
    stream = await requestCamera();
    if (fit.hidden) {
      stopCamera();
      return;
    }
    camera.srcObject = stream;
    camera.classList.toggle("is-mirror", facing === "user");
    mesh.classList.toggle("is-mirror", facing === "user");
    apeCanvas.classList.toggle("is-mirror", facing === "user");
    await camera.play();
    hideNotice();
    shutter.disabled = false;
    startTracking();
  } catch (error) {
    showNotice(cameraFailureMessage(error));
  } finally {
    opening = false;
  }
}

async function requestCamera() {
  const preferred = {
    audio: false,
    video: {
      facingMode: { ideal: facing },
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
  };
  try {
    return await navigator.mediaDevices.getUserMedia(preferred);
  } catch (error) {
    if (error && (error.name === "OverconstrainedError" || error.name === "NotFoundError")) {
      try {
        return await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: { ideal: facing } },
        });
      } catch {
        return navigator.mediaDevices.getUserMedia({ audio: false, video: true });
      }
    }
    throw error;
  }
}

function cameraFailureMessage(error) {
  const name = error && error.name;
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Allow camera access to take a photo or video.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No camera was found. Plug one in, or open the page on an iPhone.";
  }
  return "The camera didn’t open. Check that it isn’t in use, then try again.";
}

function paintFrame() {
  const width = camera.videoWidth;
  const height = camera.videoHeight;
  if (!width || !height) return false;
  if (grab.width !== width || grab.height !== height) {
    grab.width = width;
    grab.height = height;
  }
  grabCtx.save();
  if (facing === "user") {
    grabCtx.translate(width, 0);
    grabCtx.scale(-1, 1);
  }
  grabCtx.drawImage(camera, 0, 0, width, height);
  if (mesh.width > 1 && mesh.height > 1) grabCtx.drawImage(mesh, 0, 0, width, height);
  if (apeReady && apeCanvas.width && apeCanvas.height) {
    grabCtx.drawImage(apeCanvas, 0, 0, width, height);
  }
  grabCtx.restore();
  return true;
}

function ensureTracker() {
  if (!trackerPromise) trackerPromise = loadTracker();
  return trackerPromise;
}

async function loadTracker() {
  try {
    const vision = await import(VISION_URL);
    const fileset = await vision.FilesetResolver.forVisionTasks(VISION_WASM);
    faceApi = vision.FaceLandmarker;
    drawing = new vision.DrawingUtils(meshCtx);
    try {
      tracker = await createTracker(faceApi, fileset, "GPU");
    } catch {
      tracker = await createTracker(faceApi, fileset, "CPU");
    }
    return tracker;
  } catch (error) {
    trackerPromise = null;
    tracker = null;
    throw error;
  }
}

function createTracker(api, fileset, delegate) {
  return api.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath: FACE_MODEL,
      delegate,
    },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: false,
  });
}

function startTracking() {
  tracking = true;
  ensureApe();
  ensureTracker()
    .then(() => {
      if (tracking && !trackFrame) trackFrame = window.requestAnimationFrame(track);
    })
    .catch(() => {
      if (tracking) {
        showNotice("Face tracking didn’t load. Try again.");
      }
    });
}

function stopTracking() {
  tracking = false;
  lastVideoTime = -1;
  smoothed = null;
  apeHasPose = false;
  faceLostAt = 0;
  resetPoseFilter();
  if (apeRig) apeRig.visible = false;
  if (trackFrame) window.cancelAnimationFrame(trackFrame);
  trackFrame = 0;
  clearMesh();
  clearApe();
}

function clearMesh() {
  if (mesh.width && mesh.height) meshCtx.clearRect(0, 0, mesh.width, mesh.height);
}

function clearApe() {
  if (apeRenderer) apeRenderer.clear();
}

function ensureApe() {
  if (!apePromise) apePromise = loadApe();
  return apePromise;
}

function ensureScratch() {
  if (scratch || !THREE) return scratch;
  scratch = {
    left: new THREE.Vector3(),
    right: new THREE.Vector3(),
    crown: new THREE.Vector3(),
    noseBase: new THREE.Vector3(),
    userX: new THREE.Vector3(),
    userY: new THREE.Vector3(),
    userZ: new THREE.Vector3(),
    eyeMid: new THREE.Vector3(),
    nose: new THREE.Vector3(),
    mid: new THREE.Vector3(),
    placed: new THREE.Vector3(),
    position: new THREE.Vector3(),
    side: new THREE.Vector3(),
    yawLeft: new THREE.Vector3(),
    yawRight: new THREE.Vector3(),
    yawAxis: new THREE.Vector3(0, 1, 0),
    eyeMidA: { x: 0, y: 0, z: 0 },
    eyeMidB: { x: 0, y: 0, z: 0 },
    yawMidA: { x: 0, y: 0, z: 0 },
    yawMidB: { x: 0, y: 0, z: 0 },
    samples: { left: null, right: null, crown: null, nose: null },
    target: new THREE.Matrix4(),
    source: new THREE.Matrix4(),
    quaternion: new THREE.Quaternion(),
    yawQuat: new THREE.Quaternion(),
    euler: new THREE.Euler(0, 0, 0, "YXZ"),
  };
  return scratch;
}

async function loadApe() {
  try {
    THREE = await import("three");
    const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
    const { DRACOLoader } = await import("three/addons/loaders/DRACOLoader.js");
    const draco = new DRACOLoader();
    draco.setDecoderPath("./vendor/draco/");
    gltfLoader = new GLTFLoader();
    gltfLoader.setDRACOLoader(draco);
    ensureScratch();
    apeRenderer = new THREE.WebGLRenderer({
      canvas: apeCanvas,
      alpha: true,
      antialias: true,
      premultipliedAlpha: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
      stencil: false,
    });
    apeRenderer.setPixelRatio(1);
    apeRenderer.setClearColor(0x000000, 0);
    apeRenderer.outputColorSpace = THREE.SRGBColorSpace;
    apeRenderer.toneMapping = THREE.NoToneMapping;
    apeScene = new THREE.Scene();
    apeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 5000);
    apeCamera.position.set(0, 0, 1000);
    apeScene.add(new THREE.AmbientLight(0xffffff, 0.72));
    const key = new THREE.DirectionalLight(0xffffff, 1.8);
    key.position.set(80, 180, 1000);
    apeScene.add(key);
    const fill = new THREE.DirectionalLight(0xfff2dc, 0.55);
    fill.position.set(-180, 40, 700);
    apeScene.add(fill);
    await showApe(apeChoice);
  } catch (error) {
    apePromise = null;
    apeReady = false;
    apeMorphs = [];
    apeBindings = [];
    apeEyeMeshes = [];
    console.error(error);
    showNotice("The ape model didn’t load. Try again.");
  }
}

function disposeRig(rig) {
  rig.traverse((child) => {
    if (!child.isMesh) return;
    child.geometry.dispose();
    const materials = Array.isArray(child.material) ? child.material : [child.material];
    materials.forEach((material) => {
      if (!material) return;
      Object.values(material).forEach((value) => {
        if (value && value.isTexture) value.dispose();
      });
      material.dispose();
    });
  });
}

async function loadApeModel(name) {
  if (apeCache[name]) return apeCache[name];
  if (!gltfLoader) throw new Error("GLTF loader not ready");
  const gltf = await gltfLoader.loadAsync(APE_MODELS[name]);
  prepareApeMaterials(gltf.scene);
  const packed = {
    scene: gltf.scene,
    morphs: collectMorphs(gltf.scene),
    eyes: collectEyeMeshes(gltf.scene),
    anchor: apeAnchors(gltf.scene),
  };
  packed.bindings = bindMorphs(packed.morphs);
  apeCache[name] = packed;
  return packed;
}

function prefetchOtherApe(name) {
  const other = name === "al" ? "dav" : "al";
  if (apeCache[other]) return;
  window.setTimeout(() => {
    loadApeModel(other).catch((error) => console.error(error));
  }, 900);
}

async function showApe(name) {
  const ticket = ++apeTicket;
  apeReady = false;
  apeHasPose = false;
  faceLostAt = 0;
  shapeWeights = {};
  resetPoseFilter();
  if (apeRig) apeRig.visible = false;
  try {
    const packed = await loadApeModel(name);
    if (ticket !== apeTicket || !apeScene) return;
    if (apeRig && apeRig !== packed.scene) {
      resetEyeMeshes(apeEyeMeshes);
      apeScene.remove(apeRig);
    }
    apeRig = packed.scene;
    apeRig.visible = false;
    apeScene.add(apeRig);
    apeMorphs = packed.morphs;
    apeBindings = packed.bindings;
    apeEyeMeshes = packed.eyes || [];
    resetEyeMeshes(apeEyeMeshes);
    apeAnchor = packed.anchor;
    apeReady = true;
    clearApe();
    prefetchOtherApe(name);
  } catch (error) {
    if (ticket === apeTicket) {
      apeReady = false;
      apeMorphs = [];
      apeBindings = [];
      apeEyeMeshes = [];
      showNotice("The ape model didn’t load. Try again.");
    }
    console.error(error);
  }
}

function isSunglassesMesh(obj) {
  const name = obj.name || "";
  const matNames = (Array.isArray(obj.material) ? obj.material : [obj.material])
    .map((m) => (m && m.name) || "")
    .join(" ");
  return /(?:^|_)glass(?:_|$)/i.test(name) || /(?:^|_)glass(?:_|$|\s)/i.test(matNames);
}

function prepareApeMaterials(root) {
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.frustumCulled = false;
    const hasMorphs = obj.morphTargetInfluences && obj.morphTargetDictionary;
    if (hasMorphs) {
      const targetNames =
        (obj.geometry && obj.geometry.userData && obj.geometry.userData.targetNames) ||
        (obj.userData && obj.userData.targetNames) ||
        null;
      if (targetNames && targetNames.length) {
        const named = {};
        targetNames.forEach((name, i) => {
          named[name] = i;
        });
        obj.morphTargetDictionary = named;
      }
      const src = Array.isArray(obj.material) ? obj.material : [obj.material];
      const cloned = src.map((mat) => {
        if (!mat) return mat;
        const next = mat.clone();
        next.morphTargets = true;
        next.morphNormals = Boolean(obj.geometry?.morphAttributes?.normal);
        next.transparent = false;
        next.opacity = 1;
        next.depthWrite = true;
        next.needsUpdate = true;
        return next;
      });
      obj.material = cloned.length === 1 ? cloned[0] : cloned;
    }
    if (isSunglassesMesh(obj)) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (!mat) continue;
        mat.transparent = true;
        mat.opacity = Math.min(mat.opacity ?? 1, 0.75);
        mat.depthWrite = false;
        mat.side = THREE.DoubleSide;
        mat.needsUpdate = true;
      }
    }
  });
}

function collectMorphs(root) {
  const meshes = [];
  root.traverse((child) => {
    if (child.isMesh && child.morphTargetDictionary && child.morphTargetInfluences) {
      meshes.push(child);
    }
  });
  return meshes;
}

function isEyeMesh(obj) {
  const name = obj.name || "";
  return /^eyes?/i.test(name) || /eyes?_exp/i.test(name);
}

function collectEyeMeshes(root) {
  const eyes = [];
  root.traverse((obj) => {
    if (!obj.isMesh || !isEyeMesh(obj)) return;
    if (!obj.userData.restScale) obj.userData.restScale = obj.scale.clone();
    eyes.push(obj);
  });
  return eyes;
}

function resetEyeMeshes(meshes) {
  const list = meshes || apeEyeMeshes;
  for (const eye of list) {
    const rest = eye.userData.restScale;
    if (rest) eye.scale.copy(rest);
    eye.visible = true;
  }
}

// Dav's eyelid morphs only travel ~0.009 on a height-2 head, so the separate
// Eyes_exp pupils stay visible unless they are squashed — same as the workbench.
function applyEyeBlink(amount) {
  const closed = Math.min(1, Math.max(0, amount || 0));
  if (apeChoice !== "dav") {
    resetEyeMeshes();
    return;
  }
  for (const eye of apeEyeMeshes) {
    const rest = eye.userData.restScale || eye.scale;
    eye.scale.set(rest.x, rest.y * (1 - 0.92 * closed), rest.z);
    eye.visible = closed < 0.97;
  }
}

function resolveMorphIndex(dictionary, names) {
  for (const name of names) {
    if (dictionary[name] !== undefined) return dictionary[name];
  }
  return undefined;
}

function bindMorphs(meshes) {
  return meshes.map((meshItem) => {
    const dictionary = meshItem.morphTargetDictionary;
    const bindings = [];
    for (const [scoreName, aliases] of MORPH_ALIAS_ENTRIES) {
      const index = resolveMorphIndex(dictionary, aliases);
      if (index === undefined) continue;
      const morphName = aliases.find((name) => dictionary[name] !== undefined);
      bindings.push({
        scoreName,
        morphName,
        index,
        isSmile: /mouthSmile/i.test(scoreName) || /mouthSmile/i.test(morphName),
        gain: speechGain[scoreName] || speechGain[morphName] || 1,
      });
    }
    return { mesh: meshItem, bindings };
  });
}

const speechGain = {
  jawOpen: 3.4,
  jawForward: 2.1,
  jawLeft: 1.9,
  jawRight: 1.9,
  mouthFunnel: 3,
  mouthPucker: 3,
  mouthClose: 2.6,
  mouthRollUpper: 2.4,
  mouthRollLower: 2.4,
  mouthLeft: 2.2,
  mouthRight: 2.2,
  mouthStretchLeft: 2.1,
  mouthStretchRight: 2.1,
};

function applyFaceShapes(categories) {
  if (!apeBindings.length) return;
  for (const key in blendScores) blendScores[key] = 0;
  if (categories) {
    for (const category of categories) blendScores[category.categoryName] = category.score;
  }
  const fit = APE_FIT[apeChoice] || APE_FIT.al;
  const smileMax = fit.smileMax === undefined ? 0.62 : fit.smileMax;
  let blink = 0;
  for (const { mesh: morphMesh, bindings } of apeBindings) {
    const influences = morphMesh.morphTargetInfluences;
    for (const binding of bindings) {
      const { morphName, index, isSmile, scoreName } = binding;
      const isBlink = /eyeBlink/i.test(scoreName) || /eyeBlink/i.test(morphName);
      // Workbench uses 1.4× on Dav blinks; leave Al at its existing gain / follow.
      const gain = isBlink && apeChoice === "dav" ? 1.4 : binding.gain;
      if (isSmile && smileMax <= 0) {
        shapeWeights[morphName] = 0;
        influences[index] = 0;
        continue;
      }
      const limit = isSmile ? smileMax : 1;
      const target = Math.min((blendScores[scoreName] || 0) * gain, limit);
      const prev = shapeWeights[morphName] ?? target;
      const follow = gain > 1 ? 0.78 : 0.5;
      const next = prev + (target - prev) * follow;
      shapeWeights[morphName] = next;
      influences[index] = next;
      if (isBlink && next > blink) blink = next;
    }
  }
  applyEyeBlink(blink);
}

function centroidOf(points) {
  const center = new THREE.Vector3();
  points.forEach((point) => center.add(point));
  return center.multiplyScalar(1 / points.length);
}

function worldPoints(meshItem) {
  const position = meshItem.geometry.attributes.position;
  const point = new THREE.Vector3();
  const points = [];
  for (let i = 0; i < position.count; i += 1) {
    point.fromBufferAttribute(position, i);
    meshItem.localToWorld(point);
    points.push(point.clone());
  }
  return points;
}

function apeAnchors(root) {
  let eyes = null;
  let body = null;
  root.updateWorldMatrix(true, true);
  root.traverse((child) => {
    if (!child.isMesh) return;
    const name = child.name || "";
    if (/^eyes?/i.test(name) || /eyes?_exp/i.test(name)) eyes = child;
    const count = child.geometry?.attributes?.position?.count || 0;
    if (/^body$/i.test(name) || /base/i.test(name) || /model/i.test(name)) {
      if (!body || count > (body.geometry?.attributes?.position?.count || 0)) body = child;
    } else if (!body || count > (body.geometry?.attributes?.position?.count || 0)) {
      if (!/(?:^|_)glass(?:_|$)|hat|holder/i.test(name)) body = child;
    }
  });
  if (!body) throw new Error("Ape body mesh missing");
  const eyePoints = eyes ? worldPoints(eyes) : worldPoints(body).filter((p) => p.z > 0 && p.y > 0);
  const left = eyePoints.filter((point) => point.x >= 0);
  const right = eyePoints.filter((point) => point.x < 0);
  const leftEye = centroidOf(left.length ? left : eyePoints);
  const rightEye = centroidOf(right.length ? right : eyePoints);
  let crown = null;
  let chin = null;
  const point = new THREE.Vector3();
  const position = body.geometry.attributes.position;
  const xPad = Math.max(0.12, (leftEye.distanceTo(rightEye) || 1) * 0.35);
  for (let i = 0; i < position.count; i += 1) {
    point.fromBufferAttribute(position, i);
    body.localToWorld(point);
    if (Math.abs(point.x) > xPad) continue;
    if (!crown || point.y > crown.y) crown = point.clone();
    if (point.z > 0.02 && (!chin || point.y < chin.y)) chin = point.clone();
  }
  if (!crown || !chin) {
    // Fallback from full body bounds when the glasses export is oddly oriented.
    const box = new THREE.Box3().setFromObject(body);
    crown = new THREE.Vector3((box.min.x + box.max.x) * 0.5, box.max.y, box.max.z);
    chin = new THREE.Vector3((box.min.x + box.max.x) * 0.5, box.min.y, box.max.z);
  }
  const modelX = leftEye.clone().sub(rightEye).normalize();
  const modelY = crown.clone().sub(chin);
  modelY.addScaledVector(modelX, -modelY.dot(modelX)).normalize();
  const modelZ = new THREE.Vector3().crossVectors(modelX, modelY).normalize();
  if (modelZ.z < 0) modelZ.negate();
  modelY.crossVectors(modelZ, modelX).normalize();
  return {
    mid: leftEye.clone().add(rightEye).multiplyScalar(0.5),
    span: Math.max(1e-4, leftEye.distanceTo(rightEye)),
    x: modelX,
    y: modelY,
    z: modelZ,
  };
}

function midpoint(a, b, out) {
  if (!a || !b) return a || b;
  const target = out || { x: 0, y: 0, z: 0 };
  target.x = (a.x + b.x) / 2;
  target.y = (a.y + b.y) / 2;
  target.z = (a.z + b.z) / 2;
  return target;
}

function faceSamples(landmarks) {
  const s = scratch ? scratch.samples : { left: null, right: null, crown: null, nose: null };
  const refined = landmarks.length > 473;
  const midA = scratch ? scratch.eyeMidA : null;
  const midB = scratch ? scratch.eyeMidB : null;
  s.left = refined ? midpoint(landmarks[33], landmarks[133], midA) : landmarks[33];
  s.right = refined ? midpoint(landmarks[263], landmarks[362], midB) : landmarks[263];
  s.crown = landmarks[10];
  s.nose = landmarks[2] || landmarks[168];
  return s;
}

function faceYaw(landmarks, width, height) {
  const leftTmp = scratch ? scratch.yawMidA : { x: 0, y: 0, z: 0 };
  const rightTmp = scratch ? scratch.yawMidB : { x: 0, y: 0, z: 0 };
  const leftSide = midpoint(landmarks[234], landmarks[127], leftTmp);
  const rightSide = midpoint(landmarks[454], landmarks[356], rightTmp);
  if (!leftSide || !rightSide) return 0;
  const left = viewPoint(leftSide, width, height, scratch ? scratch.yawLeft : null);
  const right = viewPoint(rightSide, width, height, scratch ? scratch.yawRight : null);
  const side = scratch ? scratch.side.copy(left).sub(right) : left.clone().sub(right);
  const flat = Math.hypot(side.x, side.y);
  if (flat < 1e-4) return 0;
  const yaw = Math.atan2(side.z, flat);
  return Math.max(-1.15, Math.min(1.15, yaw));
}

function resetPoseFilter() {
  poseFilter.ready = false;
  poseFilter.time = 0;
  poseFilter.posSpeed = 0;
  poseFilter.rotSpeed = 0;
  poseFilter.scaleSpeed = 0;
}

function softLimit(value, limit) {
  return limit * Math.tanh(value / limit);
}

function attenuateHeadRotation(quaternion) {
  const euler = scratch.euler.setFromQuaternion(quaternion, "YXZ");
  // Yaw is already gained and soft-limited when cheek yaw is applied.
  euler.x = softLimit(euler.x * HEAD_PITCH_GAIN, PITCH_SOFT_LIMIT);
  euler.z = softLimit(euler.z * HEAD_ROLL_GAIN, ROLL_SOFT_LIMIT);
  quaternion.setFromEuler(euler);
}

function poseAlpha(minCutoff, beta, speed, dt) {
  const cutoff = minCutoff + beta * speed;
  const tau = 1 / (2 * Math.PI * Math.max(0.001, cutoff));
  return 1 / (1 + tau / dt);
}

function derivAlpha(dt) {
  const tau = 1 / (2 * Math.PI * Math.max(0.001, POSE_DERIV_CUTOFF));
  return 1 / (1 + tau / dt);
}

function shortestQuatDot(a, b) {
  let dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  if (dot < 0) {
    b.x = -b.x;
    b.y = -b.y;
    b.z = -b.z;
    b.w = -b.w;
    dot = -dot;
  }
  return Math.min(1, dot);
}

function smoothPose(position, quaternion, scale) {
  const now = performance.now();
  if (!poseFilter.position) {
    poseFilter.position = position.clone();
    poseFilter.quaternion = quaternion.clone();
  }
  if (!poseFilter.ready) {
    poseFilter.time = now;
    poseFilter.position.copy(position);
    poseFilter.quaternion.copy(quaternion);
    poseFilter.scale = scale;
    poseFilter.posSpeed = 0;
    poseFilter.rotSpeed = 0;
    poseFilter.scaleSpeed = 0;
    poseFilter.ready = true;
    return { position: poseFilter.position, quaternion: poseFilter.quaternion, scale };
  }
  const rawDt = (now - poseFilter.time) / 1000;
  poseFilter.time = now;
  // Long gap (tab switch, or face returning after the hold): reseed, don't ease from stale pose.
  if (rawDt > 0.25) {
    poseFilter.position.copy(position);
    poseFilter.quaternion.copy(quaternion);
    poseFilter.scale = scale;
    poseFilter.posSpeed = 0;
    poseFilter.rotSpeed = 0;
    poseFilter.scaleSpeed = 0;
    return { position: poseFilter.position, quaternion: poseFilter.quaternion, scale: poseFilter.scale };
  }
  const dt = Math.min(0.08, Math.max(1 / 90, rawDt || 1 / 30));
  const da = derivAlpha(dt);
  const faceSize = Math.max(1, poseFilter.scale);

  const instPos = poseFilter.position.distanceTo(position) / dt / faceSize;
  poseFilter.posSpeed += (instPos - poseFilter.posSpeed) * da;
  poseFilter.position.lerp(
    position,
    poseAlpha(POSE_POS_MINCUTOFF, POSE_POS_BETA, poseFilter.posSpeed, dt)
  );

  const rotDot = shortestQuatDot(poseFilter.quaternion, quaternion);
  const instRot = (2 * Math.acos(rotDot)) / dt;
  poseFilter.rotSpeed += (instRot - poseFilter.rotSpeed) * da;
  poseFilter.quaternion.slerp(
    quaternion,
    poseAlpha(POSE_ROT_MINCUTOFF, POSE_ROT_BETA, poseFilter.rotSpeed, dt)
  );

  const instScale = Math.abs(scale - poseFilter.scale) / dt / faceSize;
  poseFilter.scaleSpeed += (instScale - poseFilter.scaleSpeed) * da;
  poseFilter.scale +=
    (scale - poseFilter.scale) * poseAlpha(POSE_SCALE_MINCUTOFF, POSE_SCALE_BETA, poseFilter.scaleSpeed, dt);

  return { position: poseFilter.position, quaternion: poseFilter.quaternion, scale: poseFilter.scale };
}

function viewPoint(landmark, width, height, out) {
  const target = out || new THREE.Vector3();
  target.set((landmark.x - 0.5) * width, (0.5 - landmark.y) * height, -landmark.z * width);
  return target;
}

function resizeApeView(width, height) {
  if (apeCanvas.width === width && apeCanvas.height === height) return;
  apeRenderer.setPixelRatio(1);
  apeRenderer.setSize(width, height, false);
  apeCamera.left = -width / 2;
  apeCamera.right = width / 2;
  apeCamera.top = height / 2;
  apeCamera.bottom = -height / 2;
  apeCamera.updateProjectionMatrix();
}

function placeApe(landmarks, width, height) {
  const samples = faceSamples(landmarks);
  if (!samples.left || !samples.right || !samples.crown || !samples.nose) return;
  resizeApeView(width, height);
  const s = ensureScratch();
  const left = viewPoint(samples.left, width, height, s.left);
  const right = viewPoint(samples.right, width, height, s.right);
  const crown = viewPoint(samples.crown, width, height, s.crown);
  const noseBase = viewPoint(samples.nose, width, height, s.noseBase);
  const userX = s.userX.copy(left).sub(right);
  userX.z = 0;
  const eyeSpan = Math.hypot(samples.left.x - samples.right.x, samples.left.y - samples.right.y);
  if (userX.lengthSq() < 1e-4 || eyeSpan < 0.02) return;
  userX.normalize();
  const userY = s.userY.copy(crown).sub(noseBase);
  userY.addScaledVector(userX, -userY.dot(userX));
  if (userY.lengthSq() < 1e-4) return;
  userY.normalize();
  const userZ = s.userZ.crossVectors(userX, userY).normalize();
  userY.crossVectors(userZ, userX).normalize();
  const eyeMid = s.eyeMid.copy(left).add(right).multiplyScalar(0.5);
  const nose = viewPoint(landmarks[1], width, height, s.nose).sub(eyeMid);
  if (userZ.dot(nose) < 0) {
    userX.negate();
    userZ.negate();
  }

  const target = s.target.makeBasis(userX, userY, userZ);
  const source = s.source.makeBasis(apeAnchor.x, apeAnchor.y, apeAnchor.z);
  source.invert();
  target.multiply(source);
  const quaternion = s.quaternion.setFromRotationMatrix(target);
  const yaw = softLimit(faceYaw(landmarks, width, height) * CHEEK_YAW_GAIN, YAW_SOFT_LIMIT);
  quaternion.multiply(s.yawQuat.setFromAxisAngle(s.yawAxis, yaw));
  attenuateHeadRotation(quaternion);
  const turn = Math.max(0.4, Math.abs(Math.cos(s.euler.y)));
  const fit = APE_FIT[apeChoice] || APE_FIT.al;
  const scale = ((eyeSpan * width) / apeAnchor.span / turn) * fit.scale;
  const mid = s.mid.copy(left).add(right).multiplyScalar(0.5);
  const placed = s.placed.copy(apeAnchor.mid).multiplyScalar(scale).applyQuaternion(quaternion);
  const position = s.position.copy(mid).sub(placed);
  position.addScaledVector(userZ, scale * fit.push);
  if (fit.lift) position.addScaledVector(userY, scale * fit.lift);

  const pose = smoothPose(position, quaternion, scale);
  apeRig.visible = true;
  apeRig.position.copy(pose.position);
  apeRig.quaternion.copy(pose.quaternion);
  apeRig.scale.setScalar(pose.scale);
  apeHasPose = true;
  apeRenderer.render(apeScene, apeCamera);
}

function nextStamp() {
  const now = Math.round(performance.now());
  lastStamp = now <= lastStamp ? lastStamp + 1 : now;
  return lastStamp;
}

function smoothFace(next) {
  if (!smoothed || smoothed.length !== next.length) {
    smoothed = next.map((point) => ({ x: point.x, y: point.y, z: point.z }));
    return smoothed;
  }
  const follow = 0.96;
  const keep = 1 - follow;
  for (let i = 0; i < next.length; i += 1) {
    const point = smoothed[i];
    point.x = point.x * keep + next[i].x * follow;
    point.y = point.y * keep + next[i].y * follow;
    point.z = point.z * keep + next[i].z * follow;
  }
  return smoothed;
}

function drawFaceMap(landmarks) {
  const unit = mesh.width / 390;
  const meshLine = Math.max(1, unit * 0.7);
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_TESSELATION, {
    color: "rgba(19, 66, 61, 0.4)",
    lineWidth: meshLine * 2,
  });
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_TESSELATION, {
    color: "rgba(168, 210, 114, 0.92)",
    lineWidth: meshLine,
  });
  const feature = { color: "#fdb415", lineWidth: Math.max(1.5, unit * 1.7) };
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_FACE_OVAL, feature);
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_RIGHT_EYE, feature);
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_LEFT_EYE, feature);
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_RIGHT_EYEBROW, feature);
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_LEFT_EYEBROW, feature);
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_LIPS, {
    color: "#f16a6c",
    lineWidth: feature.lineWidth,
  });
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_RIGHT_IRIS, feature);
  drawing.drawConnectors(landmarks, faceApi.FACE_LANDMARKS_LEFT_IRIS, feature);
}

function track() {
  trackFrame = 0;
  if (!tracking) return;
  paintMesh();
  if (tracking) trackFrame = window.requestAnimationFrame(track);
}

function releaseMeshBuffer() {
  if (mesh.width > 1 || mesh.height > 1) {
    meshCtx.clearRect(0, 0, mesh.width, mesh.height);
    mesh.width = 1;
    mesh.height = 1;
  }
}

function holdLastFace() {
  if (apeReady && apeHasPose && apeRig) {
    apeRig.visible = true;
    apeRenderer.render(apeScene, apeCamera);
    return true;
  }
  return false;
}

function loseFace() {
  smoothed = null;
  shapeWeights = {};
  applyFaceShapes(null);
  apeHasPose = false;
  resetPoseFilter();
  if (apeRig) apeRig.visible = false;
  clearApe();
}

function paintMesh() {
  const width = camera.videoWidth;
  const height = camera.videoHeight;
  if (!width || !height || !tracker || !drawing || camera.readyState < 2) return;

  if (!apeReady) {
    const resized = mesh.width !== width || mesh.height !== height;
    if (resized) {
      mesh.width = width;
      mesh.height = height;
    }
  } else {
    releaseMeshBuffer();
  }

  if (camera.currentTime === lastVideoTime) return;
  lastVideoTime = camera.currentTime;

  let result;
  try {
    result = tracker.detectForVideo(camera, nextStamp());
  } catch {
    return;
  }

  if (!apeReady && mesh.width && mesh.height) meshCtx.clearRect(0, 0, width, height);
  const face = result.faceLandmarks && result.faceLandmarks[0];
  if (!face) {
    if (!faceLostAt) faceLostAt = performance.now();
    if (performance.now() - faceLostAt < FACE_HOLD_MS && holdLastFace()) return;
    loseFace();
    return;
  }
  faceLostAt = 0;
  const points = smoothFace(face);
  const blend = result.faceBlendshapes && result.faceBlendshapes[0];
  applyFaceShapes(blend && blend.categories);
  if (apeReady) placeApe(points, width, height);
  else drawFaceMap(points);
}

function rememberCapture(blob, name) {
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  lastBlob = blob;
  lastName = name;
  lastUrl = URL.createObjectURL(blob);
  thumb.replaceChildren();
  const img = new Image();
  img.src = lastUrl;
  img.alt = "";
  thumb.append(img);
  thumb.disabled = false;
  thumb.setAttribute("aria-label", name.endsWith(".jpg") ? "Save photo" : "Save video");
}

function stamp() {
  const now = new Date();
  const pad = (value) => String(value).padStart(2, "0");
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
}

function takePhoto() {
  if (!paintFrame()) return;
  flash.classList.remove("is-on");
  void flash.offsetWidth;
  flash.classList.add("is-on");
  grab.toBlob(
    (blob) => {
      if (blob) rememberCapture(blob, `drunkape-${stamp()}.jpg`);
    },
    "image/jpeg",
    0.92
  );
}

function pickMime() {
  const types = ["video/mp4", "video/webm;codecs=vp8,opus", "video/webm"];
  return types.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function formatTime(ms) {
  const total = Math.floor(ms / 1000);
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

async function startRecording() {
  if (!stream || typeof MediaRecorder === "undefined") {
    showNotice("This browser can’t record video.");
    return;
  }
  if (!paintFrame()) return;

  const mimeType = pickMime();
  const canvasStream = grab.captureStream(30);
  const tracks = [...canvasStream.getVideoTracks()];
  try {
    audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    tracks.push(...audioStream.getAudioTracks());
  } catch {
    audioStream = null;
  }

  chunks = [];
  const active = new MediaRecorder(new MediaStream(tracks), mimeType ? { mimeType } : undefined);
  recorder = active;
  active.ondataavailable = (event) => {
    if (event.data.size) chunks.push(event.data);
  };
  active.onstop = () => {
    const type = active.mimeType || mimeType || "video/webm";
    const ext = type.includes("mp4") ? "mp4" : "webm";
    const videoBlob = new Blob(chunks, { type });
    chunks = [];
    paintFrame();
    grab.toBlob(
      (still) => {
        if (lastUrl) URL.revokeObjectURL(lastUrl);
        lastBlob = videoBlob;
        lastName = `drunkape-${stamp()}.${ext}`;
        lastUrl = still ? URL.createObjectURL(still) : "";
        thumb.replaceChildren();
        if (lastUrl) {
          const img = new Image();
          img.src = lastUrl;
          img.alt = "";
          thumb.append(img);
        }
        thumb.disabled = false;
        thumb.setAttribute("aria-label", "Save video");
      },
      "image/jpeg",
      0.92
    );
  };

  recording = true;
  screen.classList.add("is-recording");
  shutter.setAttribute("aria-label", "Stop recording");
  rec.hidden = false;
  recStarted = performance.now();
  recTime.textContent = "0:00";
  recTicker = window.setInterval(() => {
    recTime.textContent = formatTime(performance.now() - recStarted);
  }, 250);

  const draw = () => {
    if (!recording) return;
    paintFrame();
    drawTimer = window.requestAnimationFrame(draw);
  };
  draw();
  recorder.start();
}

function stopRecording() {
  if (!recording && !recorder) return;
  const active = recorder;
  recording = false;
  recorder = null;
  screen.classList.remove("is-recording");
  shutter.setAttribute("aria-label", mode === "photo" ? "Take photo" : "Start recording");
  rec.hidden = true;
  window.clearInterval(recTicker);
  if (drawTimer) window.cancelAnimationFrame(drawTimer);
  paintFrame();
  if (active && active.state !== "inactive") active.stop();
  if (audioStream) {
    audioStream.getTracks().forEach((track) => track.stop());
    audioStream = null;
  }
}

async function onShutter() {
  if (shutter.disabled) return;
  if (mode === "photo") {
    takePhoto();
    return;
  }
  if (recording) stopRecording();
  else await startRecording();
}

async function saveLast() {
  if (!lastBlob) return;
  const file = new File([lastBlob], lastName, { type: lastBlob.type });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: "Drunk Ape" });
      return;
    } catch (error) {
      if (error && error.name === "AbortError") return;
    }
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(lastBlob);
  link.download = lastName;
  link.click();
  URL.revokeObjectURL(link.href);
}

function setMode(next) {
  if (next === mode) return;
  if (recording) stopRecording();
  mode = next;
  modeButtons.forEach((button) => {
    const on = button.dataset.mode === mode;
    button.classList.toggle("is-on", on);
    button.setAttribute("aria-pressed", String(on));
  });
  shutter.setAttribute("aria-label", mode === "photo" ? "Take photo" : "Start recording");
}

function setApe(name) {
  apeButtons.forEach((button) => {
    const on = button.dataset.ape === name;
    button.classList.toggle("is-on", on);
    button.setAttribute("aria-pressed", String(on));
  });
  if (name === apeChoice) return;
  apeChoice = name;
  if (apeScene) showApe(name);
}

function retryStart() {
  hideNotice();
  if (!apePromise) ensureApe();
  openCamera();
}

function teardown() {
  stopRecording();
  stopCamera();
  try {
    if (tracker && typeof tracker.close === "function") tracker.close();
  } catch {
    /* already released */
  }
  tracker = null;
  trackerPromise = null;
}

shutter.addEventListener("click", onShutter);
flip.addEventListener("click", async () => {
  if (recording) stopRecording();
  facing = facing === "user" ? "environment" : "user";
  await openCamera();
});
thumb.addEventListener("click", saveLast);
retry.addEventListener("click", retryStart);
modeButtons.forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});
apeButtons.forEach((button) => {
  button.addEventListener("click", () => setApe(button.dataset.ape));
});

window.addEventListener("resize", () => {
  show(layoutState());
});
if (window.visualViewport) {
  window.visualViewport.addEventListener("resize", () => show(layoutState()));
  window.visualViewport.addEventListener("scroll", () => {
    if (layoutState() === "app") fitScreen();
  });
}
window.addEventListener("orientationchange", () => {
  show(layoutState());
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopRecording();
    stopCamera();
  } else if (layoutState() === "app") {
    openCamera();
  }
});
window.addEventListener("pagehide", teardown);

show(layoutState());
