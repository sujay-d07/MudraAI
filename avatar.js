// 3D signing avatar: a Three.js mannequin whose joints are driven by MediaPipe Pose + Hand landmarks.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const HAND_CONN = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const ARM_CONN = [[11,12],[11,13],[13,15],[12,14],[14,16]];

export function createAvatar(container) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf3efe7);
  const camera = new THREE.PerspectiveCamera(35, 4 / 3, 0.1, 100);
  camera.position.set(0, -0.1, 8.5);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  container.appendChild(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, -0.3, 0);
  controls.enablePan = false;
  controls.minDistance = 4; controls.maxDistance = 12;

  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a7f70, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(2, 4, 5);
  scene.add(sun);

  const skin = new THREE.MeshStandardMaterial({ color: 0xd9a47a, roughness: 0.6 });
  const shirt = new THREE.MeshStandardMaterial({ color: 0xc2410c, roughness: 0.7 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2a211c, roughness: 0.5 });

  // A bone is a unit cylinder stretched between two points each frame.
  const boneGeo = new THREE.CylinderGeometry(1, 1, 1, 12);
  const jointGeo = new THREE.SphereGeometry(1, 16, 12);
  const UP = new THREE.Vector3(0, 1, 0);
  function makeBone(r, mat) { const m = new THREE.Mesh(boneGeo, mat); m.userData.r = r; scene.add(m); return m; }
  function makeJoint(r, mat) { const m = new THREE.Mesh(jointGeo, mat); m.scale.setScalar(r); scene.add(m); return m; }
  function placeBone(m, a, b) {
    const dir = new THREE.Vector3().subVectors(b, a);
    const len = dir.length();
    m.visible = len > 1e-4;
    if (!m.visible) return;
    m.position.copy(a).addScaledVector(dir, 0.5);
    m.quaternion.setFromUnitVectors(UP, dir.normalize());
    m.scale.set(m.userData.r, len, m.userData.r);
  }

  // Body
  const head = makeJoint(0.42, skin);
  const eyes = [makeJoint(0.05, dark), makeJoint(0.05, dark)];
  const neck = makeBone(0.12, skin);
  // Tapered torso (wider at the shoulders); unit height so scale.y = shoulder-to-hip length.
  const torso = new THREE.Mesh(new THREE.CylinderGeometry(1, 0.78, 1, 24), shirt);
  scene.add(torso);
  const shoulderCap = makeBone(1, shirt);
  const arms = ARM_CONN.map(() => makeBone(0.13, shirt));
  const armJoints = [11, 12, 13, 14].map(() => makeJoint(0.15, shirt));
  // Hands: 2 × (21 joints + 21 bones)
  const hands = [0, 1].map(() => ({
    joints: Array.from({ length: 21 }, (_, i) => makeJoint(i === 0 ? 0.07 : 0.045, skin)),
    bones: HAND_CONN.map(() => makeBone(0.035, skin)),
  }));

  // Current smoothed 3D targets
  const P = {}; // pose index -> Vector3
  const H = [null, null]; // hand -> Vector3[21]
  let aspect = 16 / 9;
  const toV = (p, zScale = 1.2) => new THREE.Vector3((p.x - 0.5) * 3.2 * aspect, (0.5 - p.y) * 3.2, -p.z * zScale);
  const lerpInto = (store, key, v, k = 0.55) => { if (!store[key]) store[key] = v.clone(); else store[key].lerp(v, k); return store[key]; };

  // Default rest pose so the avatar never renders empty.
  const REST = { 0: [0.5, 0.25, 0], 11: [0.62, 0.48, 0], 12: [0.38, 0.48, 0], 13: [0.66, 0.72, 0], 14: [0.34, 0.72, 0], 15: [0.64, 0.95, 0], 16: [0.36, 0.95, 0], 23: [0.58, 1.05, 0], 24: [0.42, 1.05, 0] };
  Object.entries(REST).forEach(([k, [x, y, z]]) => (P[k] = toV({ x, y, z })));

  function layout() {
    const mid = new THREE.Vector3().addVectors(P[11], P[12]).multiplyScalar(0.5);
    const hipMid = new THREE.Vector3().addVectors(P[23], P[24]).multiplyScalar(0.5);
    const shoulderW = P[11].distanceTo(P[12]);
    // Head sits above the shoulders, nudged toward the nose for turns.
    const headPos = new THREE.Vector3(P[0].x, Math.max(P[0].y, mid.y + shoulderW * 0.55), P[0].z);
    head.position.copy(headPos);
    head.scale.setScalar(shoulderW * 0.42);
    const eyeOff = shoulderW * 0.13;
    eyes[0].position.set(headPos.x - eyeOff, headPos.y + shoulderW * 0.05, headPos.z + shoulderW * 0.38);
    eyes[1].position.set(headPos.x + eyeOff, headPos.y + shoulderW * 0.05, headPos.z + shoulderW * 0.38);
    placeBone(neck, mid, headPos);
    // Torso from just below the shoulder line down to the hips
    const top = mid.clone().lerp(hipMid, 0.04);
    torso.position.copy(top).lerp(hipMid, 0.5);
    torso.scale.set(shoulderW * 0.46, Math.max(top.distanceTo(hipMid), 0.2), shoulderW * 0.2);
    torso.quaternion.setFromUnitVectors(UP, new THREE.Vector3().subVectors(top, hipMid).normalize());
    shoulderCap.userData.r = shoulderW * 0.12;
    placeBone(shoulderCap, P[11], P[12]);
    ARM_CONN.forEach(([a, b], i) => placeBone(arms[i], P[a], P[b]));
    [11, 12, 13, 14].forEach((k, i) => armJoints[i].position.copy(P[k]));
    hands.forEach((h, hi) => {
      const pts = H[hi];
      const show = !!pts;
      h.joints.forEach((j, i) => { j.visible = show; if (show) j.position.copy(pts[i]); });
      h.bones.forEach((b, i) => { b.visible = show; if (show) placeBone(b, pts[HAND_CONN[i][0]], pts[HAND_CONN[i][1]]); });
    });
  }

  // Feed landmarks (normalized image coords). Hands are attached to the matching pose wrist.
  function update(poseLm, handLms, frameAspect) {
    if (frameAspect) aspect = frameAspect;
    if (poseLm) {
      for (const k of [0, 11, 12, 13, 14, 15, 16, 23, 24]) {
        const p = poseLm[k];
        if (!p) continue;
        // Hips are usually out of frame in signing clips; keep them under the shoulders.
        if ((k === 23 || k === 24) && (p.visibility ?? 1) < 0.5) {
          const s = poseLm[k === 23 ? 11 : 12];
          lerpInto(P, k, toV({ x: s.x, y: s.y + 0.55, z: 0 }), 0.3);
          continue;
        }
        lerpInto(P, k, toV(p));
      }
    }
    const seen = [false, false];
    (handLms || []).slice(0, 2).forEach((lm) => {
      // Pick the slot whose pose wrist is nearest this hand's wrist.
      const w = toV(lm[0]);
      const slot = P[15] && P[16] ? (w.distanceTo(P[15]) < w.distanceTo(P[16]) ? 0 : 1) : seen[0] ? 1 : 0;
      if (seen[slot]) return;
      seen[slot] = true;
      const wristZ = P[slot === 0 ? 15 : 16]?.z ?? 0;
      const pts = lm.map((p) => { const v = toV({ x: p.x, y: p.y, z: 0 }); v.z = wristZ - p.z * 2.2; return v; });
      if (!H[slot]) H[slot] = pts;
      else H[slot].forEach((v, i) => v.lerp(pts[i], 0.6));
      // Snap the forearm end onto the hand's wrist so arm and hand stay connected.
      lerpInto(P, slot === 0 ? 15 : 16, H[slot][0], 0.8);
    });
    // Hands that vanish for a moment fade out instead of freezing in mid-air.
    [0, 1].forEach((i) => { if (!seen[i] && H[i]) { H[i]._miss = (H[i]._miss || 0) + 1; if (H[i]._miss > 6) H[i] = null; } else if (H[i]) H[i]._miss = 0; });
  }

  function resize() {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = "100%"; renderer.domElement.style.height = "100%";
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(container);
  resize();
  renderer.setAnimationLoop(() => { layout(); controls.update(); renderer.render(scene, camera); });

  return { update };
}

// Pose + hand landmark extraction from any image/canvas source, fully in-browser.
let trackers = null;
export async function loadTrackers() {
  if (trackers) return trackers;
  const { FilesetResolver, PoseLandmarker, HandLandmarker } = await import(MP);
  const fs = await FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const common = { runningMode: "VIDEO" };
  const [pose, hand] = await Promise.all([
    PoseLandmarker.createFromOptions(fs, { ...common, numPoses: 1, baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task", delegate: "CPU" } }),
    HandLandmarker.createFromOptions(fs, { ...common, numHands: 2, minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3, minTrackingConfidence: 0.3, baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", delegate: "CPU" } }),
  ]);
  let lastTs = 0;
  trackers = {
    detect(source) {
      const ts = Math.max(performance.now(), lastTs + 1);
      lastTs = ts;
      return { pose: pose.detectForVideo(source, ts).landmarks?.[0] || null, hands: hand.detectForVideo(source, ts).landmarks || [] };
    },
  };
  return trackers;
}
