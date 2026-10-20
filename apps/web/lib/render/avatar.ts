// 3D signing avatar (ARCHITECTURE.md §6 phase 2): a Three.js mannequin whose joints follow
// MediaPipe Holistic landmarks extracted from the sign clip currently on screen.
// Ported from the original prototype's avatar.js.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface Lm { x: number; y: number; z: number; visibility?: number }

const HAND_CONN: [number, number][] = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const ARM_CONN: [number, number][] = [[11,12],[11,13],[13,15],[12,14],[14,16]];
const POSE_KEYS = [0, 11, 12, 13, 14, 15, 16, 23, 24] as const;
// Rest pose so the avatar never renders empty (normalized image coordinates).
const REST: Record<number, [number, number]> = { 0: [0.5, 0.25], 11: [0.62, 0.48], 12: [0.38, 0.48], 13: [0.66, 0.72], 14: [0.34, 0.72], 15: [0.64, 0.95], 16: [0.36, 0.95], 23: [0.58, 1.05], 24: [0.42, 1.05] };
const HAND_MISS_FRAMES = 6;

export interface Avatar {
  /** Feed one frame of landmarks; hands may be empty. */
  update(pose: Lm[] | undefined, hands: Lm[][], frameAspect: number): void;
  /** Hand-only images (fingerspelling): body holds a raised-hand pose, the hand shape is shown in front of the chest. */
  updateHandShape(hand: Lm[] | undefined): void;
  /** Ease back to the rest pose (between clips, on cards). */
  rest(): void;
  dispose(): void;
}

export function createAvatar(container: HTMLElement, background = "#f3efe7"): Avatar {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(background);
  const camera = new THREE.PerspectiveCamera(35, 4 / 3, 0.1, 100);
  camera.position.set(0, -0.1, 8.5);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.domElement.style.width = "100%";
  renderer.domElement.style.height = "100%";
  renderer.domElement.setAttribute("aria-label", "3D signing avatar");
  container.appendChild(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, -0.3, 0);
  controls.enablePan = false;
  controls.minDistance = 4;
  controls.maxDistance = 12;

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
  const torsoGeo = new THREE.CylinderGeometry(1, 0.78, 1, 24);
  const UP = new THREE.Vector3(0, 1, 0);
  const makeBone = (r: number, mat: THREE.Material) => {
    const m = new THREE.Mesh(boneGeo, mat);
    m.userData.r = r;
    scene.add(m);
    return m;
  };
  const makeJoint = (r: number, mat: THREE.Material) => {
    const m = new THREE.Mesh(jointGeo, mat);
    m.scale.setScalar(r);
    scene.add(m);
    return m;
  };
  const tmp = new THREE.Vector3();
  function placeBone(m: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3) {
    tmp.subVectors(b, a);
    const len = tmp.length();
    m.visible = len > 1e-4;
    if (!m.visible) return;
    m.position.copy(a).addScaledVector(tmp, 0.5);
    m.quaternion.setFromUnitVectors(UP, tmp.normalize());
    m.scale.set(m.userData.r, len, m.userData.r);
  }

  const head = makeJoint(0.42, skin);
  const eyes = [makeJoint(0.05, dark), makeJoint(0.05, dark)] as const;
  const neck = makeBone(0.12, skin);
  const torso = new THREE.Mesh(torsoGeo, shirt);
  scene.add(torso);
  const shoulderCap = makeBone(1, shirt);
  const arms = ARM_CONN.map(() => makeBone(0.13, shirt));
  const armJoints = [11, 12, 13, 14].map(() => makeJoint(0.15, shirt));
  const handMeshes = [0, 1].map(() => ({
    joints: Array.from({ length: 21 }, (_, i) => makeJoint(i === 0 ? 0.07 : 0.045, skin)),
    bones: HAND_CONN.map(() => makeBone(0.035, skin)),
  }));

  // Smoothed 3D targets. Slot 0 = pose-left wrist (15), slot 1 = pose-right wrist (16).
  const P: Record<number, THREE.Vector3> = {};
  const H: [THREE.Vector3[] | null, THREE.Vector3[] | null] = [null, null];
  const miss = [0, 0];
  let aspect = 4 / 3;
  const toV = (p: { x: number; y: number; z: number }, zScale = 1.2) => new THREE.Vector3((p.x - 0.5) * 3.2 * aspect, (0.5 - p.y) * 3.2, -p.z * zScale);
  const lerpInto = (key: number, v: THREE.Vector3, k = 0.55) => {
    if (!P[key]) P[key] = v.clone();
    else P[key].lerp(v, k);
    return P[key];
  };
  // Fingerspelling pose: right (signer's dominant, screen-left) forearm raised in front of the chest.
  const SPELL: Record<number, [number, number]> = { ...REST, 14: [0.33, 0.66], 16: [0.42, 0.52] };
  const HAND_SPAN = 0.55; // wrist → middle-finger knuckle, in scene units
  const restTargets = () => Object.fromEntries(Object.entries(REST).map(([k, [x, y]]) => [Number(k), toV({ x, y, z: 0 })])) as Record<number, THREE.Vector3>;
  Object.assign(P, restTargets());
  let resting = false;

  const mid = new THREE.Vector3(), hipMid = new THREE.Vector3(), headPos = new THREE.Vector3(), top = new THREE.Vector3();
  function layout() {
    if (resting) {
      const r = restTargets();
      for (const k of POSE_KEYS) P[k]!.lerp(r[k]!, 0.08);
    }
    mid.addVectors(P[11]!, P[12]!).multiplyScalar(0.5);
    hipMid.addVectors(P[23]!, P[24]!).multiplyScalar(0.5);
    const shoulderW = P[11]!.distanceTo(P[12]!);
    // Head sits above the shoulders, nudged toward the nose for turns.
    headPos.set(P[0]!.x, Math.max(P[0]!.y, mid.y + shoulderW * 0.55), P[0]!.z);
    head.position.copy(headPos);
    head.scale.setScalar(shoulderW * 0.42);
    const eyeOff = shoulderW * 0.13;
    eyes[0].position.set(headPos.x - eyeOff, headPos.y + shoulderW * 0.05, headPos.z + shoulderW * 0.38);
    eyes[1].position.set(headPos.x + eyeOff, headPos.y + shoulderW * 0.05, headPos.z + shoulderW * 0.38);
    placeBone(neck, mid, headPos);
    top.copy(mid).lerp(hipMid, 0.04);
    torso.position.copy(top).lerp(hipMid, 0.5);
    torso.scale.set(shoulderW * 0.46, Math.max(top.distanceTo(hipMid), 0.2), shoulderW * 0.2);
    torso.quaternion.setFromUnitVectors(UP, tmp.subVectors(top, hipMid).normalize());
    shoulderCap.userData.r = shoulderW * 0.12;
    placeBone(shoulderCap, P[11]!, P[12]!);
    ARM_CONN.forEach(([a, b], i) => placeBone(arms[i]!, P[a]!, P[b]!));
    [11, 12, 13, 14].forEach((k, i) => armJoints[i]!.position.copy(P[k]!));
    handMeshes.forEach((h, hi) => {
      const pts = H[hi];
      h.joints.forEach((j, i) => {
        j.visible = !!pts;
        if (pts) j.position.copy(pts[i]!);
      });
      h.bones.forEach((b, i) => {
        b.visible = !!pts;
        if (pts) placeBone(b, pts[HAND_CONN[i]![0]]!, pts[HAND_CONN[i]![1]]!);
      });
    });
  }

  function update(pose: Lm[] | undefined, hands: Lm[][], frameAspect: number) {
    resting = false;
    if (frameAspect) aspect = frameAspect;
    if (pose) {
      for (const k of POSE_KEYS) {
        const p = pose[k];
        if (!p) continue;
        // Hips are usually out of frame in signing clips; keep them under the shoulders.
        if ((k === 23 || k === 24) && (p.visibility ?? 1) < 0.5) {
          const s = pose[k === 23 ? 11 : 12];
          if (s) lerpInto(k, toV({ x: s.x, y: s.y + 0.55, z: 0 }), 0.3);
          continue;
        }
        lerpInto(k, toV(p));
      }
    }
    const seen = [false, false];
    for (const lm of hands.slice(0, 2)) {
      if (lm.length < 21) continue;
      // Attach each hand to whichever pose wrist is nearer, so arm and hand stay connected.
      const w = toV(lm[0]!);
      const slot = w.distanceTo(P[15]!) < w.distanceTo(P[16]!) ? 0 : 1;
      if (seen[slot]) continue;
      seen[slot] = true;
      const wristZ = P[slot === 0 ? 15 : 16]!.z;
      const pts = lm.map((p) => {
        const v = toV({ x: p.x, y: p.y, z: 0 });
        v.z = wristZ - p.z * 2.2;
        return v;
      });
      const cur = H[slot];
      if (!cur) H[slot] = pts;
      else cur.forEach((v, i) => v.lerp(pts[i]!, 0.6));
      lerpInto(slot === 0 ? 15 : 16, H[slot]![0]!, 0.8);
    }
    // Hands that vanish briefly fade out instead of freezing in mid-air.
    for (const i of [0, 1]) {
      if (seen[i]) miss[i] = 0;
      else if (H[i] && ++miss[i]! > HAND_MISS_FRAMES) H[i] = null;
    }
  }

  function updateHandShape(lm: Lm[] | undefined) {
    resting = false;
    for (const [k, [x, y]] of Object.entries(SPELL)) lerpInto(Number(k), toV({ x, y, z: 0 }), 0.25);
    if (!lm || lm.length < 21) return;
    // Re-anchor the hand at the raised wrist and scale it to a natural size, whatever the image framing.
    const w = lm[0]!, m = lm[9]!;
    const span = Math.hypot(m.x - w.x, m.y - w.y) || 1;
    const anchor = P[16]!;
    const pts = lm.map((p) => new THREE.Vector3(anchor.x + ((p.x - w.x) / span) * HAND_SPAN, anchor.y - ((p.y - w.y) / span) * HAND_SPAN, anchor.z + 0.3 - (p.z / span) * HAND_SPAN));
    const cur = H[1];
    if (!cur) H[1] = pts;
    else cur.forEach((v, i) => v.lerp(pts[i]!, 0.6));
    H[0] = null;
    miss[0] = miss[1] = 0;
  }

  function resize() {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize);
  ro.observe(container);
  resize();
  renderer.setAnimationLoop(() => {
    layout();
    controls.update();
    renderer.render(scene, camera);
  });

  return {
    update,
    updateHandShape,
    rest() {
      resting = true;
      H[0] = H[1] = null;
    },
    dispose() {
      renderer.setAnimationLoop(null);
      ro.disconnect();
      controls.dispose();
      for (const g of [boneGeo, jointGeo, torsoGeo]) g.dispose();
      for (const m of [skin, shirt, dark]) m.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
