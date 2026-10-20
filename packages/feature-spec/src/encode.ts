// Landmark → feature encoder for feature_spec.v1.json (ARCHITECTURE.md §2.1).
// Pure TS with no MediaPipe import, so it runs in a Web Worker, in Node tests and in headless extraction.
import spec from "../feature_spec.v1.json" with { type: "json" };

export const FEATURE_SPEC_VERSION = spec.version;
export { spec as featureSpec };

export interface Point { x: number; y: number; z: number; visibility?: number }
export interface Category { categoryName: string; score: number }

/** Structural subset of MediaPipe's HolisticLandmarkerResult (first person only is used). */
export interface HolisticFrame {
  poseLandmarks: Point[][];
  leftHandLandmarks: Point[][];
  rightHandLandmarks: Point[][];
  faceLandmarks: Point[][];
  faceBlendshapes?: { categories: Category[] }[];
}

export interface EncodeOptions {
  /** Video width / height. x and z (which MediaPipe scales like x) are multiplied by it so all axes share the y scale. */
  aspect: number;
  dominantHand: "right" | "left";
}

const POSE = spec.points.pose.indices;
const FACE_PAIRS = spec.points.face.pairs as [number, number][];
const FACE_MID = spec.points.face.midline;
const POSE_PAIRS = spec.pose_mirror_pairs as [number, number][];
const BLEND = spec.points.face_blendshapes;
const HAND_N = 21;

const SIZES = {
  pose: POSE.length * 4,
  left_hand: HAND_N * 3,
  right_hand: HAND_N * 3,
  face: (FACE_PAIRS.length * 2 + FACE_MID.length) * 3,
  face_blendshapes: BLEND.length,
  hand_rel_wrist: 2 * HAND_N * 3,
  hand_to_face_dist: 2,
  hand_to_chest_dist: 2,
  velocity: 6,
} as const;

export const FEATURE_DIM = Object.values(SIZES).reduce((a, b) => a + b, 0);

/** Offset of each block in the output vector, in spec.layout_order. */
export const LAYOUT: Record<keyof typeof SIZES, [start: number, length: number]> = (() => {
  let o = 0;
  const out = {} as Record<keyof typeof SIZES, [number, number]>;
  for (const k of spec.layout_order as (keyof typeof SIZES)[]) {
    out[k] = [o, SIZES[k]];
    o += SIZES[k];
  }
  return out;
})();

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (a: V3) => Math.hypot(a[0], a[1], a[2]);

const swapLR = (name: string) => (name.endsWith("Left") ? name.slice(0, -4) + "Right" : name.endsWith("Right") ? name.slice(0, -5) + "Left" : name);

export interface EncodedFrame {
  values: Float32Array;
  mask: Uint8Array;
}

/**
 * Stateful encoder: velocity needs the previous frame's wrists.
 * Call reset() at utterance boundaries.
 */
export class FeatureEncoder {
  private prevWrist: [V3 | null, V3 | null] = [null, null];
  private readonly opts: EncodeOptions;
  // No TS parameter properties: this file must also run under Node's type stripping (headless extraction).
  constructor(opts: EncodeOptions) {
    this.opts = opts;
  }

  reset(): void {
    this.prevWrist = [null, null];
  }

  encode(frame: HolisticFrame): EncodedFrame {
    const values = new Float32Array(FEATURE_DIM);
    const mask = new Uint8Array(FEATURE_DIM);
    const mirror = this.opts.dominantHand === "left";
    const pose = frame.poseLandmarks[0];

    // Without shoulders there is no body frame; emit an all-missing vector.
    const ls = pose?.[11], rs = pose?.[12];
    if (!pose || !ls || !rs) {
      this.reset();
      return { values, mask };
    }

    const raw = (p: Point): V3 => [p.x * this.opts.aspect * (mirror ? -1 : 1), p.y, p.z * this.opts.aspect];
    const origin: V3 = [(raw(ls)[0] + raw(rs)[0]) / 2, (raw(ls)[1] + raw(rs)[1]) / 2, (raw(ls)[2] + raw(rs)[2]) / 2];
    const scale = Math.max(Math.hypot(raw(ls)[0] - raw(rs)[0], raw(ls)[1] - raw(rs)[1]), spec.normalization.min_scale);
    const n = (p: Point): V3 => {
      const r = raw(p);
      return [(r[0] - origin[0]) / scale, (r[1] - origin[1]) / scale, (r[2] - origin[2]) / scale];
    };
    const put = (at: number, xs: number[]) => {
      values.set(xs, at);
      mask.fill(1, at, at + xs.length);
    };

    // Pose: swap mirror pairs so "left shoulder" stays the non-dominant side.
    const poseSwap = new Map<number, number>();
    if (mirror) for (const [a, b] of POSE_PAIRS) poseSwap.set(a, b).set(b, a);
    const [poseAt] = LAYOUT.pose;
    POSE.forEach((idx, i) => {
      const p = pose[poseSwap.get(idx) ?? idx];
      if (p) put(poseAt + i * 4, [...n(p), p.visibility ?? 1]);
    });

    // Hands, laid out as [non-dominant, dominant] = [left, right] after canonicalization.
    const hands = mirror ? [frame.rightHandLandmarks[0], frame.leftHandLandmarks[0]] : [frame.leftHandLandmarks[0], frame.rightHandLandmarks[0]];
    const nose = pose[0] ? n(pose[0]) : null;
    const wrists: [V3 | null, V3 | null] = [null, null];
    hands.forEach((hand, h) => {
      if (!hand || hand.length < HAND_N) return;
      const pts = hand.slice(0, HAND_N).map(n);
      put(LAYOUT[h === 0 ? "left_hand" : "right_hand"][0], pts.flat());

      const wrist = pts[0]!, size = Math.max(norm(sub(pts[9]!, wrist)), 1e-3);
      put(LAYOUT.hand_rel_wrist[0] + h * HAND_N * 3, pts.flatMap((p) => sub(p, wrist).map((c) => c / size)));
      if (nose) put(LAYOUT.hand_to_face_dist[0] + h, [norm(sub(wrist, nose))]);
      put(LAYOUT.hand_to_chest_dist[0] + h, [norm(wrist)]);
      wrists[h] = wrist;
      const prev = this.prevWrist[h];
      if (prev) put(LAYOUT.velocity[0] + h * 3, sub(wrist, prev));
    });
    this.prevWrist = wrists;

    // Face: pairs swap under mirroring so index 2k is always the non-dominant side.
    const face = frame.faceLandmarks[0];
    if (face) {
      const order = [...FACE_PAIRS.flatMap(([a, b]) => (mirror ? [b, a] : [a, b])), ...FACE_MID];
      const [faceAt] = LAYOUT.face;
      order.forEach((idx, i) => {
        const p = face[idx];
        if (p) put(faceAt + i * 3, n(p));
      });
    }

    const cats = frame.faceBlendshapes?.[0]?.categories;
    if (cats?.length) {
      const score = new Map(cats.map((c) => [c.categoryName, c.score]));
      const [bsAt] = LAYOUT.face_blendshapes;
      BLEND.forEach((name, i) => {
        const s = score.get(mirror ? swapLR(name) : name);
        if (s !== undefined) put(bsAt + i, [s]);
      });
    }
    return { values, mask };
  }
}

/** Which hands are present in an encoded frame; used for rest-pose detection. */
export function handPresence(f: EncodedFrame): [left: boolean, right: boolean] {
  return [f.mask[LAYOUT.left_hand[0]] === 1, f.mask[LAYOUT.right_hand[0]] === 1];
}
