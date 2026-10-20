// Model input for the trained recogniser. Must match ml/train/mudra_train/data.py exactly
// (load_clip → trim_to_hands → resample → concat block_flags); a parity check against Python guards this.
import { FEATURE_DIM, LAYOUT } from "@mudraai/feature-spec";

const BLOCK_STARTS = Object.values(LAYOUT).map(([start]) => start);
export const MODEL_INPUT_DIM = FEATURE_DIM + BLOCK_STARTS.length;
const TRIM_MARGIN = 2;

export interface Frame { values: Float32Array; mask: Uint8Array }

/** Drop leading/trailing frames without hands (keeping a 2-frame margin). Clips with no hands are kept whole. */
export function trimToHands(frames: Frame[]): Frame[] {
  const [l] = LAYOUT.left_hand, [r] = LAYOUT.right_hand;
  let first = -1, last = -1;
  frames.forEach((f, i) => {
    if (f.mask[l] || f.mask[r]) {
      if (first < 0) first = i;
      last = i;
    }
  });
  if (first < 0) return frames;
  return frames.slice(Math.max(0, first - TRIM_MARGIN), Math.min(frames.length, last + 1 + TRIM_MARGIN));
}

/** Linear time resampling of values where both neighbours are present; nearest frame otherwise (and for the mask). */
export function resample(frames: Frame[], length: number): Frame[] {
  const T = frames.length;
  if (T === length) return frames;
  const out: Frame[] = [];
  for (let k = 0; k < length; k++) {
    const pos = length === 1 ? 0 : (k * (T - 1)) / (length - 1);
    const i0 = Math.floor(pos), i1 = Math.min(i0 + 1, T - 1), w = pos - i0;
    const a = frames[i0]!, b = frames[i1]!;
    const values = new Float32Array(FEATURE_DIM), mask = new Uint8Array(FEATURE_DIM);
    for (let d = 0; d < FEATURE_DIM; d++) {
      const near = w < 0.5 ? a : b;
      values[d] = a.mask[d] && b.mask[d] ? a.values[d]! * (1 - w) + b.values[d]! * w : near.values[d]!;
      mask[d] = near.mask[d]!;
    }
    out.push({ values, mask });
  }
  return out;
}

export interface TimedFrame extends Frame { t: number }

/**
 * Live capture often runs below 25 fps (Holistic on a laptop CPU manages ~10 fps). Training data is exactly 25 fps,
 * so a slower sequence would look shorter and faster than anything the model saw. This resamples by capture time
 * to the spec rate, then recomputes the velocity block the way the encoder does at 25 fps
 * (wrist(t) − wrist(t−1), present only when that hand is in both frames).
 */
export function toFixedRate(frames: TimedFrame[], fps: number): Frame[] {
  if (frames.length < 2) return frames;
  const step = 1000 / fps, t0 = frames[0]!.t, tEnd = frames[frames.length - 1]!.t;
  const out: Frame[] = [];
  let i = 0;
  for (let tau = t0; tau <= tEnd + 1e-6; tau += step) {
    while (i < frames.length - 2 && frames[i + 1]!.t < tau) i++;
    const a = frames[i]!, b = frames[i + 1]!;
    const w = b.t > a.t ? Math.min(1, Math.max(0, (tau - a.t) / (b.t - a.t))) : 0;
    const values = new Float32Array(FEATURE_DIM), mask = new Uint8Array(FEATURE_DIM);
    for (let d = 0; d < FEATURE_DIM; d++) {
      const near = w < 0.5 ? a : b;
      values[d] = a.mask[d] && b.mask[d] ? a.values[d]! * (1 - w) + b.values[d]! * w : near.values[d]!;
      mask[d] = near.mask[d]!;
    }
    out.push({ values, mask });
  }
  recomputeVelocity(out);
  return out;
}

function recomputeVelocity(frames: Frame[]): void {
  const [vAt] = LAYOUT.velocity;
  const hands = [LAYOUT.left_hand[0], LAYOUT.right_hand[0]];
  frames.forEach((f, t) => {
    hands.forEach((h, k) => {
      const prev = frames[t - 1];
      const ok = prev && prev.mask[h] && f.mask[h];
      for (let c = 0; c < 3; c++) {
        f.values[vAt + k * 3 + c] = ok ? f.values[h + c]! - prev.values[h + c]! : 0;
        f.mask[vAt + k * 3 + c] = ok ? 1 : 0;
      }
    });
  });
}

/** (T, 449 + 9) row-major float32: masked features followed by one presence flag per feature block. */
export function buildModelInput(raw: Frame[], maxFrames: number): { x: Float32Array; frames: number } {
  let frames = trimToHands(raw);
  if (frames.length > maxFrames) frames = resample(frames, maxFrames);
  const T = frames.length;
  const x = new Float32Array(T * MODEL_INPUT_DIM);
  frames.forEach((f, t) => {
    const row = t * MODEL_INPUT_DIM;
    for (let d = 0; d < FEATURE_DIM; d++) x[row + d] = f.mask[d] ? f.values[d]! : 0;
    BLOCK_STARTS.forEach((s, b) => (x[row + FEATURE_DIM + b] = f.mask[s] ? 1 : 0));
  });
  return { x, frames: T };
}

export function softmax(logits: Float32Array | number[]): number[] {
  const m = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
