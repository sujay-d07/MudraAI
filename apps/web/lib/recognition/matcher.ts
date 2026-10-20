// Few-shot sign matcher: nearest-neighbour over taught examples with dynamic time warping.
// Interim recogniser until the trained Conv1D+Transformer exists. Signer-dependent by design:
// it recognises the signs of whoever taught it, on the vocabulary they taught.
import { LAYOUT } from "@mudraai/feature-spec";

/** Per-frame matching features: for each hand [present, wrist xyz (body-normalised), 21×3 shape relative to wrist]. */
export const HAND_DIM = 1 + 3 + 63;
export const MATCH_DIM = 2 * HAND_DIM;
/** Every example is resampled to this many frames, so speed differences don't dominate. */
export const SEQ_LEN = 24;
export const MIN_SIGN_FRAMES = 6;

const SHAPE_W = 1.0;
const POS_W = 1.5;
const MISSING_HAND_COST = 2.0;
const DTW_BAND = 5;

export type MatchSeq = Float32Array; // SEQ_LEN × MATCH_DIM

/** Reduce one 449-dim encoded frame to matching features. */
export function toMatchFrame(values: Float32Array, mask: Uint8Array, offset = 0): Float32Array {
  const out = new Float32Array(MATCH_DIM);
  for (let h = 0; h < 2; h++) {
    const handAt = offset + LAYOUT[h === 0 ? "left_hand" : "right_hand"][0];
    if (!mask[handAt]) continue;
    const o = h * HAND_DIM;
    out[o] = 1;
    out.set(values.subarray(handAt, handAt + 3), o + 1);
    const relAt = offset + LAYOUT.hand_rel_wrist[0] + h * 63;
    out.set(values.subarray(relAt, relAt + 63), o + 4);
  }
  return out;
}

export const hasHands = (f: Float32Array) => f[0] === 1 || f[HAND_DIM] === 1;

/** Linear time-resampling to SEQ_LEN frames. Hand presence uses the nearer source frame. */
export function resample(frames: Float32Array[]): MatchSeq {
  const out = new Float32Array(SEQ_LEN * MATCH_DIM);
  const n = frames.length;
  for (let t = 0; t < SEQ_LEN; t++) {
    const pos = n === 1 ? 0 : (t * (n - 1)) / (SEQ_LEN - 1);
    const i = Math.floor(pos), f = pos - i;
    const a = frames[i]!, b = frames[Math.min(i + 1, n - 1)]!;
    const row = t * MATCH_DIM;
    for (let h = 0; h < 2; h++) {
      const o = h * HAND_DIM;
      const near = f < 0.5 ? a : b;
      // Interpolate only when both frames have the hand; otherwise copy the nearer frame.
      if (a[o] === 1 && b[o] === 1) {
        out[row + o] = 1;
        for (let d = 1; d < HAND_DIM; d++) out[row + o + d] = a[o + d]! * (1 - f) + b[o + d]! * f;
      } else if (near[o] === 1) out.set(near.subarray(o, o + HAND_DIM), row + o);
    }
  }
  return out;
}

function frameDist(A: MatchSeq, i: number, B: MatchSeq, j: number): number {
  let d = 0;
  for (let h = 0; h < 2; h++) {
    const a = i * MATCH_DIM + h * HAND_DIM, b = j * MATCH_DIM + h * HAND_DIM;
    const pa = A[a] === 1, pb = B[b] === 1;
    if (!pa && !pb) continue;
    if (pa !== pb) {
      d += MISSING_HAND_COST;
      continue;
    }
    let pos = 0;
    for (let k = 1; k <= 3; k++) pos += (A[a + k]! - B[b + k]!) ** 2;
    let shape = 0;
    for (let k = 4; k < HAND_DIM; k++) shape += Math.abs(A[a + k]! - B[b + k]!);
    d += POS_W * Math.sqrt(pos) + SHAPE_W * (shape / 63);
  }
  return d;
}

/** Banded DTW distance, normalised by path length. */
export function dtw(A: MatchSeq, B: MatchSeq): number {
  const n = SEQ_LEN, INF = Number.POSITIVE_INFINITY;
  const D = new Float64Array((n + 1) * (n + 1)).fill(INF);
  const L = new Uint16Array((n + 1) * (n + 1));
  D[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = Math.max(1, i - DTW_BAND); j <= Math.min(n, i + DTW_BAND); j++) {
      const c = frameDist(A, i - 1, B, j - 1);
      const k = i * (n + 1) + j;
      const up = (i - 1) * (n + 1) + j, left = i * (n + 1) + j - 1, diag = (i - 1) * (n + 1) + j - 1;
      let best = diag;
      if (D[up]! < D[best]!) best = up;
      if (D[left]! < D[best]!) best = left;
      D[k] = D[best]! + c;
      L[k] = L[best]! + 1;
    }
  }
  const end = n * (n + 1) + n;
  return D[end]! / Math.max(L[end]!, 1);
}

export interface Template { id: string; sign_id: string; seq: MatchSeq; created_at: number }
export interface Candidate { sign_id: string; distance: number; confidence: number }

/** Distance above which a sign is "not recognised", derived from how far apart the user's own takes are. */
export function rejectThreshold(templates: Template[]): number {
  const bySign = groupBySign(templates);
  const intra: number[] = [];
  for (const ts of bySign.values()) for (let i = 0; i < ts.length; i++) for (let j = i + 1; j < ts.length; j++) intra.push(dtw(ts[i]!.seq, ts[j]!.seq));
  if (!intra.length) return 1.2;
  intra.sort((a, b) => a - b);
  const median = intra[Math.floor(intra.length / 2)]!;
  return Math.max(0.4, median * 2.5);
}

/**
 * Rank signs for one observed sign. Per sign, distance = mean of its two closest takes (one if only one).
 * Confidence blends the margin to the runner-up with closeness relative to the rejection threshold.
 */
export function classify(seq: MatchSeq, templates: Template[], threshold: number, topK = 3): Candidate[] {
  const scored = [...groupBySign(templates)].map(([sign_id, ts]) => {
    const ds = ts.map((t) => dtw(seq, t.seq)).sort((a, b) => a - b);
    return { sign_id, distance: ds.length > 1 ? (ds[0]! + ds[1]!) / 2 : ds[0]! };
  });
  scored.sort((a, b) => a.distance - b.distance);
  const best = scored[0]?.distance ?? Number.POSITIVE_INFINITY;
  const second = scored[1]?.distance ?? best * 2 + 1e-6;
  return scored.slice(0, topK).map((s, i) => {
    const closeness = Math.max(0, 1 - s.distance / threshold);
    const margin = i === 0 ? Math.min(1, (second - best) / Math.max(second, 1e-6) / 0.35) : 0;
    return { ...s, confidence: i === 0 ? Math.max(0, Math.min(0.99, 0.55 * closeness + 0.45 * margin)) : Math.max(0, 0.5 * closeness) };
  });
}

function groupBySign(templates: Template[]): Map<string, Template[]> {
  const m = new Map<string, Template[]>();
  for (const t of templates) m.set(t.sign_id, [...(m.get(t.sign_id) ?? []), t]);
  return m;
}
