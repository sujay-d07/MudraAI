import { describe, expect, it } from "vitest";
import { classify, dtw, HAND_DIM, MATCH_DIM, rejectThreshold, resample, type Template } from "./matcher";

// Synthetic right-hand signs: a wrist path plus a hand shape, with per-take jitter and speed changes.
let seed = 7;
const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
function take(kind: "circle" | "up" | "flat", frames: number, jitter = 0.03): Float32Array[] {
  return Array.from({ length: frames }, (_, t) => {
    const f = new Float32Array(MATCH_DIM);
    const o = HAND_DIM; // right hand
    const p = t / (frames - 1);
    f[o] = 1;
    const [x, y] = kind === "circle" ? [0.6 * Math.cos(p * 6.28), 0.6 * Math.sin(p * 6.28)] : kind === "up" ? [0.3, 1 - 2 * p] : [-0.8 + 1.6 * p, 0.4];
    f[o + 1] = x + rand() * jitter;
    f[o + 2] = y + rand() * jitter;
    for (let k = 4; k < HAND_DIM; k++) f[o + k] = (kind === "flat" ? 0.5 : kind === "up" ? -0.5 : Math.sin(k)) + rand() * jitter;
    return f;
  });
}
const tpl = (sign_id: string, kind: "circle" | "up" | "flat", frames: number): Template => ({ id: `${sign_id}-${frames}`, sign_id, seq: resample(take(kind, frames)), created_at: 0 });

describe("few-shot matcher", () => {
  const templates = [tpl("isl_hello", "circle", 20), tpl("isl_hello", "circle", 28), tpl("isl_yes", "up", 18), tpl("isl_yes", "up", 25), tpl("isl_no", "flat", 22), tpl("isl_no", "flat", 30)];
  const threshold = rejectThreshold(templates);

  it("is zero for identical sequences and symmetric", () => {
    const a = resample(take("circle", 20)), b = resample(take("up", 20));
    expect(dtw(a, a)).toBe(0);
    expect(dtw(a, b)).toBeCloseTo(dtw(b, a), 6);
  });

  it("recognises each sign at a different speed than it was taught", () => {
    for (const [kind, id] of [["circle", "isl_hello"], ["up", "isl_yes"], ["flat", "isl_no"]] as const) {
      const [top] = classify(resample(take(kind, 40)), templates, threshold);
      expect(top?.sign_id).toBe(id);
      expect(top!.confidence).toBeGreaterThan(0.6);
    }
  });

  it("gives low confidence to something it was never taught", () => {
    const stranger = Array.from({ length: 20 }, () => {
      const f = new Float32Array(MATCH_DIM);
      f[0] = 1; // left hand only
      return f;
    });
    const [top] = classify(resample(stranger), templates, threshold);
    expect(top!.confidence).toBeLessThan(0.35);
  });
});
