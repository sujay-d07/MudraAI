import { describe, expect, it } from "vitest";
import { FEATURE_DIM, FeatureEncoder, handPresence, LAYOUT, type HolisticFrame, type Point } from "../src/index.ts";

const P = (x: number, y: number, z = 0): Point => ({ x, y, z, visibility: 0.9 });
function frame(opts: { right?: boolean; left?: boolean; rightX?: number } = {}): HolisticFrame {
  const pose = Array.from({ length: 33 }, () => P(0.5, 0.5));
  pose[0] = P(0.5, 0.3); // nose
  pose[11] = P(0.6, 0.5); // left shoulder (image right when not mirrored)
  pose[12] = P(0.4, 0.5);
  const hand = (cx: number) => Array.from({ length: 21 }, (_, i) => P(cx, 0.7 - i * 0.005));
  return {
    poseLandmarks: [pose],
    leftHandLandmarks: opts.left ? [hand(0.65)] : [],
    rightHandLandmarks: opts.right ? [hand(opts.rightX ?? 0.35)] : [],
    faceLandmarks: [],
  };
}

describe("feature encoder", () => {
  it("layout covers exactly FEATURE_DIM", () => {
    const end = Math.max(...Object.values(LAYOUT).map(([s, l]) => s + l));
    expect(end).toBe(FEATURE_DIM);
  });

  it("normalises to shoulder midpoint origin and shoulder-width scale", () => {
    const f = new FeatureEncoder({ aspect: 1, dominantHand: "right" }).encode(frame());
    const [at] = LAYOUT.pose;
    const leftShoulder = 5; // index of pose landmark 11 in spec.points.pose.indices
    expect(f.values[at + leftShoulder * 4]).toBeCloseTo(0.5);
    expect(f.values[at + leftShoulder * 4 + 1]).toBeCloseTo(0);
  });

  it("masks missing hands instead of zero-filling silently", () => {
    const f = new FeatureEncoder({ aspect: 1, dominantHand: "right" }).encode(frame({ right: true }));
    expect(handPresence(f)).toEqual([false, true]);
    const [lAt, lLen] = LAYOUT.left_hand;
    expect([...f.mask.slice(lAt, lAt + lLen)].every((m) => m === 0)).toBe(true);
  });

  it("returns an all-missing vector when shoulders are not visible", () => {
    const fr = frame({ right: true });
    fr.poseLandmarks = [];
    const f = new FeatureEncoder({ aspect: 1, dominantHand: "right" }).encode(fr);
    expect(f.mask.every((m) => m === 0)).toBe(true);
  });

  it("canonicalises a left-dominant signer onto the right-hand channels", () => {
    const f = new FeatureEncoder({ aspect: 1, dominantHand: "left" }).encode(frame({ left: true }));
    expect(handPresence(f)).toEqual([false, true]);
  });

  it("computes wrist velocity from the previous frame only", () => {
    const enc = new FeatureEncoder({ aspect: 1, dominantHand: "right" });
    const [vAt] = LAYOUT.velocity;
    expect(enc.encode(frame({ right: true })).mask[vAt + 3]).toBe(0);
    const f2 = enc.encode(frame({ right: true, rightX: 0.3 }));
    expect(f2.mask[vAt + 3]).toBe(1);
    expect(f2.values[vAt + 3]).toBeCloseTo(-0.25); // moved 0.05 / shoulder width 0.2
  });
});
