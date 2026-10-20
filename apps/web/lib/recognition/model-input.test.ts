import { describe, expect, it } from "vitest";
import { FEATURE_DIM, LAYOUT } from "@mudraai/feature-spec";
import { buildModelInput, MODEL_INPUT_DIM, resample, softmax, toFixedRate, trimToHands, type Frame } from "./model-input";

// Exact parity with ml/train/mudra_train/data.py was verified on 60 real clips (max |diff| = 0); these pin the behaviour.
function frame(hands: boolean, value = 1): Frame {
  const values = new Float32Array(FEATURE_DIM).fill(value), mask = new Uint8Array(FEATURE_DIM);
  mask.fill(1, LAYOUT.pose[0], LAYOUT.pose[0] + LAYOUT.pose[1]);
  if (hands) mask.fill(1, LAYOUT.right_hand[0], LAYOUT.right_hand[0] + LAYOUT.right_hand[1]);
  return { values, mask };
}

describe("model input", () => {
  it("trims frames without hands, keeping a 2-frame margin", () => {
    const clip = [...Array(5)].map(() => frame(false)).concat([frame(true), frame(true)], [...Array(5)].map(() => frame(false)));
    expect(trimToHands(clip)).toHaveLength(2 + 2 + 2);
  });

  it("keeps clips with no hands whole", () => {
    expect(trimToHands([frame(false), frame(false), frame(false)])).toHaveLength(3);
  });

  it("resamples long clips to the model's frame budget, interpolating values", () => {
    const clip = [frame(true, 0), frame(true, 10)];
    const out = resample(clip, 3);
    expect(out).toHaveLength(3);
    expect(out[1]!.values[LAYOUT.right_hand[0]]).toBeCloseTo(5);
  });

  it("zeros masked features and appends one presence flag per block", () => {
    const { x, frames } = buildModelInput([frame(true, 2)], 96);
    expect(frames).toBe(1);
    expect(x).toHaveLength(MODEL_INPUT_DIM);
    expect(x[LAYOUT.left_hand[0]]).toBe(0); // left hand absent → 0, not the raw value
    expect(x[LAYOUT.right_hand[0]]).toBe(2);
    const flags = Array.from(x.slice(FEATURE_DIM));
    const blocks = Object.keys(LAYOUT);
    expect(flags[blocks.indexOf("pose")]).toBe(1);
    expect(flags[blocks.indexOf("right_hand")]).toBe(1);
    expect(flags[blocks.indexOf("left_hand")]).toBe(0);
  });

  it("caps length at maxFrames", () => {
    expect(buildModelInput([...Array(200)].map(() => frame(true)), 96).frames).toBe(96);
  });

  it("softmax sums to one", () => {
    expect(softmax([1, 2, 3]).reduce((a, b) => a + b)).toBeCloseTo(1);
  });
});

describe("toFixedRate (live capture slower than 25 fps)", () => {
  // A right wrist moving at constant speed, captured at 10 fps for 1 s.
  const slow = Array.from({ length: 11 }, (_, i) => {
    const f = frame(true, 0);
    f.values[LAYOUT.right_hand[0]] = i * 0.1; // wrist x: 0.1 per 100 ms
    return { ...f, t: i * 100 };
  });
  const out = toFixedRate(slow, 25);
  const [vAt] = LAYOUT.velocity;

  it("produces 25 frames per second of capture time", () => expect(out).toHaveLength(26));
  it("interpolates positions by time", () => expect(out[5]!.values[LAYOUT.right_hand[0]]).toBeCloseTo(0.2)); // 200 ms
  it("recomputes velocity per 40 ms frame, not per captured frame", () => {
    expect(out[0]!.mask[vAt + 3]).toBe(0); // first frame has no previous
    expect(out[3]!.values[vAt + 3]).toBeCloseTo(0.04); // right wrist dx over 40 ms
    expect(out[3]!.mask[vAt + 3]).toBe(1);
  });
});
