import { describe, expect, it } from "vitest";
import { RestPoseSegmenter } from "./segmenter";

describe("RestPoseSegmenter", () => {
  it("splits signs on short pauses and ends the sentence on a long one", () => {
    const s = new RestPoseSegmenter(350, 1500, 3);
    const ev: [number, string | null][] = [];
    const push = (v: boolean, t: number) => ev.push([t, s.push(v, t)]);
    [0, 40, 80, 120].forEach((t) => push(true, t)); // sign 1
    [200, 500].forEach((t) => push(false, t)); // short pause → word boundary
    [540, 580, 620].forEach((t) => push(true, t)); // sign 2
    [700, 1000, 1500, 2130].forEach((t) => push(false, t)); // long pause → sentence end
    expect(ev.filter(([, e]) => e)).toEqual([
      [80, "sign_start"],
      [500, "sign_end"],
      [620, "sign_start"],
      [1000, "sign_end"],
      [2130, "utterance_end"],
    ]);
  });

  it("ignores single-frame flickers", () => {
    const s = new RestPoseSegmenter(350, 1500, 3);
    expect([s.push(true, 0), s.push(false, 40), s.push(true, 80), s.push(false, 120)]).toEqual([null, null, null, null]);
  });

  it("tolerates a brief drop-out inside a sign", () => {
    const s = new RestPoseSegmenter(350, 1500, 3);
    [0, 40, 80].forEach((t) => s.push(true, t));
    expect(s.push(false, 200)).toBe(null);
    expect(s.push(true, 240)).toBe(null);
    expect(s.signing).toBe(true);
  });
});
