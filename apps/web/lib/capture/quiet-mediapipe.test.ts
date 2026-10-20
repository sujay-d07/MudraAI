import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

describe("quietMediaPipeLogs", () => {
  const seen: string[] = [];
  beforeAll(async () => {
    vi.stubGlobal("window", {});
    console.error = (m: string) => void seen.push(m);
    console.warn = (m: string) => void seen.push(m);
    (await import("./quiet-mediapipe")).quietMediaPipeLogs();
  });
  afterAll(() => vi.unstubAllGlobals());

  it("drops MediaPipe start-up chatter", () => {
    console.error("INFO: Created TensorFlow Lite XNNPACK delegate for CPU.");
    console.warn("W1020 11:05:57.548999 2191552 inference_feedback_manager.cc:121] Feedback manager requires a model with a single signature inference.");
    console.warn("I1020 11:05:56.487000 2191552 gl_context.cc:408] GL version: 3.0");
    expect(seen).toEqual([]);
  });

  it("keeps real errors, including MediaPipe failures", () => {
    console.error("E1019 16:14:50.561999 2191552 calculator_graph.cc:945] UNIMPLEMENTED: CalculatorGraph::Run() failed");
    console.error("[mudra] inference failed");
    expect(seen).toHaveLength(2);
  });
});
