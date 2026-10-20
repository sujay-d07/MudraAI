import { describe, expect, it } from "vitest";
import { FEATURE_DIM, FEATURE_SPEC_VERSION, LAYOUT } from "@mudraai/feature-spec";
import type { ClientMessage, ServerMessage } from "./protocol";
import { TaughtSession } from "./taught-session";

// Encoded 449-dim frames with only the right hand present; `kind` picks a distinct wrist path + hand shape.
function signFrames(kind: number, n: number, jitter = 0): { data: Float32Array; mask: Uint8Array } {
  const data = new Float32Array(n * FEATURE_DIM), mask = new Uint8Array(n * FEATURE_DIM);
  for (let f = 0; f < n; f++) {
    const base = f * FEATURE_DIM, p = f / (n - 1);
    const [hAt, hLen] = LAYOUT.right_hand;
    const relAt = LAYOUT.hand_rel_wrist[0] + 63;
    mask.fill(1, base + hAt, base + hAt + hLen);
    mask.fill(1, base + relAt, base + relAt + 63);
    const path = [[Math.cos(p * 6.28), Math.sin(p * 6.28)], [0.3, 1 - 2 * p], [-1 + 2 * p, 0.4]][kind]!;
    data[base + hAt] = path[0]! + jitter;
    data[base + hAt + 1] = path[1]! - jitter;
    for (let k = 0; k < 63; k++) data[base + relAt + k] = [Math.sin(k), 0.5, -0.5][kind]! + jitter;
  }
  return { data, mask };
}

function harness() {
  const s = new TaughtSession();
  const got: ServerMessage[] = [];
  s.onMessage((m) => got.push(m));
  let seq = 0;
  const send = (m: ClientMessage) => s.send(m);
  const sign = (kind: number, n: number, jitter = 0) => {
    const { data, mask } = signFrames(kind, n, jitter);
    send({ type: "frames", seq: seq++, t0_ms: 0, t_ms: Float64Array.from({ length: n }, (_, i) => i * 40), n, dim: FEATURE_DIM, data, mask });
    send({ type: "sign.end", seq_last: seq - 1 });
  };
  const flush = () => new Promise((r) => setTimeout(r, 0));
  send({ type: "session.start", feature_spec: FEATURE_SPEC_VERSION, fps: 25, src: "isl", target_lang: "en", domain: "general" });
  return { s, got, send, sign, flush, seq: () => seq };
}

async function teach(h: ReturnType<typeof harness>, sign_id: string, kind: number) {
  const seqs: Float32Array[] = [];
  for (const [n, j] of [[20, 0], [26, 0.02], [32, -0.02]] as const) {
    h.s.record(sign_id, (r) => r.seq && seqs.push(r.seq));
    h.sign(kind, n, j);
  }
  return seqs.map((seq, i) => ({ id: `${sign_id}-${i}`, sign_id, seq, created_at: 0 }));
}

describe("TaughtSession", () => {
  it("records takes, then recognises a two-sign sentence and translates it via the phrase bank", async () => {
    const h = harness();
    const templates = [...(await teach(h, "isl_i", 0)), ...(await teach(h, "isl_sick", 1)), ...(await teach(h, "isl_hello", 2))];
    expect(templates).toHaveLength(9);
    h.s.setTemplates(templates);
    h.send({ type: "utterance.end", seq_last: 0, reason: "rest_pose" }); // after teaching: no result expected
    await h.flush();
    expect(h.got.filter((m) => m.type === "result")).toHaveLength(0);

    h.sign(0, 24, 0.01); // I
    h.sign(1, 30, -0.01); // SICK
    h.send({ type: "utterance.end", seq_last: h.seq(), reason: "rest_pose" });
    await h.flush();
    const hyps = h.got.filter((m) => m.type === "hypothesis");
    expect(hyps.at(-1)).toMatchObject({ tokens: [{ gloss: "I" }, { gloss: "SICK" }] });
    const result = h.got.find((m) => m.type === "result");
    expect(result).toMatchObject({ path: "phrase_bank", text_en: "I am sick" });
  });

  it("asks to be taught when it knows no signs", async () => {
    const h = harness();
    h.sign(0, 24);
    await h.flush();
    expect(h.got.find((m) => m.type === "warning")).toMatchObject({ code: "out_of_vocab" });
  });

  it("rejects a take that is too short and stays armed", async () => {
    const h = harness();
    const results: boolean[] = [];
    h.s.record("isl_yes", (r) => results.push(r.ok));
    h.sign(0, 3);
    h.sign(0, 20);
    expect(results).toEqual([false, true]);
  });
});
