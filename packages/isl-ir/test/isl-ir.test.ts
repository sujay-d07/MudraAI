import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { checkInvariants, IslIr, toJsonSchema, type SemanticFrame } from "../src/index.ts";

const frame = (o: Partial<SemanticFrame> = {}): SemanticFrame => ({
  speech_act: "statement", polarity: "affirmative", predicate: null, roles: {}, time: null, quantities: [], named_entities: [], ...o,
});

describe("semantic invariants (minimal pairs)", () => {
  it("passes identical frames", () => expect(checkInvariants(frame(), frame())).toEqual([]));
  it("catches 'I am sick' vs 'I am not sick'", () =>
    expect(checkInvariants(frame(), frame({ polarity: "negative" }))[0]?.invariant).toBe("polarity"));
  it("catches statement vs question", () =>
    expect(checkInvariants(frame({ speech_act: "question_yn" }), frame())[0]?.invariant).toBe("speech_act"));
  it("catches 'Platform 3' vs 'Platform 8'", () =>
    expect(checkInvariants(frame({ quantities: [3] }), frame({ quantities: [8] }))[0]?.invariant).toBe("numbers"));
  it("catches a dropped name", () =>
    expect(checkInvariants(frame({ named_entities: ["Ramesh"] }), frame())[0]).toEqual({ invariant: "named_entities", missing: ["Ramesh"] }));
  it("catches tomorrow vs yesterday", () =>
    expect(checkInvariants(frame({ time: { ref: "future", value: null } }), frame({ time: { ref: "past", value: null } }))[0]?.invariant).toBe("time"));
});

describe("IR schema", () => {
  const base = {
    ir_version: "isl-ir-1.0", utterance_id: "utt_1", semantic_frame: frame(),
    tokens: [{ kind: "sign", sign_id: "isl_hello", gloss: "HELLO" }], nmm: [], timing: [],
    provenance: { source: "phrase_bank", phrase_bank_id: "pb_gen_001", review_status: "unverified", model_version: null, feature_spec: null },
  };
  it("accepts a valid IR", () => expect(IslIr.safeParse(base).success).toBe(true));
  it("rejects an NMM span outside the tokens", () =>
    expect(IslIr.safeParse({ ...base, nmm: [{ type: "headshake", span: [0, 3] }] }).success).toBe(false));
  it("rejects malformed sign ids", () =>
    expect(IslIr.safeParse({ ...base, tokens: [{ kind: "sign", sign_id: "HELLO", gloss: "HELLO" }] }).success).toBe(false));
  it("committed schema.json matches the zod source (run `npm run gen` if this fails)", () => {
    const committed = JSON.parse(readFileSync(new URL("../schema.json", import.meta.url), "utf8"));
    expect(committed).toEqual(JSON.parse(JSON.stringify(toJsonSchema())));
  });
});
