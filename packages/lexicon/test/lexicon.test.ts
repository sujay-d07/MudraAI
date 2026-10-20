import { describe, expect, it } from "vitest";
import { lexicon, planText, translateSigns, type PlanResult } from "../src/index.ts";

const plan = (t: string) => {
  const r = planText(t);
  if (r.kind !== "plan") throw new Error(`abstained on "${t}": ${r.reason}`);
  return r;
};
const glosses = (r: Extract<PlanResult, { kind: "plan" }>) =>
  r.ir.tokens.map((t) => (t.kind === "sign" ? t.gloss : t.kind === "fingerspell" ? `[${t.text}]` : String(t.value)));

describe("lexicon data", () => {
  it("has the planned size", () => {
    expect(lexicon.signs.length).toBeGreaterThanOrEqual(40);
    expect(lexicon.phrases.length).toBeGreaterThanOrEqual(40);
  });
  it("every tier-1 INCLUDE sign names its class and clip count", () => {
    for (const s of lexicon.signs.filter((s) => s.include)) expect(s.include_videos).toBeGreaterThan(0);
  });
  it("phrase gloss keys are unique, so ISL → text is unambiguous", () => {
    const keys = lexicon.phrases.map((p) => p.gloss_key);
    expect(new Set(keys).size).toBe(keys.length);
  });
});

describe("text → ISL golden set (M2: 100% of phrase-bank inputs)", () => {
  for (const p of lexicon.phrases.filter((p) => !p.slots.length)) {
    it(`${p.id}: "${p.en}" / "${p.hi}" and aliases`, () => {
      for (const t of [p.en, p.hi, ...p.aliases_en, ...p.aliases_hi]) {
        const r = plan(t);
        expect(r.match, t).toBe("exact");
        expect(r.phrase?.id, t).toBe(p.id);
        expect(r.ir.tokens.map((x) => (x.kind === "sign" ? x.sign_id : ""))).toEqual(p.sign_ids);
      }
    });
  }
});

describe("slots", () => {
  it("fingerspells an English name with its original casing", () => {
    const r = plan("My name is Ramesh");
    expect(r.phrase?.id).toBe("pb_gen_011");
    expect(glosses(r)).toEqual(["I", "NAME", "[RAMESH]"]);
    expect(r.ir.semantic_frame.named_entities).toEqual(["Ramesh"]);
  });
  it("keeps a Devanagari name in Devanagari", () => {
    const r = plan("मेरा नाम रमेश है");
    expect(r.ir.tokens[2]).toEqual({ kind: "fingerspell", text: "रमेश", script: "devanagari" });
  });
});

describe("fuzzy matching and the invariant veto", () => {
  it("tolerates punctuation and contractions", () => expect(plan("Where's the washroom??").phrase?.id).toBe("pb_gen_019"));
  it("tolerates small wording changes", () => expect(plan("so what is the problem").phrase?.id).toBe("pb_gen_020"));
  it("never maps a negated sentence onto its affirmative phrase", () => {
    const r = plan("i am really not sick today");
    expect(r.phrase?.id).not.toBe("pb_gen_035");
    expect(r.ir.semantic_frame.polarity).toBe("negative");
  });
  it("never maps a question onto a statement", () => {
    const r = plan("are you happy");
    expect(r.phrase?.id).not.toBe("pb_gen_034");
    expect(r.ir.semantic_frame.speech_act).toBe("question_yn");
  });
});

describe("compositional fallback", () => {
  it("builds signs word by word and labels the result unverified", () => {
    const r = plan("hello friend");
    expect(r.match).toBe("compositional");
    expect(glosses(r)).toEqual(["HELLO", "FRIEND"]);
    expect(r.ir.provenance.review_status).toBe("unverified");
  });
  it("keeps negation and puts NOT last", () => expect(glosses(plan("I am not happy"))).toEqual(["I", "HAPPY", "NOT"]));
  it("adds NOT when the negation word itself has no sign", () => expect(glosses(plan("my family never happy")).at(-1)).toBe("NOT"));
  it("abstains when nothing is known", () => expect(planText("qwerty zxcv").kind).toBe("abstain"));
});

describe("ISL → text", () => {
  it("round-trips every phrase-bank sign sequence", () => {
    for (const p of lexicon.phrases.filter((p) => !p.slots.length)) {
      const t = translateSigns(p.sign_ids.map((sign_id) => ({ sign_id, confidence: 0.9 })));
      expect(t.path).toBe("phrase_bank");
      expect(t.text_en).toBe(p.en);
      expect(t.text_hi).toBe(p.hi);
    }
  });
  it("falls back to a word-by-word reading with alternatives", () => {
    const t = translateSigns([{ sign_id: "isl_you", confidence: 0.9 }, { sign_id: "isl_happy", confidence: 0.8 }]);
    expect(t.path).toBe("word_by_word");
    expect(t.verified).toBe(false);
    expect(t.alternatives).toHaveLength(3);
  });
  it("abstains on low confidence", () => expect(translateSigns([{ sign_id: "isl_hello", confidence: 0.1 }]).path).toBe("abstained"));
});
