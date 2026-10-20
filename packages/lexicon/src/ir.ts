// Builds ISL-IR from phrase-bank entries and infers a coarse semantic frame from free text.
import { IR_VERSION, IslIr, type SemanticFrame, type Token, type SpeechAct } from "@mudraai/isl-ir";
import { lexicon, isSlot, type Phrase } from "./data.ts";
import { isDevanagari, normalize } from "./text.ts";

export const newUtteranceId = () => "utt_" + crypto.randomUUID();

export function phraseFrame(p: Phrase, slotValues: Record<string, string> = {}): SemanticFrame {
  return {
    speech_act: p.act,
    polarity: p.polarity,
    predicate: p.signs.find((g) => !isSlot(g)) ?? null,
    roles: {},
    time: p.time ? { ref: p.time, value: null } : null,
    quantities: [],
    named_entities: Object.values(slotValues),
  };
}

export function fingerspell(text: string): Token {
  return { kind: "fingerspell", text: isDevanagari(text) ? text : text.toUpperCase(), script: isDevanagari(text) ? "devanagari" : "latin" };
}

/** Phrase-bank entry → validated-shape IR. Slots are filled by fingerspelling. */
export function phraseToIr(p: Phrase, slotValues: Record<string, string> = {}, utteranceId = newUtteranceId()): IslIr {
  const tokens: Token[] = p.signs.map((g, i): Token => {
    if (isSlot(g)) {
      const v = slotValues[g.slice(1, -1)];
      if (!v) throw new Error(`phrase ${p.id}: slot ${g} not filled`);
      return fingerspell(v);
    }
    return { kind: "sign", sign_id: p.sign_ids[i]!, gloss: g };
  });
  return IslIr.parse({
    ir_version: IR_VERSION,
    utterance_id: utteranceId,
    semantic_frame: phraseFrame(p, slotValues),
    tokens,
    nmm: p.nmm.map(([type, a, b]) => ({ type, span: [a, b] })),
    timing: [],
    provenance: {
      source: "phrase_bank",
      phrase_bank_id: p.id,
      review_status: p.review_status === "validated" ? "validated" : "unverified",
      model_version: null,
      feature_spec: null,
    },
  });
}

const NEG_EN = /\b(not|no|never|nahi|nahin)\b/; // contractions are already expanded by normalize()
const NEG_HI = /(^| )(नहीं|नही|मत|न)( |$)/;
const WH_EN = /\b(what|where|who|when|why|how|which)\b/;
const YN_EN = /^(are|is|am|do|does|did|can|could|shall|should|may|will|would|have|has)\b/;
const WH_HI = /(कहां|कौन|कब|कैसे|कैसी|कितने|कितना|क्यों|किधर)/;

/** Best-effort frame for free text. Used only to veto fuzzy matches, never to generate output. */
export function inferFrame(text: string): SemanticFrame {
  const raw = text.trim();
  const n = normalize(raw);
  let speech_act: SpeechAct = "statement";
  if (WH_EN.test(n) || WH_HI.test(n) || (/ क्या( |$)/.test(` ${n}`) && !n.startsWith("क्या "))) speech_act = "question_wh";
  else if (YN_EN.test(n) || n.startsWith("क्या ") || raw.endsWith("?")) speech_act = "question_yn";
  const time = /\btomorrow\b/.test(n) ? "future" : /\byesterday\b/.test(n) ? "past" : null;
  return {
    speech_act,
    polarity: NEG_EN.test(n) || NEG_HI.test(n) ? "negative" : "affirmative",
    predicate: null,
    roles: {},
    time: time ? { ref: time, value: null } : null,
    quantities: (n.match(/\d+(\.\d+)?/g) ?? []).map(Number),
    named_entities: [],
  };
}

export const isQuestion = (a: SpeechAct) => a === "question_yn" || a === "question_wh";

export { lexicon };
