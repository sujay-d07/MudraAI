// Recognised sign sequence → Hindi/English text (ARCHITECTURE.md §4.4), phrase-bank first.
// Exact gloss-key match → validated phrase text. Otherwise a word-by-word gloss reading, labelled unverified.
import { IR_VERSION, IslIr, type Nmm, type SemanticFrame } from "@mudraai/isl-ir";
import { lexicon, type Phrase } from "./data.ts";
import { newUtteranceId, phraseFrame } from "./ir.ts";

export interface RecognisedSign { sign_id: string; confidence: number }

export interface Translation {
  /** null when abstaining: nothing trustworthy was recognised. */
  ir: IslIr | null;
  text_en: string;
  text_hi: string;
  path: "phrase_bank" | "word_by_word" | "abstained";
  verified: boolean;
  confidence: number;
  phrase_id: string | null;
  gif: string | null;
  /** Closest other phrase readings, best first (top-3 alternatives in the UI). */
  alternatives: { phrase_id: string; text_en: string; text_hi: string; distance: number }[];
}

const BY_KEY = new Map(lexicon.phrases.filter((p) => !p.slots.length).map((p) => [p.gloss_key, p]));

function editDistance(a: string[], b: string[]): number {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array<number>(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0]![j] = j;
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++)
      d[i]![j] = Math.min(d[i - 1]![j]! + 1, d[i]![j - 1]! + 1, d[i - 1]![j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1));
  return d[a.length]![b.length]!;
}

export const ABSTAIN_BELOW = 0.35;

export function translateSigns(signs: RecognisedSign[], observedNmm: Nmm[] = [], modelVersion: string | null = null, featureSpec: string | null = null): Translation {
  const ids = signs.map((s) => s.sign_id).filter((id) => lexicon.byId.has(id));
  // Geometric mean: one weak sign drags the utterance down, as it should.
  const confidence = signs.length ? Math.exp(signs.reduce((a, s) => a + Math.log(Math.max(s.confidence, 1e-6)), 0) / signs.length) : 0;
  const alternatives = lexicon.phrases
    .filter((p) => !p.slots.length && p.gloss_key !== ids.join(" "))
    .map((p) => ({ p, distance: editDistance(ids, p.sign_ids) }))
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 3)
    .map(({ p, distance }) => ({ phrase_id: p.id, text_en: p.en, text_hi: p.hi, distance }));

  const provenance = (source: "phrase_bank" | "recognizer", p: Phrase | null) => ({
    source,
    phrase_bank_id: p?.id ?? null,
    review_status: p?.review_status === "validated" ? ("validated" as const) : ("unverified" as const),
    model_version: modelVersion,
    feature_spec: featureSpec,
  });

  if (!ids.length || confidence < ABSTAIN_BELOW) {
    return { ir: null, text_en: "", text_hi: "", path: "abstained", verified: false, confidence, phrase_id: null, gif: null, alternatives };
  }

  const tokens = ids.map((id) => ({ kind: "sign" as const, sign_id: id, gloss: lexicon.byId.get(id)!.gloss }));
  const timing = signs.map((s, i) => ({ token: i, start_ms: 0, end_ms: 0, confidence: s.confidence }));
  const nmm = observedNmm.filter((m) => m.span[1] < tokens.length);
  const phrase = BY_KEY.get(ids.join(" "));

  if (phrase) {
    const ir = IslIr.parse({ ir_version: IR_VERSION, utterance_id: newUtteranceId(), semantic_frame: phraseFrame(phrase), tokens, nmm: phrase.nmm.map(([type, a, b]) => ({ type, span: [a, b] })), timing, provenance: provenance("phrase_bank", phrase) });
    return { ir, text_en: phrase.en, text_hi: phrase.hi, path: "phrase_bank", verified: phrase.review_status === "validated", confidence, phrase_id: phrase.id, gif: phrase.gif, alternatives };
  }

  const negative = ids.some((id) => id === "isl_not" || id === "isl_no") || nmm.some((m) => m.type === "headshake");
  const question = ids.some((id) => id === "isl_what" || id === "isl_where") ? "question_wh" : nmm.some((m) => m.type === "brow_raise") ? "question_yn" : "statement";
  const frame: SemanticFrame = { speech_act: question, polarity: negative ? "negative" : "affirmative", predicate: tokens[0]!.gloss, roles: {}, time: null, quantities: [], named_entities: [] };
  const words = (k: "en" | "hi") => ids.map((id) => lexicon.byId.get(id)![k]).join(" ");
  const mark = question === "statement" ? "" : "?";
  const ir = IslIr.parse({ ir_version: IR_VERSION, utterance_id: newUtteranceId(), semantic_frame: frame, tokens, nmm, timing, provenance: provenance("recognizer", null) });
  return { ir, text_en: cap(words("en")) + mark, text_hi: words("hi") + mark, path: "word_by_word", verified: false, confidence, phrase_id: null, gif: null, alternatives };
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
