// Text (Hindi/English) → ISL-IR planner (ARCHITECTURE.md §5.1), phrase-bank first.
// 1. exact match on phrase text/aliases (incl. slot templates)  → phrase_bank
// 2. fuzzy match ≥ FUZZY_MIN that passes the polarity/question/number veto → phrase_bank
// 3. word-by-word sign lookup + fingerspelling                      → compositional (always unverified)
// The constrained Gemini planner (§5.1 step 2) slots in between 2 and 3 later.
import { checkInvariants, IR_VERSION, IslIr, type Token, type Violation } from "@mudraai/isl-ir";
import { lexicon, type Phrase } from "./data.ts";
import { fingerspell, inferFrame, isQuestion, newUtteranceId, phraseFrame, phraseToIr } from "./ir.ts";
import { contentWords, isDevanagari, normalize, similarity } from "./text.ts";

export const FUZZY_MIN = 0.72;

export type Vetoed = { phrase_id: string; en: string; violations: Violation[] }[];

export type PlanResult =
  | {
      kind: "plan";
      ir: IslIr;
      match: "exact" | "fuzzy" | "compositional";
      /** exact/fuzzy: text similarity to the phrase; compositional: share of content words that have a sign. */
      score: number;
      phrase: Pick<Phrase, "id" | "en" | "hi" | "gif"> | null;
      /** Fuzzy candidates that were vetoed by the invariant check, for transparency in the UI. */
      vetoed: Vetoed;
    }
  | { kind: "abstain"; reason: string };

interface Variant { phrase: Phrase; text: string; slotRe: RegExp | null; slotNames: string[] }

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const VARIANTS: Variant[] = lexicon.phrases.flatMap((phrase) =>
  [phrase.en, phrase.hi, ...phrase.aliases_en, ...phrase.aliases_hi].map((t) => {
    const text = normalize(t);
    const slotNames = [...text.matchAll(/\{([a-z_]+)\}/g)].map((m) => m[1]!);
    const slotRe = slotNames.length ? new RegExp("^" + text.split(/\{[a-z_]+\}/).map(escapeRe).join("(.+?)") + "$") : null;
    return { phrase, text, slotRe, slotNames };
  }),
);
const EXACT = new Map(VARIANTS.filter((v) => !v.slotRe).map((v) => [v.text, v.phrase]));

/** Sign aliases, longest first, for compositional lookup. */
const SIGN_TERMS: [string, string][] = lexicon.signs
  .flatMap((s) => [s.en, s.hi, ...s.aliases_en, ...s.aliases_hi].map((t) => [normalize(t), s.gloss] as [string, string]))
  .sort((a, b) => b[0].split(" ").length - a[0].split(" ").length);
const TERM_MAP = new Map(SIGN_TERMS);
const MAX_TERM_WORDS = Math.max(...SIGN_TERMS.map(([t]) => t.split(" ").length));

export function planText(input: string): PlanResult {
  const n = normalize(input);
  if (!n) return { kind: "abstain", reason: "empty input" };

  const exact = EXACT.get(n);
  if (exact) return { kind: "plan", ir: phraseToIr(exact), match: "exact", score: 1, phrase: pick(exact), vetoed: [] };

  for (const v of VARIANTS) {
    const m = v.slotRe?.exec(n);
    // A name is 1–3 words that are not themselves sign terms ("my name is not sick" is not a name).
    if (!m || m.slice(1).some((x) => x.split(" ").length > 3 || x.split(" ").some((w) => TERM_MAP.has(w)))) continue;
    // Recover the slot value with its original casing/script from the raw input.
    const values = Object.fromEntries(v.slotNames.map((name, i) => [name, originalSpan(input, m[i + 1]!)]));
    return { kind: "plan", ir: phraseToIr(v.phrase, values), match: "exact", score: 1, phrase: pick(v.phrase), vetoed: [] };
  }

  const source = inferFrame(input);
  const vetoed: Vetoed = [];
  const ranked = VARIANTS.filter((v) => !v.slotRe)
    .map((v) => ({ v, score: similarity(n, v.text) }))
    .sort((a, b) => b.score - a.score);
  const seen = new Set<string>();
  for (const { v, score } of ranked) {
    if (score < FUZZY_MIN) break;
    if (seen.has(v.phrase.id)) continue;
    seen.add(v.phrase.id);
    const target = phraseFrame(v.phrase);
    // Hindi क्या-initial questions can be yes/no or wh, so only question-vs-statement is compared for speech act.
    const violations = checkInvariants({ ...source, speech_act: target.speech_act, time: source.time && target.time ? source.time : target.time }, target);
    if (isQuestion(source.speech_act) !== isQuestion(target.speech_act)) violations.push({ invariant: "speech_act", expected: source.speech_act, actual: target.speech_act });
    if (violations.length) {
      vetoed.push({ phrase_id: v.phrase.id, en: v.phrase.en, violations });
      continue;
    }
    return { kind: "plan", ir: phraseToIr(v.phrase), match: "fuzzy", score, phrase: pick(v.phrase), vetoed };
  }

  return compose(input, n, source, vetoed);
}

function compose(input: string, n: string, source: ReturnType<typeof inferFrame>, vetoed: Vetoed): PlanResult {
  const words = n.split(" ");
  const tokens: Token[] = [];
  let known = 0;
  for (let i = 0; i < words.length; ) {
    let hit: string | undefined, len = 0;
    for (let l = Math.min(MAX_TERM_WORDS, words.length - i); l >= 1 && !hit; l--) {
      hit = TERM_MAP.get(words.slice(i, i + l).join(" "));
      if (hit) len = l;
    }
    if (hit) {
      const s = lexicon.byGloss.get(hit)!;
      // Collapse repeats such as "my" + "I" from the same pronoun.
      const last = tokens.at(-1);
      if (!(last?.kind === "sign" && last.sign_id === s.id)) tokens.push({ kind: "sign", sign_id: s.id, gloss: s.gloss });
      known += len;
      i += len;
      continue;
    }
    const w = words[i++]!;
    if (!contentWords(w).length) continue;
    if (/^\d+$/.test(w)) tokens.push({ kind: "number", value: Number(w) });
    else tokens.push(fingerspell(originalSpan(input, w)));
  }
  const content = contentWords(n).length || 1;
  const coverage = known / content;
  if (!tokens.length || coverage === 0) return { kind: "abstain", reason: "no known signs in input; please rephrase or type a name to fingerspell" };

  // Negation must survive, and goes last as in the phrase bank (I UNDERSTAND NOT).
  const isNot = (t: Token) => t.kind === "sign" && t.sign_id === "isl_not";
  const hasNo = tokens.some((t) => t.kind === "sign" && t.sign_id === "isl_no");
  const rest = tokens.filter((t) => !isNot(t));
  tokens.length = 0;
  tokens.push(...rest);
  if (source.polarity === "negative" && !hasNo) tokens.push({ kind: "sign", sign_id: "isl_not", gloss: "NOT" });
  const last = tokens.length - 1;
  const nmm = [
    ...(isQuestion(source.speech_act) ? [{ type: source.speech_act === "question_wh" ? ("brow_furrow" as const) : ("brow_raise" as const), span: [0, last] as [number, number] }] : []),
    ...(source.polarity === "negative" ? [{ type: "headshake" as const, span: [last, last] as [number, number] }] : []),
  ];
  const ir = IslIr.parse({
    ir_version: IR_VERSION,
    utterance_id: newUtteranceId(),
    semantic_frame: source,
    tokens,
    nmm,
    timing: [],
    provenance: { source: "compositional", phrase_bank_id: null, review_status: "unverified", model_version: null, feature_spec: null },
  });
  return { kind: "plan", ir, match: "compositional", score: Math.min(coverage, 1), phrase: null, vetoed };
}

const pick = (p: Phrase) => ({ id: p.id, en: p.en, hi: p.hi, gif: p.gif });

/** Find `normSpan` in the raw input (case-insensitive) so names keep their original form. */
function originalSpan(raw: string, normSpan: string): string {
  if (isDevanagari(normSpan)) return normSpan;
  const i = raw.toLowerCase().indexOf(normSpan);
  return i >= 0 ? raw.slice(i, i + normSpan.length) : normSpan;
}
