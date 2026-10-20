// Loads and validates the lexicon + phrase bank JSON. Invalid data fails loudly at import time.
import { z } from "zod";
import { NmmType, SpeechAct, Polarity, TimeRef } from "@mudraai/isl-ir";
import signsJson from "../data/signs.json" with { type: "json" };
import phrasesJson from "../data/phrases.json" with { type: "json" };

export const GIF_SOURCE = {
  name: "Automatic-Indian-Sign-Language-Translator (satyam9090)",
  url: "https://github.com/satyam9090/Automatic-Indian-Sign-Language-Translator",
  license: "UNLICENSED: repo has no LICENSE file; permission required before public use",
} as const;

export const INCLUDE_SOURCE = {
  name: "INCLUDE (AI4Bharat)",
  url: "https://zenodo.org/records/4010759",
  license: "CC-BY-4.0",
} as const;

const SignRow = z.object({
  gloss: z.string().regex(/^[A-Z][A-Z-]*$/),
  en: z.string().min(1),
  hi: z.string().min(1),
  category: z.string(),
  tier: z.union([z.literal(1), z.literal(2)]),
  include: z.string().nullable(),
  include_videos: z.number().int().positive().optional(),
  gif: z.string().nullable(),
  aliases_en: z.array(z.string()).default([]),
  aliases_hi: z.array(z.string()).default([]),
});

const PhraseRow = z.object({
  id: z.string().regex(/^pb_[a-z]+_\d{3}$/),
  en: z.string().min(1),
  hi: z.string().min(1),
  signs: z.array(z.string()).min(1),
  act: SpeechAct,
  polarity: Polarity.default("affirmative"),
  time: TimeRef.optional(),
  nmm: z.array(z.tuple([NmmType, z.number().int(), z.number().int()])).default([]),
  gif: z.string().nullable(),
  aliases_en: z.array(z.string()).default([]),
  aliases_hi: z.array(z.string()).default([]),
});

export type Sign = z.infer<typeof SignRow> & { id: string; review_status: "draft" | "validated" };
export type Phrase = z.infer<typeof PhraseRow> & {
  domain: "general";
  review_status: "draft" | "validated";
  /** Sign ids in order; slots appear as "{name}". */
  sign_ids: string[];
  gloss_key: string;
  slots: string[];
};

export const signIdOf = (gloss: string) => "isl_" + gloss.toLowerCase().replace(/-/g, "_");
export const isSlot = (s: string) => /^\{[a-z_]+\}$/.test(s);

function load() {
  const signs: Sign[] = z
    .array(SignRow)
    .parse(signsJson.signs)
    .map((s) => ({ ...s, id: signIdOf(s.gloss), review_status: "draft" }));
  const byGloss = new Map(signs.map((s) => [s.gloss, s]));
  if (byGloss.size !== signs.length) throw new Error("lexicon: duplicate gloss");

  const phrases: Phrase[] = z
    .array(PhraseRow)
    .parse(phrasesJson.phrases)
    .map((p) => {
      for (const g of p.signs) if (!isSlot(g) && !byGloss.has(g)) throw new Error(`phrase ${p.id}: unknown gloss ${g}`);
      for (const [, a, b] of p.nmm) if (a > b || b >= p.signs.length) throw new Error(`phrase ${p.id}: bad nmm span`);
      const sign_ids = p.signs.map((g) => (isSlot(g) ? g : byGloss.get(g)!.id));
      return { ...p, domain: "general", review_status: "draft", sign_ids, gloss_key: sign_ids.join(" "), slots: p.signs.filter(isSlot) };
    });
  if (new Set(phrases.map((p) => p.id)).size !== phrases.length) throw new Error("phrase bank: duplicate id");
  return { signs, phrases, byGloss, byId: new Map(signs.map((s) => [s.id, s])) };
}

export const lexicon = load();
