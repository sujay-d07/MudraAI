// ISL-IR → PlaybackPlan (ARCHITECTURE.md §5.4). A validated whole-phrase clip wins when one exists;
// otherwise each token becomes a sign clip, fingerspelled letters, or a labelled card for signs whose
// clip has not been recorded/imported yet (never silently skipped).
import type { IslIr } from "@mudraai/isl-ir";
import { lexicon } from "@mudraai/lexicon";

export type PlaybackItem =
  | { kind: "clip"; label: string; asset_uri: string; sign_id: string | null }
  | { kind: "fingerspell"; label: string; letters: string[] }
  | { kind: "card"; label: string; detail: string };

export interface PlaybackPlan {
  utterance_id: string;
  items: PlaybackItem[];
  nmm: IslIr["nmm"];
  caption: string;
  verified: boolean;
}

export const gifUri = (name: string) => `/signs/gifs/${encodeURIComponent(name)}.gif`;
export const letterUri = (l: string) => `/signs/letters/${l.toLowerCase()}.jpg`;

export function toPlaybackPlan(ir: IslIr, caption: string, phraseGif: string | null): PlaybackPlan {
  const base = { utterance_id: ir.utterance_id, nmm: ir.nmm, caption, verified: ir.provenance.review_status === "validated" };
  const hasSlot = ir.tokens.some((t) => t.kind !== "sign");
  if (phraseGif && !hasSlot) return { ...base, items: [{ kind: "clip", label: caption, asset_uri: gifUri(phraseGif), sign_id: null }] };

  const items = ir.tokens.map((t): PlaybackItem => {
    if (t.kind === "number") return { kind: "card", label: String(t.value), detail: "number sign" };
    if (t.kind === "fingerspell") {
      if (t.script !== "latin") return { kind: "card", label: t.text, detail: "Devanagari fingerspelling clips not available yet" };
      return { kind: "fingerspell", label: t.text, letters: [...t.text.replace(/[^A-Z]/g, "")] };
    }
    const gif = lexicon.byId.get(t.sign_id)?.gif;
    return gif ? { kind: "clip", label: t.gloss, asset_uri: gifUri(gif), sign_id: t.sign_id } : { kind: "card", label: t.gloss, detail: "sign clip pending (see docs/VOCABULARY.md)" };
  });
  return { ...base, items };
}
