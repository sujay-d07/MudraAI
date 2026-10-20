import { existsSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { lexicon, planText } from "@mudraai/lexicon";
import { toPlaybackPlan } from "./playback";

const planFor = (text: string) => {
  const r = planText(text);
  if (r.kind !== "plan") throw new Error("abstained");
  return toPlaybackPlan(r.ir, r.phrase?.en ?? text, r.phrase?.gif ?? null);
};

describe("toPlaybackPlan", () => {
  it("uses the whole-phrase clip when the phrase has one", () => {
    const p = planFor("Shall I help you?");
    expect(p.items).toEqual([{ kind: "clip", label: "Shall I help you?", asset_uri: "/signs/gifs/shall%20I%20help%20you.gif", sign_id: null }]);
  });
  it("fingerspells names and shows cards for signs without clips", () => {
    const p = planFor("My name is Asha");
    expect(p.items.map((i) => i.kind)).toEqual(["card", "card", "fingerspell"]);
    expect(p.items[2]).toMatchObject({ letters: ["A", "S", "H", "A"] });
  });
  it("uses single-sign clips in compositional output", () => {
    const p = planFor("hello friend");
    expect(p.items[0]).toMatchObject({ kind: "clip", sign_id: "isl_hello" });
  });
  it("every GIF the lexicon references exists in signs/gifs", () => {
    const names = [...lexicon.signs.map((s) => s.gif), ...lexicon.phrases.map((p) => p.gif)].filter((g): g is string => !!g);
    const missing = names.filter((g) => !existsSync(new URL(`../../../../signs/gifs/${g}.gif`, import.meta.url)));
    expect(missing).toEqual([]);
  });
});
