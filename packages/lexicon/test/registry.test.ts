import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { lexicon } from "../src/index.ts";

interface Entry { id: string; commercial_ok: boolean; role: string; covers: string[] | "all"; licence: string }
const registry = JSON.parse(readFileSync(new URL("../../../ml/datasets/registry.json", import.meta.url), "utf8")) as { datasets: Entry[] };

describe("dataset registry", () => {
  it("has unique ids", () => {
    const ids = registry.datasets.map((d) => d.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
  it("only lists sign ids that exist in the lexicon", () => {
    for (const d of registry.datasets) if (Array.isArray(d.covers)) for (const id of d.covers) expect(lexicon.byId.has(id), `${d.id}: ${id}`).toBe(true);
  });
  it("never puts a non-commercial source in the training mix", () => {
    for (const d of registry.datasets.filter((x) => x.role === "train")) expect(d.commercial_ok, d.id).toBe(true);
  });
  it("marks NC licences as not commercial", () => {
    for (const d of registry.datasets.filter((x) => /NC|non-commercial|C-UDA/i.test(x.licence))) expect(d.commercial_ok, d.id).toBe(false);
  });
});
