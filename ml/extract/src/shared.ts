// Shared output helpers: every extractor writes the same index.csv columns and .npz layout.
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { npz, type NpArray } from "./npz.ts";

export const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
export const SPEC = JSON.parse(readFileSync(join(REPO, "packages/feature-spec/feature_spec.v1.json"), "utf8"));

export const INDEX_COLUMNS = ["path", "dataset", "sign_id", "label", "signer", "frames", "hand_frames", "fps", "src_width", "src_height", "width", "height", "duration_s", "feature_spec", "landmarker"] as const;
export type IndexRow = Record<(typeof INDEX_COLUMNS)[number], string | number>;

const csv = (v: string | number) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));

export function appendIndex(outDir: string, row: IndexRow): void {
  const path = join(outDir, "index.csv");
  if (!existsSync(path)) {
    mkdirSync(outDir, { recursive: true });
    writeFileSync(path, INDEX_COLUMNS.join(",") + "\n");
  }
  appendFileSync(path, INDEX_COLUMNS.map((c) => csv(row[c])).join(",") + "\n");
}

/** Atomic write: a crash never leaves a half-written .npz that a resumed run would skip. */
export function writeNpz(path: string, arrays: Record<string, NpArray>): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path + ".part", npz(arrays));
  renameSync(path + ".part", path);
}

export const LANDMARKER = `${SPEC.landmarker.package}@${SPEC.landmarker.version}`;
