// Taught sign examples, kept in this browser's IndexedDB. Only landmark-derived numbers are stored, never video.
// Export/import moves them between devices (and can seed real training data later, with the signer's consent).
import { z } from "zod";
import { FEATURE_SPEC_VERSION } from "@mudraai/feature-spec";
import { MATCH_DIM, SEQ_LEN, type Template } from "./matcher";

const DB = "mudraai";
const STORE = "templates";

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function tx<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  try {
    return await new Promise<T>((resolve, reject) => {
      const req = fn(db.transaction(STORE, mode).objectStore(STORE));
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  } finally {
    db.close();
  }
}

export const loadTemplates = () => tx<Template[]>("readonly", (s) => s.getAll() as IDBRequest<Template[]>);
export const saveTemplate = (t: Template) => tx("readwrite", (s) => s.put(t));
export const deleteTemplate = (id: string) => tx("readwrite", (s) => s.delete(id));
export const clearTemplates = () => tx("readwrite", (s) => s.clear());

const ExportFile = z.object({
  kind: z.literal("mudraai-templates"),
  feature_spec: z.string(),
  seq_len: z.literal(SEQ_LEN),
  match_dim: z.literal(MATCH_DIM),
  templates: z.array(z.object({ id: z.string(), sign_id: z.string().regex(/^isl_[a-z0-9_]+$/), created_at: z.number(), seq: z.array(z.number()).length(SEQ_LEN * MATCH_DIM) })),
});

export function exportTemplates(templates: Template[]): string {
  return JSON.stringify({
    kind: "mudraai-templates",
    feature_spec: FEATURE_SPEC_VERSION,
    seq_len: SEQ_LEN,
    match_dim: MATCH_DIM,
    templates: templates.map((t) => ({ id: t.id, sign_id: t.sign_id, created_at: t.created_at, seq: Array.from(t.seq, (v) => Math.round(v * 1e4) / 1e4) })),
  });
}

/** Validates an export file and stores its templates. Returns how many were imported. */
export async function importTemplates(json: string): Promise<number> {
  const parsed = ExportFile.safeParse(JSON.parse(json));
  if (!parsed.success) throw new Error("Not a MudraAI templates file, or made with an incompatible version");
  if (parsed.data.feature_spec !== FEATURE_SPEC_VERSION) throw new Error(`File uses ${parsed.data.feature_spec}; this app uses ${FEATURE_SPEC_VERSION}`);
  for (const t of parsed.data.templates) await saveTemplate({ ...t, seq: Float32Array.from(t.seq) });
  return parsed.data.templates.length;
}
