"use client";
// Shared recogniser state: the taught (few-shot) session, the demo-script session, and the user's taught takes.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, useSyncExternalStore, type ReactNode } from "react";
import { lexicon } from "@mudraai/lexicon";
import { MockMlSession } from "@/lib/ml/mock-session";
import { ModelSession, type ModelStatus } from "@/lib/ml/model-session";
import type { MlSession } from "@/lib/ml/protocol";
import { TaughtSession, type RecordingResult } from "@/lib/ml/taught-session";
import type { Template } from "@/lib/recognition/matcher";
import { deleteTemplate, exportTemplates, importTemplates, loadTemplates, saveTemplate } from "@/lib/recognition/store";
import { useSettings } from "./settings";

export const SCRIPTABLE = lexicon.phrases.filter((p) => !p.slots.length);
const IDLE: ModelStatus = { state: "idle" };

interface RecognizerValue {
  session: MlSession;
  taught: TaughtSession;
  modelStatus: ModelStatus;
  templates: Template[];
  taughtSignCount: number;
  storageError: string | null;
  /** Arm the taught session to record one take; resolves with the outcome. */
  record: (sign_id: string, onResult: (r: RecordingResult, saved: Template | null) => void) => void;
  cancelRecording: () => void;
  deleteSign: (sign_id: string) => Promise<number>;
  exportJson: () => string;
  importJson: (json: string) => Promise<number>;
  scriptPhraseId: string;
  setScriptPhraseId: (id: string) => void;
}

const Ctx = createContext<RecognizerValue | null>(null);

export function RecognizerProvider({ children }: { children: ReactNode }) {
  const { settings } = useSettings();
  const [taught] = useState(() => new TaughtSession());
  const [mock] = useState(() => new MockMlSession());
  const [model] = useState(() => new ModelSession());
  const modelStatus = useSyncExternalStore(model.subscribeStatus, model.getStatus, () => IDLE);
  const [templates, setTemplates] = useState<Template[]>([]);
  const [storageError, setStorageError] = useState<string | null>(null);
  const [scriptPhraseId, setScriptPhraseId] = useState(SCRIPTABLE[0]!.id);

  useEffect(() => {
    loadTemplates()
      .then(setTemplates)
      .catch((e) => setStorageError(`Saved signs could not be loaded: ${e instanceof Error ? e.message : e}`));
  }, []);
  useEffect(() => {
    taught.setTemplates(templates);
  }, [taught, templates]);
  useEffect(() => {
    const ids = SCRIPTABLE.find((p) => p.id === scriptPhraseId)?.sign_ids ?? [];
    mock.setScript(ids.map((sign_id) => ({ sign_id, confidence: 0.9 })));
  }, [mock, scriptPhraseId]);

  const record = useCallback<RecognizerValue["record"]>(
    (sign_id, onResult) => {
      taught.record(sign_id, (r) => {
        if (!r.ok || !r.seq) return onResult(r, null);
        const t: Template = { id: crypto.randomUUID(), sign_id, seq: r.seq, created_at: Date.now() };
        setTemplates((prev) => [...prev, t]);
        saveTemplate(t).catch((e) => setStorageError(`Saving failed: ${e instanceof Error ? e.message : e}`));
        onResult(r, t);
      });
    },
    [taught],
  );

  const deleteSign = useCallback(
    async (sign_id: string) => {
      const doomed = templates.filter((t) => t.sign_id === sign_id);
      await Promise.all(doomed.map((t) => deleteTemplate(t.id)));
      setTemplates((prev) => prev.filter((t) => t.sign_id !== sign_id));
      return doomed.length;
    },
    [templates],
  );

  const importJson = useCallback(async (json: string) => {
    const n = await importTemplates(json);
    setTemplates(await loadTemplates());
    return n;
  }, []);

  const value = useMemo<RecognizerValue>(
    () => ({
      session: settings.engine === "model" ? model : settings.engine === "taught" ? taught : mock,
      modelStatus,
      taught,
      templates,
      taughtSignCount: new Set(templates.map((t) => t.sign_id)).size,
      storageError,
      record,
      cancelRecording: () => taught.cancelRecording(),
      deleteSign,
      exportJson: () => exportTemplates(templates),
      importJson,
      scriptPhraseId,
      setScriptPhraseId,
    }),
    [settings.engine, model, modelStatus, taught, mock, templates, storageError, record, deleteSign, importJson, scriptPhraseId],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useRecognizer() {
  const v = useContext(Ctx);
  if (!v) throw new Error("useRecognizer must be used inside RecognizerProvider");
  return v;
}
