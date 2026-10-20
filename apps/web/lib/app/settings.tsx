"use client";
// User preferences, remembered per browser. Storage may be unavailable (private mode); defaults then apply.
import { createContext, useCallback, useContext, useState, useSyncExternalStore, type ReactNode } from "react";

export interface Settings {
  lang: "en" | "hi";
  speakAloud: boolean;
  view: "avatar" | "clip";
  rate: number;
  dominantHand: "right" | "left";
  /** model = trained ONNX recogniser; taught = few-shot from your own takes; script = demo backup. */
  engine: "model" | "taught" | "script";
}

export const DEFAULT_SETTINGS: Settings = { lang: "en", speakAloud: true, view: "avatar", rate: 1, dominantHand: "right", engine: "model" };
const KEY = "mudraai.settings.v1";

function read(): Settings {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? { ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as Partial<Settings>) } : DEFAULT_SETTINGS;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

const Ctx = createContext<{ settings: Settings; update: (patch: Partial<Settings>) => void } | null>(null);
const noopSubscribe = () => () => {};

export function SettingsProvider({ children }: { children: ReactNode }) {
  // Server render and first client render use defaults; stored values apply right after hydration.
  const hydrated = useSyncExternalStore(noopSubscribe, () => true, () => false);
  const [stored, setStored] = useState<Settings | null>(null);
  const settings = stored ?? (hydrated ? read() : DEFAULT_SETTINGS);

  const update = useCallback(
    (patch: Partial<Settings>) => {
      const next = { ...settings, ...patch };
      setStored(next);
      try {
        localStorage.setItem(KEY, JSON.stringify(next));
      } catch {
        /* not persisted; harmless */
      }
    },
    [settings],
  );
  return <Ctx.Provider value={{ settings, update }}>{children}</Ctx.Provider>;
}

export function useSettings() {
  const v = useContext(Ctx);
  if (!v) throw new Error("useSettings must be used inside SettingsProvider");
  return v;
}
