"use client";
import { useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";
import { SCRIPTABLE, useRecognizer } from "@/lib/app/recognizer";
import { useSettings } from "@/lib/app/settings";
import { IconButton, Segmented, Toggle } from "../ui";

function Row({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-line py-3.5 last:border-0">
      <div className="min-w-0">
        <div className="text-sm">{title}</div>
        {hint && <div className="text-xs text-faint">{hint}</div>}
      </div>
      {children}
    </div>
  );
}

export function SettingsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const { settings, update } = useSettings();
  const { scriptPhraseId, setScriptPhraseId, modelStatus } = useRecognizer();
  const modelHint =
    modelStatus.state === "ready"
      ? `Trained model: ${modelStatus.classes - 1} signs`
      : modelStatus.state === "loading"
        ? "Loading trained model…"
        : modelStatus.state === "idle"
          ? "Trained model loads when you start signing"
          : `Trained model unavailable: ${modelStatus.message}`;

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      onClick={(e) => e.target === ref.current && onClose()}
      aria-labelledby="settings-title"
      className="m-auto w-[min(32rem,calc(100vw-2rem))] rounded-3xl bg-bg p-0 text-ink shadow-2xl"
    >
      <div className="flex items-center justify-between px-6 pt-5 pb-2">
        <h2 id="settings-title" className="text-lg font-medium">
          Settings
        </h2>
        <IconButton label="Close settings" onClick={onClose}>
          <X className="size-5" />
        </IconButton>
      </div>
      <div className="px-6 pb-5">
        <Row title="Read signed messages aloud">
          <Toggle label="Read signed messages aloud" checked={settings.speakAloud} onChange={(v) => update({ speakAloud: v })} />
        </Row>
        <Row title="Show signs as">
          <Segmented
            label="Show signs as"
            value={settings.view}
            onChange={(v) => update({ view: v })}
            options={[
              { value: "avatar", label: "Avatar" },
              { value: "clip", label: "Video" },
            ]}
          />
        </Row>
        <Row title="Signing speed">
          <Segmented
            label="Signing speed"
            value={String(settings.rate) as "0.75" | "1" | "1.25"}
            onChange={(v) => update({ rate: Number(v) })}
            options={[
              { value: "0.75", label: "Slow" },
              { value: "1", label: "Normal" },
              { value: "1.25", label: "Fast" },
            ]}
          />
        </Row>
        <Row title="Dominant hand">
          <Segmented
            label="Dominant hand"
            value={settings.dominantHand}
            onChange={(v) => update({ dominantHand: v })}
            options={[
              { value: "right", label: "Right" },
              { value: "left", label: "Left" },
            ]}
          />
        </Row>
        <Row title="Recogniser" hint={settings.engine === "script" ? "Demo mode is on" : modelHint}>
          <Segmented
            label="Recogniser"
            value={settings.engine === "taught" ? "taught" : "model"}
            onChange={(v) => update({ engine: v })}
            options={[
              { value: "model", label: "Trained model" },
              { value: "taught", label: "My taught signs" },
            ]}
          />
        </Row>
        <Row title="Demo mode" hint="Stage backup: signing always returns the phrase chosen below, whatever the camera sees.">
          <Toggle label="Demo mode" checked={settings.engine === "script"} onChange={(v) => update({ engine: v ? "script" : "model" })} />
        </Row>
        {settings.engine === "script" && (
          <label className="flex flex-col gap-1.5 pt-1 text-sm">
            <span className="text-muted">Next signed phrase</span>
            <select value={scriptPhraseId} onChange={(e) => setScriptPhraseId(e.target.value)} className="rounded-xl bg-surface px-3 py-2 outline-none">
              {SCRIPTABLE.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.en}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
    </dialog>
  );
}
