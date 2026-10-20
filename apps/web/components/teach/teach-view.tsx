"use client";
// Teach the few-shot recogniser: pick a sign, record a few takes with the camera.
import { useMemo, useRef, useState } from "react";
import { Check, Download, Trash, Upload } from "lucide-react";
import { lexicon } from "@mudraai/lexicon";
import { useRecognizer } from "@/lib/app/recognizer";
import { useSettings } from "@/lib/app/settings";
import { useIslSession } from "@/lib/capture/use-isl-session";
import { Button, IconButton } from "../ui";

const TARGET = 5;
const READY = 3;

// Signs used by the most phrases first: teaching these unlocks the most sentences.
const USE = new Map<string, number>();
for (const p of lexicon.phrases) for (const id of p.sign_ids) USE.set(id, (USE.get(id) ?? 0) + 1);
const SIGNS = [...lexicon.signs].sort((a, b) => a.tier - b.tier || (USE.get(b.id) ?? 0) - (USE.get(a.id) ?? 0));

export function TeachView() {
  const { settings } = useSettings();
  const rec = useRecognizer();
  const [selected, setSelected] = useState(SIGNS[0]!.id);
  const [armed, setArmed] = useState<{ sign_id: string; left: number } | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  // Teaching always uses the taught session, whatever recogniser the chat is set to.
  const { videoRef, overlayRef, camStatus, camError, stats, startCamera } = useIslSession({ session: rec.taught, targetLang: settings.lang, dominantHand: settings.dominantHand, onMessage: () => {} });

  const counts = useMemo(() => {
    const m = new Map<string, number>();
    for (const t of rec.templates) m.set(t.sign_id, (m.get(t.sign_id) ?? 0) + 1);
    return m;
  }, [rec.templates]);
  const ready = [...counts.values()].filter((n) => n >= READY).length;
  const phrasesReady = lexicon.phrases.filter((p) => !p.slots.length && p.sign_ids.every((id) => (counts.get(id) ?? 0) >= READY)).length;
  const sel = lexicon.byId.get(selected)!;
  const n = counts.get(selected) ?? 0;

  function arm(sign_id: string, left: number) {
    setArmed({ sign_id, left });
    rec.record(sign_id, (r, saved) => {
      if (!saved) return setMsg(r.reason ?? "Take not saved. Try again.");
      setMsg(null);
      if (left > 1) arm(sign_id, left - 1);
      else setArmed(null);
    });
  }
  function stop() {
    rec.cancelRecording();
    setArmed(null);
  }

  function download() {
    const url = URL.createObjectURL(new Blob([rec.exportJson()], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `mudraai-signs-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex w-full max-w-3xl flex-col gap-6 px-4 py-8">
        <header>
          <h1 className="text-2xl font-medium tracking-tight">Teach signs</h1>
          <p className="mt-1 text-muted">
            Record {READY}–{TARGET} takes of each sign. MudraAI then recognises your signing. Takes stay on this device.
          </p>
        </header>

        <div className="relative aspect-video overflow-hidden rounded-3xl bg-stage">
          <video ref={videoRef} playsInline muted className="absolute inset-0 h-full w-full -scale-x-100 object-cover" />
          <canvas ref={overlayRef} className="absolute inset-0 h-full w-full -scale-x-100 object-cover opacity-70" aria-hidden />
          {camStatus !== "on" && (
            <div className="absolute inset-0 grid place-items-center p-6 text-center">
              {camStatus === "loading" ? (
                <p className="text-sm text-white/70">Starting camera…</p>
              ) : (
                <div className="flex flex-col items-center gap-3">
                  {camStatus === "error" && <p className="text-sm text-white/70">Camera unavailable: {camError}</p>}
                  <button type="button" onClick={startCamera} className="cursor-pointer rounded-full bg-white px-5 py-2.5 font-medium text-black hover:opacity-90">
                    Start camera
                  </button>
                </div>
              )}
            </div>
          )}
          {armed && camStatus === "on" && (
            <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/75 to-transparent px-6 pt-12 pb-5 text-center text-white" aria-live="assertive">
              <div className="text-3xl font-semibold tracking-wide">{lexicon.byId.get(armed.sign_id)?.gloss}</div>
              <div className="text-sm text-white/80">Sign it once, then lower your hands · {armed.left} to go</div>
            </div>
          )}
          {camStatus === "on" && <span className={`absolute top-4 left-4 size-2.5 rounded-full ${stats.handsVisible ? "bg-ok" : "bg-white/40"}`} title={stats.handsVisible ? "Hands visible" : "No hands in view"} />}
        </div>

        <div className="flex flex-wrap items-center gap-4 rounded-3xl bg-surface px-5 py-4">
          <div className="min-w-0 flex-1">
            <div className="text-xl font-semibold">{sel.gloss}</div>
            <div className="text-sm text-muted">
              {sel.en} · {sel.hi}
            </div>
          </div>
          <div className="flex gap-1.5" aria-label={`${n} of ${TARGET} takes`}>
            {Array.from({ length: TARGET }, (_, i) => (
              <span key={i} className={`size-2.5 rounded-full ${i < n ? "bg-ink" : "bg-line"}`} />
            ))}
          </div>
          {armed ? (
            <Button variant="outline" onClick={stop}>
              Stop
            </Button>
          ) : (
            <Button variant="solid" disabled={camStatus !== "on"} onClick={() => arm(selected, Math.max(1, Math.min(3, TARGET - n)))} title={camStatus !== "on" ? "Start the camera first" : undefined}>
              Record {Math.max(1, Math.min(3, TARGET - n)) > 1 ? `${Math.max(1, Math.min(3, TARGET - n))} takes` : "a take"}
            </Button>
          )}
          {n > 0 && !armed && (
            <IconButton label={`Delete takes of ${sel.gloss}`} onClick={async () => setMsg(`Deleted ${await rec.deleteSign(selected)} take(s).`)}>
              <Trash className="size-4" />
            </IconButton>
          )}
        </div>
        {(msg || rec.storageError) && <p className="-mt-3 px-2 text-sm text-muted">{msg ?? rec.storageError}</p>}

        <section className="flex flex-col gap-3">
          <div className="flex items-baseline justify-between gap-2">
            <h2 className="text-sm font-medium text-muted">Signs</h2>
            <span className="text-sm text-faint">
              {ready} ready · {phrasesReady} phrases signable
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {SIGNS.map((s) => {
              const c = counts.get(s.id) ?? 0;
              return (
                <button
                  key={s.id}
                  type="button"
                  aria-pressed={selected === s.id}
                  onClick={() => setSelected(s.id)}
                  disabled={!!armed}
                  className={`inline-flex cursor-pointer items-center gap-1 rounded-full px-3 py-1.5 text-sm transition disabled:cursor-not-allowed ${selected === s.id ? "bg-solid text-solid-ink" : "text-muted hover:bg-hover hover:text-ink"} ${c >= READY && selected !== s.id ? "text-ink" : ""}`}
                >
                  {c >= READY && <Check className="size-3.5" />}
                  {s.gloss}
                  {c > 0 && c < READY && <span className="text-xs opacity-70">{c}</span>}
                </button>
              );
            })}
          </div>
        </section>

        <div className="flex gap-2 border-t border-line pt-4">
          <Button onClick={download} disabled={!rec.templates.length}>
            <Download className="size-4" /> Export
          </Button>
          <Button onClick={() => fileRef.current?.click()}>
            <Upload className="size-4" /> Import
          </Button>
          <input
            ref={fileRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={async (e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (!f) return;
              try {
                setMsg(`Imported ${await rec.importJson(await f.text())} take(s).`);
              } catch (err) {
                setMsg(err instanceof Error ? err.message : "Import failed");
              }
            }}
          />
        </div>
      </div>
    </div>
  );
}
