"use client";
// Inline camera for signing, shown above the composer (like a voice mode). Only landmarks leave the camera.
import { useEffect, useState } from "react";
import { Check, X } from "lucide-react";
import { useRecognizer } from "@/lib/app/recognizer";
import { useSettings } from "@/lib/app/settings";
import { useIslSession } from "@/lib/capture/use-isl-session";
import type { HypothesisToken, ServerMessage } from "@/lib/ml/protocol";
import { IconButton } from "../ui";

export type SignResult = Extract<ServerMessage, { type: "result" }>;

export function CameraDock({ onResult, onClose, onTeach }: { onResult: (r: SignResult) => void; onClose: () => void; onTeach: () => void }) {
  const { settings } = useSettings();
  const { session, taughtSignCount, modelStatus } = useRecognizer();
  const [partial, setPartial] = useState<HypothesisToken[]>([]);
  const [note, setNote] = useState<string | null>(null);

  const { videoRef, overlayRef, camStatus, camError, signing, stats, startCamera, endUtterance, simulateSigning } = useIslSession({
    session,
    targetLang: settings.lang,
    dominantHand: settings.dominantHand,
    onMessage: (m) => {
      if (m.type === "hypothesis") {
        setPartial(m.tokens);
        setNote(null);
      } else if (m.type === "warning") setNote(m.detail ?? m.code);
      else if (m.type === "result") {
        setPartial([]);
        onResult(m);
      }
    },
  });

  useEffect(() => {
    if (camStatus === "off") void startCamera();
    // Start once when the dock opens; the hook stops the camera on unmount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const needsTeaching = settings.engine === "taught" && taughtSignCount === 0;
  const modelProblem = settings.engine === "model" && modelStatus.state !== "ready" ? (modelStatus.state === "loading" || modelStatus.state === "idle" ? "Loading the trained model…" : `Trained model unavailable: ${modelStatus.message}. Switch recogniser in Settings.`) : null;
  const status =
    camStatus === "loading"
      ? "Starting camera…"
      : camStatus === "error"
        ? `Camera unavailable: ${camError}`
        : modelProblem
          ? modelProblem
        : needsTeaching
          ? null
          : signing
            ? "Signing…"
            : partial.length
              ? "Next word, or lower your hands to finish"
              : "Sign when ready. Pause briefly between words.";

  return (
    <div className="mx-auto mb-3 w-full max-w-3xl overflow-hidden rounded-3xl bg-surface">
      <div className="relative aspect-video max-h-[42vh] w-full bg-stage">
        <video ref={videoRef} playsInline muted className="absolute inset-0 h-full w-full -scale-x-100 object-cover" />
        <canvas ref={overlayRef} className="absolute inset-0 h-full w-full -scale-x-100 object-cover opacity-70" aria-hidden />
        {camStatus !== "on" && (
          <div className="absolute inset-0 grid place-items-center p-6 text-center text-sm text-white/70">
            {camStatus === "error" ? `Camera unavailable: ${camError}` : "Starting camera…"}
          </div>
        )}
        <div className="absolute top-3 right-3 flex gap-2">
          <IconButton label="Close camera" onClick={onClose} className="bg-black/40 text-white hover:bg-black/60 hover:text-white">
            <X className="size-4.5" />
          </IconButton>
        </div>
        {camStatus === "on" && (
          <span className={`absolute top-4 left-4 size-2.5 rounded-full ${stats.handsVisible ? "bg-ok" : "bg-white/40"}`} title={stats.handsVisible ? "Hands visible" : "No hands in view"} />
        )}
        {partial.length > 0 && (
          <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/70 to-transparent px-5 pt-10 pb-4 text-xl font-semibold tracking-wide text-white" aria-live="polite">
            {partial.map((t) => t.gloss).join(" ")}
          </div>
        )}
      </div>
      <div className="flex items-center gap-3 px-4 py-2.5">
        <p className="min-w-0 flex-1 truncate text-sm text-muted" aria-live="polite">
          {needsTeaching ? (
            <>
              No signs taught yet.{" "}
              <button type="button" onClick={onTeach} className="cursor-pointer text-ink underline underline-offset-2">
                Teach a few signs
              </button>{" "}
              first.
            </>
          ) : (
            (note ?? status)
          )}
        </p>
        <IconButton
          label="Done signing"
          variant="solid"
          // Demo mode must work on stage even if the camera fails: Done then simulates a signed utterance.
          onClick={() => (camStatus === "on" ? endUtterance() : simulateSigning())}
          disabled={camStatus !== "on" && settings.engine !== "script"}
        >
          <Check className="size-4.5" />
        </IconButton>
      </div>
    </div>
  );
}
