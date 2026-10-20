"use client";
import { Hand, Play, Volume2 } from "lucide-react";
import type { PlaybackPlan } from "@/lib/render/playback";
import { speak } from "@/lib/speech";
import { SignPlayer } from "../sign-player";
import { Chip, IconButton } from "../ui";

export interface Alternative { phrase_id: string; text_en: string; text_hi: string }

export type ChatMessage =
  | {
      id: string;
      role: "hearing";
      text: string;
      plan: PlaybackPlan | null;
      /** Shown only when the user should know something: word-by-word fallback, or could not translate. */
      note: string | null;
    }
  | {
      id: string;
      role: "signer";
      utteranceId: string;
      textEn: string;
      textHi: string;
      /** confirm = low confidence, waiting for the signer; unrecognised = nothing usable was recognised. */
      status: "final" | "confirm" | "unrecognised";
      alternatives: Alternative[];
    };

export function HearingMessage({ m, active, view, rate, onPlay }: { m: Extract<ChatMessage, { role: "hearing" }>; active: boolean; view: "avatar" | "clip"; rate: number; onPlay: () => void }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="ml-auto max-w-[80%] rounded-3xl bg-surface px-5 py-2.5 whitespace-pre-wrap">{m.text}</div>
      {m.plan &&
        (active ? (
          <div className="w-full max-w-md">
            <SignPlayer plan={m.plan} rate={rate} mode={view} />
          </div>
        ) : (
          <button type="button" onClick={onPlay} className="flex w-fit cursor-pointer items-center gap-2 rounded-full px-1 text-sm text-muted hover:text-ink">
            <Play className="size-4" /> Show in ISL
          </button>
        ))}
      {m.note && <p className="text-sm text-faint">{m.note}</p>}
    </div>
  );
}

export function SignerMessage({
  m,
  lang,
  onConfirm,
  onPick,
}: {
  m: Extract<ChatMessage, { role: "signer" }>;
  lang: "en" | "hi";
  onConfirm: () => void;
  onPick: (alt: Alternative) => void;
}) {
  const main = lang === "hi" ? m.textHi : m.textEn;
  const other = lang === "hi" ? m.textEn : m.textHi;
  const pick = (a: { text_en: string; text_hi: string }) => (lang === "hi" ? a.text_hi : a.text_en);

  return (
    <div className="flex gap-3">
      <div className="grid size-8 shrink-0 place-items-center rounded-full border border-line text-muted" aria-hidden>
        <Hand className="size-4" />
      </div>
      <div className="flex min-w-0 flex-1 flex-col gap-2 pt-0.5">
        {m.status === "unrecognised" ? (
          <p className="text-muted">Didn’t catch that. Please sign again.</p>
        ) : (
          <div className="group">
            <p className="text-lg leading-snug">{main}</p>
            {other && other !== main && <p className="text-sm text-faint">{other}</p>}
            {m.status === "final" && (
              <IconButton label="Read aloud" size="sm" className="-ml-1.5 opacity-60 group-hover:opacity-100" onClick={() => speak(main, lang === "hi" ? "hi-IN" : "en-IN")}>
                <Volume2 className="size-4" />
              </IconButton>
            )}
          </div>
        )}
        {m.status !== "final" && (
          <div className="flex flex-wrap items-center gap-2">
            {m.status === "confirm" && (
              <button type="button" onClick={onConfirm} className="cursor-pointer rounded-full bg-solid px-3 py-1.5 text-sm font-medium text-solid-ink hover:opacity-85">
                Yes, that’s right
              </button>
            )}
            {m.alternatives.length > 0 && <span className="text-sm text-faint">{m.status === "confirm" ? "or" : "Did you mean"}</span>}
            {m.alternatives.map((a) => (
              <Chip key={a.phrase_id} onClick={() => onPick(a)}>
                {pick(a)}
              </Chip>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
