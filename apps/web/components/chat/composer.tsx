"use client";
import { useRef, useState, useSyncExternalStore } from "react";
import { ArrowUp, Hand, Mic, Square } from "lucide-react";
import { listen, speechRecognitionSupported } from "@/lib/speech";
import { IconButton } from "../ui";

const noopSubscribe = () => () => {};

/**
 * One pill: type or speak for the hearing person; the main round button is "Sign" when empty
 * (opens the camera) and "Send" once there is text.
 */
export function Composer({ lang, busy, signing, onSend, onToggleSign }: { lang: "en" | "hi"; busy: boolean; signing: boolean; onSend: (text: string) => void; onToggleSign: () => void }) {
  const [text, setText] = useState("");
  const [stopMic, setStopMic] = useState<(() => void) | null>(null);
  const [micError, setMicError] = useState<string | null>(null);
  const ref = useRef<HTMLTextAreaElement>(null);
  const micSupported = useSyncExternalStore(noopSubscribe, speechRecognitionSupported, () => false);

  function send(value = text) {
    const v = value.trim();
    if (!v || busy) return;
    onSend(v);
    setText("");
    if (ref.current) ref.current.style.height = "";
  }

  function toggleMic() {
    if (stopMic) return stopMic();
    setMicError(null);
    const stop = listen(
      lang === "hi" ? "hi-IN" : "en-IN",
      setText,
      (t) => send(t),
      (err) => {
        setStopMic(null);
        if (err && err !== "no-speech" && err !== "aborted") setMicError(`Microphone: ${err}`);
      },
    );
    setStopMic(() => stop);
  }

  const hasText = text.trim().length > 0;
  return (
    <div className="w-full">
      <form
        className="flex items-end gap-1 rounded-[28px] bg-surface py-2 pr-2 pl-5 shadow-[0_0_0_1px_var(--line)]"
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
      >
        <label htmlFor="composer" className="sr-only">
          Message
        </label>
        <textarea
          id="composer"
          ref={ref}
          rows={1}
          value={text}
          maxLength={500}
          placeholder={stopMic ? "Listening…" : lang === "hi" ? "कुछ लिखिए या बोलिए" : "Type or speak a message"}
          onChange={(e) => {
            setText(e.target.value);
            e.target.style.height = "";
            e.target.style.height = `${Math.min(e.target.scrollHeight, 200)}px`;
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              send();
            }
          }}
          className="max-h-[200px] min-h-10 flex-1 resize-none bg-transparent py-2 leading-6 outline-none placeholder:text-faint"
        />
        {micSupported && (
          <IconButton label={stopMic ? "Stop listening" : "Speak"} onClick={toggleMic} variant={stopMic ? "danger" : "ghost"} aria-pressed={!!stopMic}>
            {stopMic ? <Square className="size-3.5 fill-current" /> : <Mic className="size-5" />}
          </IconButton>
        )}
        {hasText ? (
          <IconButton label="Send" variant="solid" size="lg" type="submit" disabled={busy}>
            <ArrowUp className="size-5" />
          </IconButton>
        ) : (
          // Labelled, not icon-only: signing is one of the two main ways to talk, so it must be obvious.
          <button
            type="button"
            onClick={onToggleSign}
            aria-pressed={signing}
            className="flex h-10 shrink-0 cursor-pointer items-center gap-2 rounded-full bg-solid px-4 font-medium text-solid-ink transition hover:opacity-85"
          >
            {signing ? <Square className="size-3.5 fill-current" /> : <Hand className="size-5" />}
            {signing ? "Stop" : "Sign"}
          </button>
        )}
      </form>
      {micError && <p className="mt-2 px-4 text-sm text-bad">{micError}</p>}
    </div>
  );
}
