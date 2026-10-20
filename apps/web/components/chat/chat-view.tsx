"use client";
import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import type { PlanResult } from "@mudraai/lexicon";
import { useRecognizer } from "@/lib/app/recognizer";
import { useSettings } from "@/lib/app/settings";
import type { PlaybackPlan } from "@/lib/render/playback";
import { speak } from "@/lib/speech";
import { Chip } from "../ui";
import { CameraDock, type SignResult } from "./camera-dock";
import { Composer } from "./composer";
import { HearingMessage, SignerMessage, type Alternative, type ChatMessage } from "./messages";

const SUGGESTIONS = { en: ["Hello, how are you?", "What is your name?", "Shall I help you?", "Where is the bathroom?"], hi: ["नमस्ते", "आपका नाम क्या है?", "क्या मैं आपकी मदद करूँ?", "बाथरूम कहाँ है?"] };
const CONFIRM_BELOW = 0.6;

export function ChatView({ messages, setMessages, onTeach }: { messages: ChatMessage[]; setMessages: Dispatch<SetStateAction<ChatMessage[]>>; onTeach: () => void }) {
  const { settings } = useSettings();
  const { session } = useRecognizer();
  const [busy, setBusy] = useState(false);
  const [signing, setSigning] = useState(false);
  const [activeId, setActiveId] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const lang = settings.lang;

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [messages.length, signing]);

  const say = (text: string) => settings.speakAloud && speak(text, lang === "hi" ? "hi-IN" : "en-IN");

  async function send(text: string) {
    const id = crypto.randomUUID();
    setMessages((m) => [...m, { id, role: "hearing", text, plan: null, note: null }]);
    setActiveId(id);
    setBusy(true);
    try {
      const r = await fetch("/api/translate/text", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text }) });
      const body = (await r.json()) as { result: PlanResult; plan: PlaybackPlan | null; error?: string };
      if (!r.ok) throw new Error(body.error ?? `HTTP ${r.status}`);
      const note =
        body.result.kind === "abstain"
          ? "Couldn’t sign this yet. Try simpler words."
          : body.result.match === "compositional"
            ? "Signed word by word. It may not be natural ISL."
            : null;
      setMessages((m) => m.map((x) => (x.id === id ? { ...x, plan: body.plan, note } : x)));
    } catch (e) {
      setMessages((m) => m.map((x) => (x.id === id ? { ...x, note: `Something went wrong: ${e instanceof Error ? e.message : "unknown error"}` } : x)));
    } finally {
      setBusy(false);
    }
  }

  function onSignResult(r: SignResult) {
    const status = r.path === "abstained" ? "unrecognised" : r.confidence < CONFIRM_BELOW ? "confirm" : "final";
    setMessages((m) => [...m, { id: crypto.randomUUID(), role: "signer", utteranceId: r.utterance_id, textEn: r.text_en, textHi: r.text_hi, status, alternatives: r.alternatives }]);
    if (status === "final") say(lang === "hi" ? r.text_hi : r.text_en);
  }

  function resolveSigner(id: string, alt: Alternative | null) {
    const msg = messages.find((x) => x.id === id);
    if (!msg || msg.role !== "signer") return;
    if (alt) session.send({ type: "correction", utterance_id: msg.utteranceId, chosen_phrase_id: alt.phrase_id });
    const textEn = alt?.text_en ?? msg.textEn, textHi = alt?.text_hi ?? msg.textHi;
    setMessages((m) => m.map((x) => (x.id === id ? { ...msg, textEn, textHi, status: "final" as const, alternatives: [] } : x)));
    say(lang === "hi" ? textHi : textEn);
  }

  const latestHearing = [...messages].reverse().find((m) => m.role === "hearing")?.id ?? null;
  const shownId = activeId ?? latestHearing;
  const empty = messages.length === 0;

  const composer = <Composer lang={lang} busy={busy} signing={signing} onSend={send} onToggleSign={() => setSigning((s) => !s)} />;
  const dock = signing && <CameraDock onResult={onSignResult} onClose={() => setSigning(false)} onTeach={onTeach} />;

  // One stable tree for both layouts: the camera dock must stay mounted when the first message turns the empty
  // screen into a conversation, otherwise React remounts it and the camera restarts mid-signing.
  return (
    <div className="flex h-full flex-col">
      <div className={empty ? "flex flex-1 flex-col items-center justify-end px-4 pb-8" : "flex-1 overflow-y-auto"}>
        {empty ? (
          <>
            <h1 className="text-center text-[28px] font-medium tracking-tight">{lang === "hi" ? "आज आप क्या कहना चाहेंगे?" : "What would you like to say?"}</h1>
            <p className="mt-2 text-center text-muted">
              {lang === "hi" ? "लिखें या बोलें, ISL में देखने के लिए। ISL को टेक्स्ट में बदलने के लिए Sign दबाएँ।" : "Type or speak to see it in ISL. Press Sign to turn ISL into text."}
            </p>
          </>
        ) : (
          <div className="mx-auto flex w-full max-w-3xl flex-col gap-8 px-4 pt-6 pb-10">
            {messages.map((m) =>
              m.role === "hearing" ? (
                <HearingMessage key={m.id} m={m} active={m.id === shownId} view={settings.view} rate={settings.rate} onPlay={() => setActiveId(m.id)} />
              ) : (
                <SignerMessage key={m.id} m={m} lang={lang} onConfirm={() => resolveSigner(m.id, null)} onPick={(a) => resolveSigner(m.id, a)} />
              ),
            )}
            {busy && <div className="ml-1 size-3 animate-pulse rounded-full bg-ink" aria-label="Translating" />}
            <div ref={endRef} />
          </div>
        )}
      </div>
      <div className={empty ? "flex-1 px-4 pb-[12vh]" : "px-4 pb-3"}>
        <div className="mx-auto w-full max-w-3xl">
          {dock}
          {composer}
          {empty ? (
            !signing && (
              <div className="mt-4 flex flex-wrap justify-center gap-2">
                {SUGGESTIONS[lang].map((s) => (
                  <Chip key={s} onClick={() => send(s)}>
                    {s}
                  </Chip>
                ))}
              </div>
            )
          ) : (
            <p className="mt-2 text-center text-xs text-faint">MudraAI can make mistakes. It is an assistive tool, not a replacement for an ISL interpreter.</p>
          )}
        </div>
      </div>
    </div>
  );
}
