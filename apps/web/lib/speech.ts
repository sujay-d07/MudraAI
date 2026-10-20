// Browser speech for the prototype. TTS: Web Speech synthesis. ASR: Web Speech recognition as a stand-in
// for Whisper small in services/ml (ARCHITECTURE.md §5.2); both sit behind these two functions.

export function speak(text: string, lang: "hi-IN" | "en-IN"): void {
  if (typeof window === "undefined" || !("speechSynthesis" in window) || !text) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang;
  const voice = speechSynthesis.getVoices().find((v) => v.lang === lang);
  if (voice) u.voice = voice;
  speechSynthesis.speak(u);
}

interface RecognitionLike {
  lang: string;
  interimResults: boolean;
  onresult: ((e: { results: ArrayLike<ArrayLike<{ transcript: string }> & { isFinal: boolean }> }) => void) | null;
  onend: (() => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  start(): void;
  stop(): void;
}

export function speechRecognitionSupported(): boolean {
  return typeof window !== "undefined" && ("SpeechRecognition" in window || "webkitSpeechRecognition" in window);
}

/** Push-to-talk: returns a stop function. onText receives interim text; onFinal the final transcript. */
export function listen(lang: "hi-IN" | "en-IN", onText: (t: string) => void, onFinal: (t: string) => void, onEnd: (error?: string) => void): () => void {
  const w = window as unknown as Record<string, new () => RecognitionLike>;
  const Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
  if (!Ctor) {
    onEnd("Speech recognition is not supported in this browser");
    return () => {};
  }
  const rec = new Ctor();
  rec.lang = lang;
  rec.interimResults = true;
  rec.onresult = (e) => {
    const results = Array.from(e.results);
    const text = results.map((r) => r[0]?.transcript ?? "").join("");
    onText(text);
    if (results.at(-1)?.isFinal) onFinal(text);
  };
  rec.onerror = (e) => onEnd(e.error);
  rec.onend = () => onEnd();
  rec.start();
  return () => rec.stop();
}
