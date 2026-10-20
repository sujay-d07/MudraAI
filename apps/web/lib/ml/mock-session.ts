// In-browser stand-in for the ML service session actor (M0: "mock ML service returning canned results").
// It consumes real encoded frames, so capture, segmentation and the protocol are exercised end to end,
// but the signs it "recognises" are whatever the operator queued. The UI labels this clearly.
import { FEATURE_SPEC_VERSION, LAYOUT } from "@mudraai/feature-spec";
import { lexicon, translateSigns } from "@mudraai/lexicon";
import type { ClientMessage, MlSession, ServerMessage, TargetLang } from "./protocol";

export const MOCK_MODEL_VERSION = "mock-0.1.0";
/** Active (hands-visible) frames per revealed sign, so partials appear at a believable pace. */
const FRAMES_PER_SIGN = 12;

export class MockMlSession implements MlSession {
  private listeners = new Set<(m: ServerMessage) => void>();
  private queue: { sign_id: string; confidence: number }[] = [];
  private activeFrames = 0;
  // Created lazily: constructors run during server prerender, where random values are not allowed.
  private utteranceIdValue = "";
  private get utteranceId(): string {
    return (this.utteranceIdValue ||= newId());
  }
  private lastSeq = -1;
  private target: TargetLang = "en";

  /** Operator control: the sign sequence the mock will "recognise" in the next utterance. */
  setScript(signs: { sign_id: string; confidence: number }[]): void {
    this.queue = signs;
  }

  send(msg: ClientMessage): void {
    switch (msg.type) {
      case "session.start":
        this.target = msg.target_lang;
        if (msg.feature_spec !== FEATURE_SPEC_VERSION) return this.emit({ type: "warning", code: "spec_mismatch", detail: `${msg.feature_spec} != ${FEATURE_SPEC_VERSION}` });
        return this.emit({ type: "session.ready", model_version: MOCK_MODEL_VERSION, feature_spec: FEATURE_SPEC_VERSION, max_fps: 25 });
      case "frames": {
        if (msg.seq <= this.lastSeq) return; // duplicate chunk
        this.lastSeq = msg.seq;
        for (let f = 0; f < msg.n; f++) {
          const base = f * msg.dim;
          if (msg.mask[base + LAYOUT.left_hand[0]] || msg.mask[base + LAYOUT.right_hand[0]]) this.activeFrames++;
        }
        const shown = Math.min(this.queue.length, Math.floor(this.activeFrames / FRAMES_PER_SIGN));
        if (shown > 0) {
          this.emit({
            type: "hypothesis",
            utterance_id: this.utteranceId,
            status: "partial",
            tokens: this.queue.slice(0, shown).map((s) => ({ sign_id: s.sign_id, gloss: lexicon.byId.get(s.sign_id)?.gloss ?? "?", conf: s.confidence })),
            stable_prefix_len: Math.max(0, shown - 1),
          });
        }
        return;
      }
      case "utterance.end": {
        if (this.activeFrames < FRAMES_PER_SIGN) {
          this.emit({ type: "warning", code: "no_hands", detail: "No signing detected in this utterance" });
        } else if (!this.queue.length) {
          this.emit({ type: "warning", code: "out_of_vocab", detail: "Mock recogniser has nothing queued" });
        }
        const t = translateSigns(this.activeFrames >= FRAMES_PER_SIGN ? this.queue : [], [], MOCK_MODEL_VERSION, FEATURE_SPEC_VERSION);
        this.emit({
          type: "result",
          utterance_id: this.utteranceId,
          status: "final",
          isl_ir: t.ir,
          text: this.target === "hi" ? t.text_hi : t.text_en,
          text_en: t.text_en,
          text_hi: t.text_hi,
          alternatives: t.alternatives,
          path: t.path,
          confidence: t.confidence,
          verified: t.verified,
          gif: t.gif,
        });
        return this.resetUtterance();
      }
      case "utterance.cancel":
        return this.resetUtterance();
      case "sign.end":
      case "correction":
      case "ping":
        return;
    }
  }

  onMessage(cb: (m: ServerMessage) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  close(): void {
    this.listeners.clear();
  }

  private resetUtterance() {
    this.activeFrames = 0;
    this.utteranceIdValue = "";
  }

  private emit(m: ServerMessage) {
    // Async like a real socket, so UI state updates never run inside the sender's call stack.
    queueMicrotask(() => this.listeners.forEach((cb) => cb(m)));
  }
}

const newId = () => "utt_" + crypto.randomUUID();
