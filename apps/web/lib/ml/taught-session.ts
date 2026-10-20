// In-browser recogniser session backed by the user's taught examples (few-shot DTW, lib/recognition).
// Same MlSession contract as the future WebSocket client: frames in, hypotheses/results out.
import { FEATURE_SPEC_VERSION } from "@mudraai/feature-spec";
import { lexicon, translateSigns, type RecognisedSign } from "@mudraai/lexicon";
import { classify, hasHands, MIN_SIGN_FRAMES, rejectThreshold, resample, toMatchFrame, type Candidate, type Template } from "@/lib/recognition/matcher";
import type { ClientMessage, HypothesisToken, MlSession, ServerMessage, TargetLang } from "./protocol";

export const TAUGHT_MODEL_VERSION = "fewshot-dtw-0.1";
/** Below this, a sign is reported as not recognised instead of being added to the sentence. */
export const SIGN_MIN_CONFIDENCE = 0.3;
const MAX_SIGN_FRAMES = 150; // 6 s at 25 fps

export interface RecordingResult { ok: boolean; sign_id: string; seq?: Float32Array; reason?: string }

export class TaughtSession implements MlSession {
  private listeners = new Set<(m: ServerMessage) => void>();
  private templates: Template[] = [];
  private threshold = 1.2;
  private segment: Float32Array[] = [];
  private sentence: (RecognisedSign & { gloss: string; alternatives: Candidate[] })[] = [];
  private recording: { sign_id: string; done: (r: RecordingResult) => void } | null = null;
  private target: TargetLang = "en";
  // Created lazily: constructors run during server prerender, where random values are not allowed.
  private utteranceIdValue = "";
  private get utteranceId(): string {
    return (this.utteranceIdValue ||= newId());
  }

  setTemplates(templates: Template[]): void {
    this.templates = templates;
    this.threshold = rejectThreshold(templates);
  }

  /** The next completed sign becomes a template for `sign_id` instead of being recognised. */
  record(sign_id: string, done: (r: RecordingResult) => void): void {
    this.recording = { sign_id, done };
    this.segment = [];
  }

  cancelRecording(): void {
    this.recording = null;
  }

  send(msg: ClientMessage): void {
    switch (msg.type) {
      case "session.start":
        this.target = msg.target_lang;
        return this.emit({ type: "session.ready", model_version: TAUGHT_MODEL_VERSION, feature_spec: FEATURE_SPEC_VERSION, max_fps: 25 });
      case "frames":
        for (let f = 0; f < msg.n; f++) {
          const mf = toMatchFrame(msg.data, msg.mask, f * msg.dim);
          if (hasHands(mf) && this.segment.length < MAX_SIGN_FRAMES) this.segment.push(mf);
        }
        return;
      case "sign.end":
        return this.endSign();
      case "utterance.end": {
        this.endSign();
        if (!this.sentence.length) return; // nothing recognised (or a teaching take): no result to show
        const t = translateSigns(this.sentence, [], TAUGHT_MODEL_VERSION, FEATURE_SPEC_VERSION);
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
      case "correction":
      case "ping":
        return;
    }
  }

  private endSign() {
    const frames = this.segment;
    this.segment = [];
    if (this.recording) {
      const { sign_id, done } = this.recording;
      if (frames.length < MIN_SIGN_FRAMES) return done({ ok: false, sign_id, reason: "Too short: sign a little slower, then lower your hands" });
      this.recording = null;
      return done({ ok: true, sign_id, seq: resample(frames) });
    }
    if (frames.length < MIN_SIGN_FRAMES) return;
    if (!this.templates.length) return this.emit({ type: "warning", code: "out_of_vocab", detail: "No signs taught yet. Open “Teach signs” and record a few takes first." });

    const ranked = classify(resample(frames), this.templates, this.threshold);
    const top = ranked[0];
    if (!top || top.confidence < SIGN_MIN_CONFIDENCE) {
      const guess = top ? ` (closest: ${gloss(top.sign_id)})` : "";
      return this.emit({ type: "warning", code: "low_confidence", detail: `Sign not recognised${guess}. Try again.` });
    }
    this.sentence.push({ sign_id: top.sign_id, confidence: top.confidence, gloss: gloss(top.sign_id), alternatives: ranked.slice(1) });
    const tokens: HypothesisToken[] = this.sentence.map((s) => ({
      sign_id: s.sign_id,
      gloss: s.gloss,
      conf: s.confidence,
      alternatives: s.alternatives.map((a) => ({ sign_id: a.sign_id, gloss: gloss(a.sign_id), conf: a.confidence })),
    }));
    this.emit({ type: "hypothesis", utterance_id: this.utteranceId, status: "partial", tokens, stable_prefix_len: tokens.length });
  }

  onMessage(cb: (m: ServerMessage) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  close(): void {
    this.listeners.clear();
  }

  private resetUtterance() {
    this.sentence = [];
    this.segment = [];
    this.utteranceIdValue = "";
  }

  private emit(m: ServerMessage) {
    queueMicrotask(() => this.listeners.forEach((cb) => cb(m)));
  }
}

const gloss = (id: string) => lexicon.byId.get(id)?.gloss ?? id;
const newId = () => "utt_" + crypto.randomUUID();
