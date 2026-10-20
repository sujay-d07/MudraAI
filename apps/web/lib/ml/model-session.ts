// Trained recogniser (ml/train → model.onnx) running in the browser with onnxruntime-web.
// Same MlSession contract as the taught session: frames in; one classification per sign; sentence → phrase bank.
import { FEATURE_SPEC_VERSION, featureSpec, LAYOUT } from "@mudraai/feature-spec";
import { lexicon, translateSigns, type RecognisedSign } from "@mudraai/lexicon";
import { buildModelInput, MODEL_INPUT_DIM, softmax, toFixedRate, type TimedFrame } from "@/lib/recognition/model-input";
import type { ClientMessage, HypothesisToken, MlSession, ServerMessage, TargetLang } from "./protocol";

export const MODEL_BASE = "/models";
const ORT_VERSION = "1.30.0"; // must match apps/web/package.json; wasm binaries load from the CDN
/** A sign is accepted only above this probability and when it is not the "other" class. */
export const SIGN_MIN_PROB = 0.45;
const MIN_FRAMES = 6;
const MAX_SIGN_FRAMES = 150;
const OTHER = "__other__";
import { DEBUG } from "@/lib/debug";

interface Labels {
  feature_spec: string;
  input: { dim: number; max_frames: number };
  classes: { index: number; sign_id: string; gloss: string }[];
}

type OrtModule = typeof import("onnxruntime-web");
type Ort = { ort: OrtModule; session: import("onnxruntime-web").InferenceSession; labels: Labels };

export type ModelStatus = { state: "idle" } | { state: "loading" } | { state: "ready"; classes: number } | { state: "error"; message: string };

async function load(): Promise<Ort> {
  const res = await fetch(`${MODEL_BASE}/labels.json`);
  if (!res.ok) throw new Error(`labels.json not found in public${MODEL_BASE} (HTTP ${res.status})`);
  const labels = (await res.json()) as Labels;
  if (labels.feature_spec !== FEATURE_SPEC_VERSION) throw new Error(`model was trained on ${labels.feature_spec}, app uses ${FEATURE_SPEC_VERSION}`);
  if (labels.input.dim !== MODEL_INPUT_DIM) throw new Error(`model expects ${labels.input.dim} inputs, app builds ${MODEL_INPUT_DIM}`);
  const ort = await import("onnxruntime-web");
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  ort.env.wasm.numThreads = 1; // multi-threading needs cross-origin isolation; one thread is ~5 ms per sign anyway
  const session = await ort.InferenceSession.create(`${MODEL_BASE}/model.onnx`, { executionProviders: ["wasm"] });
  return { ort, session, labels };
}

export class ModelSession implements MlSession {
  private listeners = new Set<(m: ServerMessage) => void>();
  private modelPromise: Promise<Ort> | null = null;
  private segment: TimedFrame[] = [];
  private lead: TimedFrame[] = []; // last no-hand frames before a sign starts (training keeps a 2-frame margin)
  private sentence: (RecognisedSign & { gloss: string; alternatives: { sign_id: string; gloss: string; conf: number }[] })[] = [];
  private queue: Promise<void> = Promise.resolve(); // inference is async; keeps signs in order
  private target: TargetLang = "en";
  private utteranceIdValue = ""; // lazy: constructors run during server prerender, where random values are not allowed
  private status: ModelStatus = { state: "idle" };
  private statusListeners = new Set<() => void>();

  /** Loads on first use (~20 MB with the runtime), so pages that never sign don't pay for it. */
  private get model(): Promise<Ort> {
    if (!this.modelPromise) {
      this.setStatus({ state: "loading" });
      this.modelPromise = load();
      this.modelPromise.then(
        (m) => this.setStatus({ state: "ready", classes: m.labels.classes.length }),
        (e) => this.setStatus({ state: "error", message: e instanceof Error ? e.message : String(e) }),
      );
    }
    return this.modelPromise;
  }

  private setStatus(s: ModelStatus) {
    this.status = s;
    this.statusListeners.forEach((cb) => cb());
  }

  /** For React's useSyncExternalStore: stable functions, and getStatus returns the same object until it changes. */
  subscribeStatus = (cb: () => void): (() => void) => {
    this.statusListeners.add(cb);
    return () => this.statusListeners.delete(cb);
  };
  getStatus = (): ModelStatus => this.status;

  private get utteranceId(): string {
    return (this.utteranceIdValue ||= "utt_" + crypto.randomUUID());
  }

  send(msg: ClientMessage): void {
    switch (msg.type) {
      case "session.start":
        this.target = msg.target_lang;
        return void this.model.then((m) => this.emit({ type: "session.ready", model_version: `onnx:${m.labels.classes.length}c`, feature_spec: FEATURE_SPEC_VERSION, max_fps: 25 }), () => {});
      case "frames": {
        const [l] = LAYOUT.left_hand, [r] = LAYOUT.right_hand;
        for (let f = 0; f < msg.n; f++) {
          const o = f * msg.dim;
          const frame = { values: msg.data.slice(o, o + msg.dim), mask: msg.mask.slice(o, o + msg.dim), t: msg.t_ms[f] ?? msg.t0_ms + f * (1000 / featureSpec.target_fps) };
          const hands = frame.mask[l] || frame.mask[r];
          // Keep every frame from the first hand frame on (including brief drop-outs), plus up to 2 frames before it,
          // so trimToHands() at sign end produces exactly the window training used.
          if (this.segment.length) {
            if (this.segment.length < MAX_SIGN_FRAMES) this.segment.push(frame);
          } else if (hands) {
            this.segment = [...this.lead, frame];
          } else {
            this.lead = [...this.lead, frame].slice(-2);
          }
        }
        return;
      }
      case "sign.end":
        return this.endSign();
      case "utterance.end":
        this.endSign();
        this.queue = this.queue.then(() => this.finishUtterance());
        return;
      case "utterance.cancel":
        this.sentence = [];
        this.segment = [];
        this.utteranceIdValue = "";
        return;
      case "correction":
      case "ping":
        return;
    }
  }

  private endSign() {
    const frames = this.segment;
    this.segment = [];
    this.lead = [];
    if (frames.length < MIN_FRAMES) return;
    this.queue = this.queue.then(() => this.classify(frames)).catch((e) => this.emit({ type: "error", code: `inference: ${e instanceof Error ? e.message : e}`, retryable: true }));
  }

  private async classify(frames: TimedFrame[]) {
    let m: Ort;
    try {
      m = await this.model;
    } catch {
      return this.emit({ type: "warning", code: "spec_mismatch", detail: this.status.state === "error" ? `Trained model unavailable: ${this.status.message}` : "Trained model unavailable" });
    }
    const { x, frames: T } = buildModelInput(toFixedRate(frames, featureSpec.target_fps), m.labels.input.max_frames);
    const out = await m.session.run({
      x: new m.ort.Tensor("float32", x, [1, T, MODEL_INPUT_DIM]),
      valid: new m.ort.Tensor("bool", new Uint8Array(T).fill(1), [1, T]),
    });
    const probs = softmax(out.logits!.data as Float32Array);
    const ranked = probs.map((p, i) => ({ p, c: m.labels.classes[i]! })).sort((a, b) => b.p - a.p);
    if (DEBUG) {
      // ?debug: log every sign's top-3 and keep the raw model input for inspection (window.__mudraLastInput).
      console.info(`[mudra] sign ${frames.length}→${T} frames:`, ranked.slice(0, 3).map((r) => `${r.c.gloss} ${(r.p * 100).toFixed(0)}%`).join(", "));
      (window as unknown as { __mudraLastInput: unknown }).__mudraLastInput = { T, x: Array.from(x), top: ranked.slice(0, 3).map((r) => [r.c.sign_id, r.p]) };
    }
    const top = ranked[0]!;
    const signs = ranked.filter((r) => r.c.sign_id !== OTHER);
    if (top.c.sign_id === OTHER || top.p < SIGN_MIN_PROB) {
      const guess = signs[0] ? ` (closest: ${signs[0].c.gloss} ${Math.round(signs[0].p * 100)}%)` : "";
      return this.emit({ type: "warning", code: "low_confidence", detail: `Sign not recognised${guess}. Try again.` });
    }
    this.sentence.push({
      sign_id: top.c.sign_id,
      confidence: top.p,
      gloss: lexicon.byId.get(top.c.sign_id)?.gloss ?? top.c.gloss,
      alternatives: signs.slice(1, 3).map((r) => ({ sign_id: r.c.sign_id, gloss: r.c.gloss, conf: r.p })),
    });
    const tokens: HypothesisToken[] = this.sentence.map((s) => ({ sign_id: s.sign_id, gloss: s.gloss, conf: s.confidence, alternatives: s.alternatives }));
    this.emit({ type: "hypothesis", utterance_id: this.utteranceId, status: "partial", tokens, stable_prefix_len: tokens.length });
  }

  private finishUtterance() {
    if (!this.sentence.length) return;
    const t = translateSigns(this.sentence, [], "onnx", FEATURE_SPEC_VERSION);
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
    this.sentence = [];
    this.utteranceIdValue = "";
  }

  onMessage(cb: (m: ServerMessage) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  close(): void {
    this.listeners.clear();
  }

  private emit(m: ServerMessage) {
    queueMicrotask(() => this.listeners.forEach((cb) => cb(m)));
  }
}
