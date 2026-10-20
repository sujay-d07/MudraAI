// Browser ↔ ML-service session protocol (ARCHITECTURE.md §4.2). Shared by the mock and the real WebSocket client.
import type { IslIr } from "@mudraai/isl-ir";
import type { Translation } from "@mudraai/lexicon";

export type TargetLang = "hi" | "en";

export type ClientMessage =
  | { type: "session.start"; feature_spec: string; fps: number; src: "isl"; target_lang: TargetLang; domain: string; resume_utterance_id?: string }
  /** t_ms: capture time of each frame. Live capture is often slower than 25 fps, so recognisers must resample by time. */
  | { type: "frames"; seq: number; t0_ms: number; t_ms: Float64Array; n: number; dim: number; data: Float32Array; mask: Uint8Array }
  /** Extension to §4.2: a short rest between signs. Lets segment-level recognisers split words. */
  | { type: "sign.end"; seq_last: number }
  | { type: "utterance.end"; seq_last: number; reason: "rest_pose" | "user" }
  | { type: "utterance.cancel" }
  | { type: "correction"; utterance_id: string; chosen_phrase_id: string | null; free_text?: string }
  | { type: "ping" };

export interface HypothesisToken { sign_id: string; gloss: string; conf: number; alternatives?: { sign_id: string; gloss: string; conf: number }[] }

export type ServerMessage =
  | { type: "session.ready"; model_version: string; feature_spec: string; max_fps: number }
  | { type: "hypothesis"; utterance_id: string; status: "partial"; tokens: HypothesisToken[]; stable_prefix_len: number }
  | {
      type: "result";
      utterance_id: string;
      status: "final";
      isl_ir: IslIr | null;
      text: string;
      text_en: string;
      text_hi: string;
      alternatives: Translation["alternatives"];
      path: Translation["path"];
      confidence: number;
      verified: boolean;
      gif: string | null;
    }
  | { type: "warning"; code: "low_confidence" | "out_of_vocab" | "fps_drop" | "spec_mismatch" | "no_hands"; detail?: string }
  | { type: "error"; code: string; retryable: boolean };

export interface MlSession {
  send(msg: ClientMessage): void;
  onMessage(cb: (msg: ServerMessage) => void): () => void;
  close(): void;
}
