// Runs inside headless Chrome. Same MediaPipe build, options and feature encoder as the app's live capture,
// so training features match what the recogniser sees at run time (ARCHITECTURE.md §2.1).
import { FilesetResolver, HolisticLandmarker, type HolisticLandmarkerResult } from "@mediapipe/tasks-vision";
import { FEATURE_DIM, FeatureEncoder, featureSpec } from "@mudraai/feature-spec";
import { RAW_DIM, RAW_PARTS } from "./raw-layout.ts";


let landmarker: HolisticLandmarker | null = null;
let ts = 0;
const FRAME_MS = 1000 / featureSpec.target_fps;

async function init(wasmBase: string, modelUrl: string): Promise<string> {
  const fileset = await FilesetResolver.forVisionTasks(wasmBase);
  // CPU delegate everywhere: deterministic, and the GPU path fails on common integrated GPUs.
  landmarker = await HolisticLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: modelUrl, delegate: "CPU" },
    runningMode: "VIDEO",
    outputFaceBlendshapes: featureSpec.landmarker.output_face_blendshapes,
    minPoseDetectionConfidence: featureSpec.landmarker.min_pose_detection_confidence,
    minHandLandmarksConfidence: featureSpec.landmarker.min_hand_landmarks_confidence,
  });
  return featureSpec.version;
}

function b64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
const bytesOf = (a: Float32Array | Uint8Array) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

function fillRaw(r: HolisticLandmarkerResult, out: Float32Array, parts: Uint8Array, at: number, partAt: number) {
  const sources = [r.poseLandmarks[0], r.leftHandLandmarks[0], r.rightHandLandmarks[0], r.faceLandmarks[0]];
  let o = at;
  RAW_PARTS.forEach(([name, n, d], pi) => {
    if (name === "blendshapes") {
      const cats = r.faceBlendshapes?.[0]?.categories;
      if (cats?.length) {
        cats.slice(0, n).forEach((c, i) => (out[o + i] = c.score));
        parts[partAt + pi] = 1;
      }
    } else {
      const pts = sources[pi];
      if (pts?.length) {
        pts.slice(0, n).forEach((p, i) => {
          out[o + i * d] = p.x;
          out[o + i * d + 1] = p.y;
          out[o + i * d + 2] = p.z;
          if (d === 4) out[o + i * d + 3] = (p as { visibility?: number }).visibility ?? 0;
        });
        parts[partAt + pi] = 1;
      }
    }
    o += n * d;
  });
}

function waitFor(el: HTMLVideoElement, event: "loadeddata" | "seeked", ms: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error(`${event} timed out`)), ms);
    el.addEventListener(event, () => (clearTimeout(t), resolve()), { once: true });
    el.addEventListener("error", () => (clearTimeout(t), reject(new Error(`video error ${el.error?.code ?? "?"}`))), { once: true });
  });
}

async function extractVideo(url: string) {
  if (!landmarker) throw new Error("init() first");
  const v = document.createElement("video");
  v.muted = true;
  v.preload = "auto";
  v.src = url;
  await waitFor(v, "loadeddata", 30000);
  if (!v.videoWidth || !v.videoHeight) throw new Error("video decodes to zero size (unsupported codec?)");
  const scale = Math.min(1, featureSpec.landmarker.input_max_width / v.videoWidth);
  const w = Math.round(v.videoWidth * scale), h = Math.round(v.videoHeight * scale);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;

  // Break MediaPipe's frame-to-frame tracking from the previous clip: two empty frames force fresh detection.
  ctx.fillStyle = "#000";
  for (let i = 0; i < 2; i++) {
    ctx.fillRect(0, 0, w, h);
    landmarker.detectForVideo(canvas, (ts += FRAME_MS));
  }

  const n = Math.max(1, Math.floor(v.duration * featureSpec.target_fps));
  const encoder = new FeatureEncoder({ aspect: w / h, dominantHand: "right" });
  const values = new Float32Array(n * FEATURE_DIM), mask = new Uint8Array(n * FEATURE_DIM);
  const raw = new Float32Array(n * RAW_DIM), rawParts = new Uint8Array(n * RAW_PARTS.length);
  let handFrames = 0;
  for (let f = 0; f < n; f++) {
    const t = f / featureSpec.target_fps;
    if (f > 0 || v.currentTime !== 0) {
      v.currentTime = t;
      await waitFor(v, "seeked", 15000);
    }
    ctx.drawImage(v, 0, 0, w, h);
    const r = landmarker.detectForVideo(canvas, (ts += FRAME_MS));
    const e = encoder.encode(r);
    values.set(e.values, f * FEATURE_DIM);
    mask.set(e.mask, f * FEATURE_DIM);
    fillRaw(r, raw, rawParts, f * RAW_DIM, f * RAW_PARTS.length);
    if (r.leftHandLandmarks.length || r.rightHandLandmarks.length) handFrames++;
  }
  const result = {
    n,
    dim: FEATURE_DIM,
    rawDim: RAW_DIM,
    rawPartCount: RAW_PARTS.length,
    srcWidth: v.videoWidth,
    srcHeight: v.videoHeight,
    width: w,
    height: h,
    duration: v.duration,
    handFrames,
    values: b64(bytesOf(values)),
    mask: b64(mask),
    raw: b64(bytesOf(raw)),
    rawParts: b64(rawParts),
  };
  v.removeAttribute("src");
  v.load();
  return result;
}

(window as unknown as { mudra: unknown }).mudra = { init, extractVideo, rawParts: RAW_PARTS };
