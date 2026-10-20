// MediaPipe Holistic Landmarker, pinned to the version recorded in feature_spec.v1.json.
// Runs on the main thread for the prototype; moving it to a Web Worker (ARCHITECTURE.md §4.1) is a later step.
import { featureSpec } from "@mudraai/feature-spec";
import type { HolisticLandmarker } from "@mediapipe/tasks-vision";
import { quietMediaPipeLogs } from "./quiet-mediapipe";

const WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${featureSpec.landmarker.version}/wasm`;

export type Delegate = "GPU" | "CPU";

// One landmarker per page: concurrent callers (camera dock, teach view, React dev double-mount) share it.
let shared: Promise<{ landmarker: HolisticLandmarker; delegate: Delegate }> | null = null;

export function loadHolistic(): Promise<{ landmarker: HolisticLandmarker; delegate: Delegate }> {
  quietMediaPipeLogs();
  shared ??= createLandmarker().catch((e) => {
    shared = null; // let a later attempt retry
    throw e;
  });
  return shared;
}

async function createLandmarker(): Promise<{ landmarker: HolisticLandmarker; delegate: Delegate }> {
  const { FilesetResolver, HolisticLandmarker } = await import("@mediapipe/tasks-vision");
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  const create = (delegate: Delegate) =>
    HolisticLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: featureSpec.landmarker.model, delegate },
      // Options come from the feature spec so the app and training extraction (ml/extract) stay identical.
      runningMode: "VIDEO",
      outputFaceBlendshapes: featureSpec.landmarker.output_face_blendshapes,
      minPoseDetectionConfidence: featureSpec.landmarker.min_pose_detection_confidence,
      minHandLandmarksConfidence: featureSpec.landmarker.min_hand_landmarks_confidence,
    });

  // A GPU that failed before (same GPU + same MediaPipe version) goes straight to CPU: the failed
  // attempt costs several seconds and floods the console.
  const key = `mudraai.holistic.gpu-failed:${featureSpec.landmarker.version}:${gpuName()}`;
  if (readFlag(key)) return { landmarker: await create("CPU"), delegate: "CPU" };

  // The GPU graph can be created yet fail on its first frame (e.g. the face-blendshape model on
  // Intel UHD WebGL: "No support of const"). One warm-up frame catches that before the camera loop.
  try {
    const gpu = await create("GPU");
    try {
      const probe = document.createElement("canvas");
      probe.width = probe.height = 64;
      probe.getContext("2d")!.fillRect(0, 0, 64, 64);
      gpu.detectForVideo(probe, 1);
      return { landmarker: gpu, delegate: "GPU" };
    } catch (e) {
      gpu.close();
      throw e;
    }
  } catch (e) {
    console.warn("Holistic GPU delegate unusable, using CPU from now on for this GPU:", e instanceof Error ? e.message.split("\n")[0] : e);
    writeFlag(key);
    return { landmarker: await create("CPU"), delegate: "CPU" };
  }
}

function gpuName(): string {
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    const ext = gl?.getExtension("WEBGL_debug_renderer_info");
    return gl ? String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER)) : "no-webgl2";
  } catch {
    return "unknown";
  }
}

// localStorage can be unavailable (private mode, blocked storage); then we simply probe the GPU again.
function readFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}
function writeFlag(key: string): void {
  try {
    localStorage.setItem(key, "1");
  } catch {
    /* not persisted; harmless */
  }
}
