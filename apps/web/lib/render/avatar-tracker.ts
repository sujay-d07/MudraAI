// Landmark tracker for driving the avatar from sign clips. Separate Pose + Hand landmarkers (not Holistic):
// Holistic finds hands via the body pose, so it misses hand-only images such as the fingerspelling letters.
import { featureSpec } from "@mudraai/feature-spec";
import type { Lm } from "./avatar";
import { quietMediaPipeLogs } from "@/lib/capture/quiet-mediapipe";

const VERSION = featureSpec.landmarker.version;
const WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}/wasm`;
const POSE_MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

export interface AvatarTracker {
  detect(source: HTMLCanvasElement): { pose: Lm[] | undefined; hands: Lm[][] };
}

export async function loadAvatarTracker(): Promise<AvatarTracker> {
  quietMediaPipeLogs();
  const { FilesetResolver, PoseLandmarker, HandLandmarker } = await import("@mediapipe/tasks-vision");
  const fs = await FilesetResolver.forVisionTasks(WASM);
  // CPU: these models are small, and the GPU path is unreliable on integrated Windows GPUs.
  const [pose, hand] = await Promise.all([
    PoseLandmarker.createFromOptions(fs, { runningMode: "VIDEO", numPoses: 1, baseOptions: { modelAssetPath: POSE_MODEL, delegate: "CPU" } }),
    HandLandmarker.createFromOptions(fs, {
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.3,
      minHandPresenceConfidence: 0.3,
      minTrackingConfidence: 0.3,
      baseOptions: { modelAssetPath: HAND_MODEL, delegate: "CPU" },
    }),
  ]);
  let lastTs = 0;
  return {
    detect(source) {
      // VIDEO mode needs strictly increasing timestamps.
      const ts = Math.max(performance.now(), lastTs + 1);
      lastTs = ts;
      return { pose: pose.detectForVideo(source, ts).landmarks[0], hands: hand.detectForVideo(source, ts).landmarks };
    },
  };
}
