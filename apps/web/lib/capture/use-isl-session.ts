"use client";
// Camera → Holistic → feature encoder → batched frames → ML session, with rest-pose segmentation.
// Only encoded landmark features leave this hook; video frames never do.
import { useCallback, useEffect, useRef, useState } from "react";
import type { HolisticLandmarker, HolisticLandmarkerResult } from "@mediapipe/tasks-vision";
import { FEATURE_DIM, FEATURE_SPEC_VERSION, FeatureEncoder, featureSpec, handPresence, LAYOUT, type EncodedFrame } from "@mudraai/feature-spec";
import type { MlSession, ServerMessage, TargetLang } from "@/lib/ml/protocol";
import { DEBUG } from "@/lib/debug";
import { loadHolistic, type Delegate } from "./holistic";
import { RestPoseSegmenter } from "./segmenter";

const BATCH = 5; // frames per message ≈ 200 ms at 25 fps
// Sample at the spec rate (25 fps), which is what the model trained on. A running schedule (next frame due every
// 40 ms on average) is used instead of "≥ 40 ms since the last frame": frames only arrive on 16.7 ms display ticks,
// so the old rule fired every 3rd tick (20 fps), making every sign look 25% faster than in training.
const FRAME_MS = 1000 / featureSpec.target_fps;
const BYTES_PER_FRAME = FEATURE_DIM * 2 + Math.ceil(FEATURE_DIM / 8); // float16 + bitset on the wire

export type CamStatus = "off" | "loading" | "on" | "error";

export interface CaptureStats { fps: number; kbps: number; handsVisible: boolean; delegate: Delegate | null }

export function useIslSession(opts: { session: MlSession; targetLang: TargetLang; dominantHand: "right" | "left"; onMessage: (m: ServerMessage) => void }) {
  const { session } = opts;
  const [camStatus, setCamStatus] = useState<CamStatus>("off");
  const [camError, setCamError] = useState<string | null>(null);
  const [signing, setSigning] = useState(false);
  const [stats, setStats] = useState<CaptureStats>({ fps: 0, kbps: 0, handsVisible: false, delegate: null });

  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const sessionRef = useRef<MlSession | null>(null);
  const landmarkerRef = useRef<HolisticLandmarker | null>(null);
  const aspectRef = useRef(4 / 3);
  const encoderRef = useRef(new FeatureEncoder({ aspect: 4 / 3, dominantHand: opts.dominantHand }));
  const segRef = useRef(new RestPoseSegmenter());
  const batchRef = useRef<EncodedFrame[]>([]);
  const timesRef = useRef<number[]>([]);
  const seqRef = useRef(0);
  const t0Ref = useRef(0);
  const rafRef = useRef(0);
  const startToken = useRef(0);
  const lastFrameRef = useRef({ due: 0, videoTime: -1 });
  const counters = useRef({ frames: 0, bytes: 0, hands: false });
  const delegateRef = useRef<Delegate | null>(null);
  const onMessageRef = useRef(opts.onMessage);
  useEffect(() => {
    onMessageRef.current = opts.onMessage;
  });

  // The caller owns the session (taught recogniser, demo script, later the WebSocket client); (re)start it on change.
  useEffect(() => {
    sessionRef.current = session;
    const off = session.onMessage((m) => onMessageRef.current(m));
    return () => {
      off();
      sessionRef.current = null;
    };
  }, [session]);
  useEffect(() => {
    session.send({ type: "session.start", feature_spec: FEATURE_SPEC_VERSION, fps: 25, src: "isl", target_lang: opts.targetLang, domain: "general" });
  }, [session, opts.targetLang]);
  useEffect(() => {
    encoderRef.current = new FeatureEncoder({ aspect: aspectRef.current, dominantHand: opts.dominantHand });
  }, [opts.dominantHand]);

  const flush = useCallback(() => {
    const frames = batchRef.current;
    if (!frames.length || !sessionRef.current) return;
    const data = new Float32Array(frames.length * FEATURE_DIM);
    const mask = new Uint8Array(frames.length * FEATURE_DIM);
    frames.forEach((f, i) => {
      data.set(f.values, i * FEATURE_DIM);
      mask.set(f.mask, i * FEATURE_DIM);
    });
    const t_ms = Float64Array.from(timesRef.current);
    sessionRef.current.send({ type: "frames", seq: seqRef.current++, t0_ms: t0Ref.current, t_ms, n: frames.length, dim: FEATURE_DIM, data, mask });
    counters.current.bytes += frames.length * BYTES_PER_FRAME;
    batchRef.current = [];
    timesRef.current = [];
  }, []);

  const pushFrame = useCallback(
    (f: EncodedFrame, nowMs: number) => {
      if (!batchRef.current.length) t0Ref.current = nowMs;
      batchRef.current.push(f);
      timesRef.current.push(nowMs);
      if (batchRef.current.length >= BATCH) flush();
      const [l, r] = handPresence(f);
      counters.current.hands = l || r;
      const evt = segRef.current.push(l || r, nowMs);
      if (evt === "sign_start") setSigning(true);
      if (evt === "sign_end") {
        flush();
        sessionRef.current?.send({ type: "sign.end", seq_last: seqRef.current - 1 });
        encoderRef.current.reset();
        setSigning(false);
      }
      if (evt === "utterance_end") {
        flush();
        sessionRef.current?.send({ type: "utterance.end", seq_last: seqRef.current - 1, reason: "rest_pose" });
      }
    },
    [flush],
  );

  /** Explicit "Done": always available, never depends on rest-pose detection. */
  const endUtterance = useCallback(() => {
    flush();
    sessionRef.current?.send({ type: "utterance.end", seq_last: seqRef.current - 1, reason: "user" });
    segRef.current.reset();
    encoderRef.current.reset();
    setSigning(false);
  }, [flush]);

  const loop = useCallback(() => {
    const video = videoRef.current, lm = landmarkerRef.current;
    if (!video || !lm) return;
    const now = performance.now();
    const last = lastFrameRef.current;
    if (video.readyState >= 2 && video.currentTime !== last.videoTime && now >= last.due) {
      // Keep the average at 25 fps, but never try to "catch up" with a burst after a stall.
      last.due = Math.max(last.due + FRAME_MS, now - FRAME_MS / 2);
      last.videoTime = video.currentTime;
      try {
        const t0 = performance.now();
        const res = lm.detectForVideo(video, now);
        const t1 = performance.now();
        pushFrame(encoderRef.current.encode(res), now);
        const t2 = performance.now();
        draw(overlayRef.current, res);
        counters.current.frames++;
        if (DEBUG) debugTiming(t1 - t0, t2 - t1, performance.now() - t2, now);
      } catch (e) {
        console.error("holistic detect failed", e);
      }
    }
    rafRef.current = requestAnimationFrame(loop);
  }, [pushFrame]);

  const stopCamera = useCallback(() => {
    startToken.current++; // cancels any start still in progress
    cancelAnimationFrame(rafRef.current);
    const v = videoRef.current;
    (v?.srcObject as MediaStream | null)?.getTracks().forEach((t) => t.stop());
    if (v) v.srcObject = null;
    overlayRef.current?.getContext("2d")?.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
    segRef.current.reset();
    setSigning(false);
    setCamStatus("off");
  }, []);

  const startCamera = useCallback(async () => {
    // Each start gets a token; a newer start or a stop invalidates it. React dev mode mounts twice, so without this two
    // starts race: two camera streams, and the first play() is aborted ("interrupted by a new load request").
    const token = ++startToken.current;
    const stale = () => token !== startToken.current;
    setCamStatus("loading");
    setCamError(null);
    let stream: MediaStream | null = null;
    try {
      if (!landmarkerRef.current) {
        const { landmarker, delegate } = await loadHolistic();
        landmarkerRef.current = landmarker;
        delegateRef.current = delegate;
      }
      if (stale()) return;
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
      const v = videoRef.current;
      // Superseded, or the camera UI closed while the model or permission prompt was loading: release the camera.
      if (stale() || !v) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      v.srcObject = stream;
      await v.play();
      if (stale()) return;
      aspectRef.current = v.videoWidth / v.videoHeight;
      encoderRef.current = new FeatureEncoder({ aspect: aspectRef.current, dominantHand: opts.dominantHand });
      if (overlayRef.current) {
        overlayRef.current.width = v.videoWidth;
        overlayRef.current.height = v.videoHeight;
      }
      setCamStatus("on");
      rafRef.current = requestAnimationFrame(loop);
    } catch (e) {
      if (stale()) {
        stream?.getTracks().forEach((t) => t.stop());
        return; // an aborted, superseded start is not an error
      }
      console.error(e);
      setCamError(e instanceof Error ? `${e.name}: ${e.message}` : String(e));
      setCamStatus("error");
    }
  }, [loop, opts.dominantHand]);

  /** Camera-free backup for demos: streams synthetic frames with a visible right hand, then ends the utterance. */
  const simulateSigning = useCallback(
    (frames = 40) => {
      setSigning(true);
      let i = 0;
      const tick = () => {
        for (let k = 0; k < BATCH && i < frames; k++, i++) {
          const values = new Float32Array(FEATURE_DIM), mask = new Uint8Array(FEATURE_DIM);
          const [at, len] = LAYOUT.right_hand;
          mask.fill(1, at, at + len);
          batchRef.current.push({ values, mask });
          timesRef.current.push(performance.now() + k * (1000 / featureSpec.target_fps));
        }
        flush();
        if (i < frames) setTimeout(tick, 120);
        else endUtterance();
      };
      tick();
    },
    [flush, endUtterance],
  );

  // Stats once per second.
  useEffect(() => {
    const id = setInterval(() => {
      const c = counters.current;
      setStats({ fps: c.frames, kbps: Math.round((c.bytes / 1024) * 10) / 10, handsVisible: c.hands, delegate: delegateRef.current });
      c.frames = 0;
      c.bytes = 0;
    }, 1000);
    return () => clearInterval(id);
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  return { videoRef, overlayRef, camStatus, camError, signing, stats, startCamera, stopCamera, endUtterance, simulateSigning };
}

// ?debug: average per-stage cost of the capture loop, logged every 50 frames.
const dbg = { n: 0, detect: 0, encode: 0, draw: 0, first: 0 };
function debugTiming(detect: number, encode: number, drawMs: number, now: number) {
  if (!dbg.n) dbg.first = now;
  dbg.n++;
  dbg.detect += detect;
  dbg.encode += encode;
  dbg.draw += drawMs;
  if (dbg.n === 50) {
    const fps = (50 * 1000) / Math.max(now - dbg.first, 1);
    console.info(`[mudra] capture ${fps.toFixed(1)} fps · detect ${(dbg.detect / 50).toFixed(1)} ms · encode+send ${(dbg.encode / 50).toFixed(1)} ms · draw ${(dbg.draw / 50).toFixed(1)} ms`);
    Object.assign(dbg, { n: 0, detect: 0, encode: 0, draw: 0 });
  }
}

const HAND_CONN: [number, number][] = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const ARM_CONN: [number, number][] = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24]];

function draw(c: HTMLCanvasElement | null, r: HolisticLandmarkerResult) {
  const ctx = c?.getContext("2d");
  if (!c || !ctx) return;
  ctx.clearRect(0, 0, c.width, c.height);
  const line = (pts: { x: number; y: number }[], conn: [number, number][], color: string, width: number) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    for (const [a, b] of conn) {
      const p = pts[a], q = pts[b];
      if (!p || !q) continue;
      ctx.beginPath();
      ctx.moveTo(p.x * c.width, p.y * c.height);
      ctx.lineTo(q.x * c.width, q.y * c.height);
      ctx.stroke();
    }
  };
  if (r.poseLandmarks[0]) line(r.poseLandmarks[0], ARM_CONN, "rgba(255,255,255,.7)", 3);
  if (r.leftHandLandmarks[0]) line(r.leftHandLandmarks[0], HAND_CONN, "#60a5fa", 3);
  if (r.rightHandLandmarks[0]) line(r.rightHandLandmarks[0], HAND_CONN, "#fb923c", 3);
  ctx.fillStyle = "rgba(255,255,255,.55)";
  for (const p of r.faceLandmarks[0] ?? []) ctx.fillRect(p.x * c.width, p.y * c.height, 1.5, 1.5);
}
