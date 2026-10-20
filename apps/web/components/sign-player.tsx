"use client";
// Plays a PlaybackPlan. Every visual (GIF frames via WebCodecs, fingerspelling letters) is drawn to one
// canvas, so speed is adjustable and the 3D avatar can track exactly what is on screen.
// Signs without a clip show a labelled card. A caption is always shown.
import { useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import { letterUri, type PlaybackPlan } from "@/lib/render/playback";
import type { Avatar } from "@/lib/render/avatar";
import type { AvatarTracker } from "@/lib/render/avatar-tracker";

const LETTER_MS = 700;
const CARD_MS = 1300;
const FALLBACK_CLIP_MS = 3000;
const TRACK_EVERY_MS = 40;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export type PlayerMode = "avatar" | "clip";
type Overlay = { kind: "idle" } | { kind: "none" } | { kind: "img"; src: string } | { kind: "card"; label: string; detail: string };
type AvatarStatus = "off" | "loading" | "ready" | "error";

interface ImageDecoderLike {
  tracks: { ready: Promise<void>; selectedTrack: { frameCount: number } | null };
  decode(o: { frameIndex: number }): Promise<{ image: VideoFrame }>;
  close(): void;
}

const bytes = new Map<string, Promise<ArrayBuffer>>();
const fetchBytes = (uri: string) => {
  if (!bytes.has(uri)) bytes.set(uri, fetch(uri).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`${r.status} ${uri}`)))));
  return bytes.get(uri)!;
};
// One clip tracker for the page's lifetime, shared across remounts (StrictMode, view toggles).
let trackerPromise: Promise<AvatarTracker> | null = null;
const getTracker = () => (trackerPromise ??= import("@/lib/render/avatar-tracker").then((m) => m.loadAvatarTracker()));

const loadImage = (src: string) =>
  new Promise<HTMLImageElement>((res, rej) => {
    const i = new Image();
    i.onload = () => res(i);
    i.onerror = () => rej(new Error(`image ${src}`));
    i.src = src;
  });

export function SignPlayer({ plan, rate, mode }: { plan: PlaybackPlan | null; rate: number; mode: PlayerMode }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const avatarBoxRef = useRef<HTMLDivElement>(null);
  const [overlay, setOverlay] = useState<Overlay>({ kind: "idle" });
  const [active, setActive] = useState(-1);
  const [caption, setCaption] = useState("");
  const [runId, setRunId] = useState(0);
  const [avatarStatus, setAvatarStatus] = useState<AvatarStatus>("off");
  const rateRef = useRef(rate);
  const avatarRef = useRef<Avatar | null>(null);
  const trackerRef = useRef<AvatarTracker | null>(null);
  const lastTrackAt = useRef(0);

  useEffect(() => {
    rateRef.current = rate;
  }, [rate]);

  // Avatar + its own landmark tracker load only when avatar mode is first used.
  useEffect(() => {
    if (mode !== "avatar" || !avatarBoxRef.current) return;
    let cancelled = false;
    const box = avatarBoxRef.current;
    queueMicrotask(() => !cancelled && setAvatarStatus("loading"));
    (async () => {
      try {
        const { createAvatar } = await import("@/lib/render/avatar");
        if (cancelled) return;
        avatarRef.current = createAvatar(box, getComputedStyle(box).getPropertyValue("--avatar-bg").trim() || undefined);
        trackerRef.current = await getTracker();
        if (!cancelled) setAvatarStatus("ready");
      } catch (e) {
        console.error("avatar failed", e);
        if (!cancelled) setAvatarStatus("error");
      }
    })();
    return () => {
      cancelled = true;
      avatarRef.current?.dispose();
      avatarRef.current = null;
    };
  }, [mode]);

  useEffect(() => {
    if (!plan) return;
    let cancelled = false;
    const live = () => !cancelled;

    /** Draw a frame to the shared canvas and let the avatar follow it. */
    function present(src: CanvasImageSource, w: number, h: number, handOnly = false) {
      const c = canvasRef.current;
      if (!c) return;
      if (c.width !== w) c.width = w;
      if (c.height !== h) c.height = h;
      const ctx = c.getContext("2d", { willReadFrequently: true })!;
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(src, 0, 0, w, h);
      const tracker = trackerRef.current, avatar = avatarRef.current;
      const now = performance.now();
      if (!tracker || !avatar || now - lastTrackAt.current < TRACK_EVERY_MS) return;
      lastTrackAt.current = now;
      try {
        const r = tracker.detect(c);
        if (handOnly) avatar.updateHandShape(r.hands[0]);
        else avatar.update(r.pose, r.hands, w / h);
      } catch (e) {
        console.error("avatar tracking failed", e);
      }
    }

    async function playClip(uri: string) {
      const Decoder = (window as unknown as { ImageDecoder?: new (o: { data: ArrayBuffer; type: string }) => ImageDecoderLike }).ImageDecoder;
      if (!Decoder) {
        // No WebCodecs (older Safari/Firefox): plain <img>, avatar holds its pose.
        setOverlay({ kind: "img", src: uri });
        await sleep(FALLBACK_CLIP_MS / rateRef.current);
        return;
      }
      const dec = new Decoder({ data: await fetchBytes(uri), type: "image/gif" });
      try {
        await dec.tracks.ready;
        const n = dec.tracks.selectedTrack?.frameCount ?? 0;
        setOverlay({ kind: "none" });
        for (let i = 0; i < n && live(); i++) {
          const { image } = await dec.decode({ frameIndex: i });
          const t = performance.now();
          present(image, image.displayWidth, image.displayHeight);
          const ms = Math.max((image.duration ?? 100_000) / 1000, 40);
          image.close();
          await sleep(Math.max(ms / rateRef.current - (performance.now() - t), 0));
        }
      } finally {
        dec.close();
      }
    }

    (async () => {
      try {
        for (let i = 0; i < plan.items.length && live(); i++) {
          const it = plan.items[i]!;
          setActive(i);
          if (it.kind === "clip") {
            setCaption(it.label);
            await playClip(it.asset_uri);
          } else if (it.kind === "fingerspell") {
            setOverlay({ kind: "none" });
            for (let k = 0; k < it.letters.length && live(); k++) {
              setCaption(`${it.label}: ${it.letters.map((l, j) => (j === k ? `[${l}]` : l)).join(" ")}`);
              const img = await loadImage(letterUri(it.letters[k]!));
              const end = performance.now() + LETTER_MS / rateRef.current;
              // Redraw a few times so the tracker gets several looks at the hand shape.
              while (performance.now() < end && live()) {
                present(img, img.naturalWidth, img.naturalHeight, true);
                await sleep(60);
              }
            }
          } else {
            setCaption(it.label);
            avatarRef.current?.rest();
            setOverlay({ kind: "card", label: it.label, detail: it.detail });
            await sleep(CARD_MS / rateRef.current);
          }
        }
      } catch (e) {
        console.error("playback failed", e);
        setOverlay({ kind: "card", label: "Playback error", detail: e instanceof Error ? e.message : "unknown" });
      }
      if (live()) {
        setActive(-1);
        setCaption(plan.caption);
        avatarRef.current?.rest();
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [plan, runId]);

  const avatarMode = mode === "avatar";
  const inset = "absolute top-3 right-3 z-10 w-[30%] rounded-xl bg-white shadow-lg";
  return (
    <div className="flex flex-col gap-2">
      <div className="relative grid aspect-[4/3] place-items-center overflow-hidden rounded-2xl bg-surface-2">
        <div ref={avatarBoxRef} className={`absolute inset-0 ${avatarMode ? "" : "hidden"}`} />
        {avatarMode && avatarStatus === "loading" && (
          <div className="absolute inset-0 grid place-items-center text-sm text-muted">Preparing avatar…</div>
        )}
        {avatarMode && avatarStatus === "error" && (
          <div className="absolute inset-0 grid place-items-center p-6 text-center text-sm text-muted">The 3D avatar needs WebGL. Switch to clips in Settings.</div>
        )}
        <canvas
          ref={canvasRef}
          aria-label="ISL sign clip"
          className={avatarMode ? `${inset} ${overlay.kind === "none" ? "" : "hidden"}` : `h-full w-full bg-white object-contain ${overlay.kind === "none" ? "" : "hidden"}`}
        />
        {overlay.kind === "img" && (
          // eslint-disable-next-line @next/next/no-img-element -- animated GIF fallback, must not be optimised
          <img src={overlay.src} alt={caption} className={avatarMode ? inset : "h-full w-full bg-white object-contain"} />
        )}
        {overlay.kind === "card" && (
          <div className={avatarMode ? "absolute top-3 right-3 z-10 max-w-[45%] rounded-xl bg-bg/90 px-3 py-2 text-center shadow-lg" : "flex flex-col items-center gap-1 p-6 text-center"}>
            <div className={`${avatarMode ? "text-lg" : "text-3xl"} font-semibold tracking-wide`}>{overlay.label}</div>
            <div className="text-xs text-muted">{overlay.detail}</div>
          </div>
        )}
        {caption && (
          <div className="absolute inset-x-0 bottom-0 z-10 flex items-end justify-between gap-2 bg-gradient-to-t from-black/60 to-transparent px-4 pt-8 pb-3 text-white">
            <span className="font-medium tracking-wide" aria-live="polite">
              {caption}
            </span>
            {active < 0 && plan && (
              <button type="button" onClick={() => setRunId((r) => r + 1)} aria-label="Replay" title="Replay" className="grid size-8 shrink-0 cursor-pointer place-items-center rounded-full bg-white/20 hover:bg-white/30">
                <RotateCcw className="size-4" />
              </button>
            )}
          </div>
        )}
      </div>
      {plan && plan.items.length > 1 && (
        <p className="flex flex-wrap gap-x-1.5 text-xs text-faint" aria-label="Sign sequence">
          {plan.items.map((it, i) => (
            <span key={i} title={it.kind === "card" ? it.detail : it.kind === "fingerspell" ? "fingerspelled" : undefined} className={i === active ? "font-semibold text-ink" : ""}>
              {it.kind === "fingerspell" ? `[${it.label}]` : it.label}
              {i < plan.items.length - 1 ? " ·" : ""}
            </span>
          ))}
        </p>
      )}
    </div>
  );
}
