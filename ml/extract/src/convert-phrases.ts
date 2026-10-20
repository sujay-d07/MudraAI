// Converts the Mendeley "Common Phrases in ISL" set (y8vg69brn2) into our feature format.
// The source is already MediaPipe Holistic landmarks (legacy Python API): per frame a float64[1662] =
// pose 33×4 | face 468×3 | left hand 21×3 | right hand 21×3, with missing parts all-zero.
// Verified 2026-10-20: its "right hand" sits on pose landmark 16 (the signer's right wrist), the same
// convention as our Tasks-API extraction, so hands map 1:1. Runs the frames through the app's own encoder.
//
//   node --experimental-strip-types src/convert-phrases.ts --data D:/mudraai-data
import { readFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { inflateRawSync } from "node:zlib";
import { FEATURE_DIM, FeatureEncoder, type HolisticFrame, type Point } from "@mudraai/feature-spec";
import { appendIndex, LANDMARKER, SPEC, writeNpz } from "./shared.ts";
import { RAW_DIM, RAW_PARTS } from "./raw-layout.ts";

const { values: args } = parseArgs({ options: { data: { type: "string" } } });
if (!args.data) throw new Error("--data <dir> is required");
const DATA = resolve(args.data);
const ZIP = join(DATA, "raw", "isl_common_phrases", "Dataset of Common phrases in Indian Sign Language.zip");
const OUT = join(DATA, "features");
const DATASET = "isl_common_phrases";
/** Webcam frames of unknown size; 4:3 (640×480) is the common OpenCV default. Recorded as an assumption in the index. */
const ASPECT = 4 / 3;

// Source class → our sign id. Unmapped classes are kept with an empty sign_id: useful as "not one of our signs".
const CLASS_TO_SIGN: Record<string, string> = {
  yes: "isl_yes", no: "isl_no", sorry: "isl_sorry", please: "isl_please", understand: "isl_understand", byebye: "isl_bye",
  hello: "isl_hello", thanks: "isl_thank_you", good: "isl_good", bad: "isl_bad", house: "isl_house", i: "isl_i",
  you: "isl_you", teacher: "isl_teacher", time: "isl_time", i_me: "isl_i",
};

// ---------------------------------------------------------------- zip + npy reading (no extraction to disk)

function zipEntries(buf: Buffer): Map<string, Buffer> {
  const eocd = buf.lastIndexOf(Buffer.from([0x50, 0x4b, 0x05, 0x06]));
  const count = buf.readUInt16LE(eocd + 10), cdOff = buf.readUInt32LE(eocd + 16);
  const out = new Map<string, Buffer>();
  for (let p = cdOff, i = 0; i < count; i++) {
    const method = buf.readUInt16LE(p + 10), csize = buf.readUInt32LE(p + 20);
    const nlen = buf.readUInt16LE(p + 28), xlen = buf.readUInt16LE(p + 30), clen = buf.readUInt16LE(p + 32), off = buf.readUInt32LE(p + 42);
    const name = buf.subarray(p + 46, p + 46 + nlen).toString("utf8");
    if (name.endsWith(".npy")) {
      const lnlen = buf.readUInt16LE(off + 26), lxlen = buf.readUInt16LE(off + 28);
      const data = buf.subarray(off + 30 + lnlen + lxlen, off + 30 + lnlen + lxlen + csize);
      out.set(name, method === 8 ? inflateRawSync(data) : data);
    }
    p += 46 + nlen + xlen + clen;
  }
  return out;
}

function readF64Npy(b: Buffer): Float64Array {
  const hlen = b.readUInt16LE(8);
  const header = b.subarray(10, 10 + hlen).toString("latin1");
  if (!header.includes("'<f8'")) throw new Error(`expected float64 npy, got ${header}`);
  const body = Buffer.from(b.subarray(10 + hlen)); // copy → aligned
  return new Float64Array(body.buffer, body.byteOffset, body.byteLength / 8);
}

// ---------------------------------------------------------------- conversion

function points(v: Float64Array, at: number, n: number, dims: 3 | 4): Point[] {
  let any = false;
  for (let i = at; i < at + n * dims; i++) if (v[i] !== 0) { any = true; break; }
  if (!any) return []; // all-zero = part not detected
  return Array.from({ length: n }, (_, i) => {
    const o = at + i * dims;
    return { x: v[o]!, y: v[o + 1]!, z: v[o + 2]!, visibility: dims === 4 ? v[o + 3]! : undefined };
  });
}

function toFrame(v: Float64Array): HolisticFrame {
  const pose = points(v, 0, 33, 4), face = points(v, 132, 468, 3), left = points(v, 1536, 21, 3), right = points(v, 1599, 21, 3);
  return { poseLandmarks: pose.length ? [pose] : [], faceLandmarks: face.length ? [face] : [], leftHandLandmarks: left.length ? [left] : [], rightHandLandmarks: right.length ? [right] : [] };
}

function rawRow(f: HolisticFrame, raw: Float32Array, parts: Uint8Array, t: number) {
  const srcs = [f.poseLandmarks[0], f.leftHandLandmarks[0], f.rightHandLandmarks[0], f.faceLandmarks[0]];
  let o = t * RAW_DIM;
  RAW_PARTS.forEach(([name, n, d], pi) => {
    const pts = name === "blendshapes" ? undefined : srcs[pi];
    if (pts?.length) {
      pts.slice(0, n).forEach((p, i) => {
        raw[o + i * d] = p.x;
        raw[o + i * d + 1] = p.y;
        raw[o + i * d + 2] = p.z;
        if (d === 4) raw[o + i * d + 3] = p.visibility ?? 0;
      });
      parts[t * RAW_PARTS.length + pi] = 1;
    }
    o += n * d;
  });
}

const entries = zipEntries(readFileSync(ZIP));
// MP_Data/<class>/<seq>/<frame>.npy → group by class/seq, order frames numerically. One class is nested ("i/me").
const seqs = new Map<string, { cls: string; seq: string; frames: [number, Buffer][] }>();
for (const [name, buf] of entries) {
  const m = /^MP_Data\/(.+)\/(\d+)\/(\d+)\.npy$/.exec(name);
  if (!m) continue;
  const cls = m[1]!.replace(/\//g, "_");
  const key = `${cls}/${m[2]}`;
  if (!seqs.has(key)) seqs.set(key, { cls, seq: m[2]!, frames: [] });
  seqs.get(key)!.frames.push([Number(m[3]), buf]);
}

let written = 0, skipped = 0;
for (const { cls, seq, frames } of seqs.values()) {
  const sign_id = CLASS_TO_SIGN[cls] ?? "";
  const out = join(OUT, DATASET, sign_id || `other_${cls}`, `${cls}_${seq.padStart(2, "0")}.npz`);
  if (existsSync(out)) {
    skipped++;
    continue;
  }
  frames.sort((a, b) => a[0] - b[0]);
  const T = frames.length;
  const encoder = new FeatureEncoder({ aspect: ASPECT, dominantHand: "right" });
  const values = new Float32Array(T * FEATURE_DIM), mask = new Uint8Array(T * FEATURE_DIM);
  const raw = new Float32Array(T * RAW_DIM), parts = new Uint8Array(T * RAW_PARTS.length);
  let handFrames = 0;
  frames.forEach(([, buf], t) => {
    const f = toFrame(readF64Npy(buf));
    const e = encoder.encode(f);
    values.set(e.values, t * FEATURE_DIM);
    mask.set(e.mask, t * FEATURE_DIM);
    rawRow(f, raw, parts, t);
    if (f.leftHandLandmarks.length || f.rightHandLandmarks.length) handFrames++;
  });
  writeNpz(out, {
    values: { data: Float16Array.from(values), shape: [T, FEATURE_DIM] },
    mask: { data: mask, shape: [T, FEATURE_DIM] },
    raw: { data: Float16Array.from(raw), shape: [T, RAW_DIM] },
    raw_parts: { data: parts, shape: [T, RAW_PARTS.length] },
  });
  appendIndex(OUT, {
    path: `${DATASET}/${sign_id || `other_${cls}`}/${cls}_${seq.padStart(2, "0")}.npz`,
    dataset: DATASET,
    sign_id,
    label: cls,
    signer: "phrases_unknown",
    frames: T,
    hand_frames: handFrames,
    fps: "", // not recorded by the source; training resamples in time anyway
    src_width: "",
    src_height: "",
    width: "",
    height: "",
    duration_s: "",
    feature_spec: SPEC.version,
    landmarker: `mediapipe-python-legacy-holistic (source); encoded with ${LANDMARKER} spec, aspect assumed 4:3`,
  });
  written++;
}
console.log(`${DATASET}: ${written} sequences written, ${skipped} already present, ${seqs.size} total`);
