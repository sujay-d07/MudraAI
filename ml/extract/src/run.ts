// Landmark extraction for training (ARCHITECTURE.md §2.1, §10): runs every downloaded video through the
// app's own MediaPipe + feature encoder in headless Chrome and writes one .npz per clip plus features/index.csv.
//
//   npm run extract -- --data D:/mudraai-data [--datasets include,islrtc_dictionary] [--workers 4] [--limit 20]
//
// Resumable: clips whose .npz already exists are skipped. Failures go to features/errors.log and do not stop the run.
import { spawn, spawnSync } from "node:child_process";
import { appendFileSync, createReadStream, existsSync, mkdirSync, readdirSync, renameSync, statSync, writeFileSync } from "node:fs";
import http from "node:http";
import { cpus } from "node:os";
import { dirname, extname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { build } from "esbuild";
import { chromium, type Page } from "playwright-core";
import { appendIndex, LANDMARKER, SPEC, writeNpz } from "./shared.ts";

const HERE = dirname(fileURLToPath(import.meta.url));
const VIDEO = /\.(mov|mp4|webm)$/i; // what Chrome can demux; AVI is transcoded first

const { values: args } = parseArgs({
  options: {
    data: { type: "string" },
    datasets: { type: "string" }, // comma-separated
    workers: { type: "string", default: String(Math.max(1, Math.min(4, Math.floor(cpus().length / 3)))) },
    limit: { type: "string" },
    chrome: { type: "string", default: "C:/Program Files/Google/Chrome/Application/chrome.exe" },
    ffmpeg: { type: "string" }, // default: imageio-ffmpeg inside <data>/tools/venv
  },
});
if (!args.data) throw new Error("--data <dir> is required (the --out used for download.py)");
const DATA = resolve(args.data);
const RAW = join(DATA, "raw");
const OUT = join(DATA, "features");

interface Job { video: string; out: string; dataset: string; sign_id: string; label: string; signer: string }

/** What page.ts `extractVideo` returns; arrays are base64 so they cross the CDP boundary cheaply. */
interface PageResult {
  n: number;
  dim: number;
  rawDim: number;
  rawPartCount: number;
  srcWidth: number;
  srcHeight: number;
  width: number;
  height: number;
  duration: number;
  handFrames: number;
  values: string;
  mask: string;
  raw: string;
  rawParts: string;
}

// ---------------------------------------------------------------- job discovery

function walk(dir: string): string[] {
  if (!existsSync(dir)) return [];
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(join(dir, e.name)) : [join(dir, e.name)]));
}

/**
 * Unzip once with Python's stdlib (no unzip/ffmpeg on Windows by default).
 * `keep` limits extraction to members whose path contains one of the given substrings.
 */
function unzipAll(dataset: string, keep?: string[]): string {
  const dir = join(RAW, dataset), xdir = join(dir, "x");
  for (const z of readdirSync(dir).filter((f) => f.endsWith(".zip"))) {
    const target = join(xdir, z.replace(/\.zip$/, ""));
    if (existsSync(join(target, ".done"))) continue;
    console.log(`unzipping ${dataset}/${z}${keep ? ` (only ${keep.join(", ")})` : ""}…`);
    const script = "import sys,zipfile\nz=zipfile.ZipFile(sys.argv[1]); keep=sys.argv[3:]\nfor m in z.namelist():\n    if not keep or any(k in m for k in keep): z.extract(m, sys.argv[2])";
    const r = spawnSync("python", ["-I", "-c", script, join(dir, z), target, ...(keep ?? [])], { stdio: "inherit" });
    if (r.status !== 0) throw new Error(`unzip failed for ${z}`);
    writeFileSync(join(target, ".done"), "");
  }
  return xdir;
}

function ffmpegPath(): string {
  if (args.ffmpeg) return args.ffmpeg;
  const bin = join(DATA, "tools", "venv", "Lib", "site-packages", "imageio_ffmpeg", "binaries");
  const exe = existsSync(bin) ? readdirSync(bin).find((f) => f.startsWith("ffmpeg")) : undefined;
  if (!exe) throw new Error("ffmpeg not found: pip install imageio-ffmpeg into <data>/tools/venv, or pass --ffmpeg");
  return join(bin, exe);
}

/** AVI → H.264 MP4 next to the source (video only, original frame rate). Skips files already converted. */
function transcodeAvi(dir: string): void {
  const avis = walk(dir).filter((f) => /\.avi$/i.test(f) && !existsSync(f.replace(/\.avi$/i, ".mp4")));
  if (!avis.length) return;
  const ffmpeg = ffmpegPath();
  console.log(`transcoding ${avis.length} AVI file(s) to MP4…`);
  for (const avi of avis) {
    const mp4 = avi.replace(/\.avi$/i, ".mp4");
    const tmp = avi.replace(/\.avi$/i, ".part.mp4");
    const r = spawnSync(ffmpeg, ["-v", "error", "-y", "-i", avi, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", tmp]);
    if (r.status !== 0) throw new Error(`ffmpeg failed for ${avi}: ${r.stderr?.toString().slice(0, 300)}`);
    renameSync(tmp, mp4);
  }
}

/**
 * Chrome cannot decode some codecs found in public datasets (e.g. MPEG-4 Part 2 "mp4v" in ISL-CSLTR): it then yields
 * zero-size frames. Such files get an H.264 sibling `<name>.h264.mp4`, which is used instead.
 */
function chromeDecodable(video: string): string {
  const fixed = video.replace(/\.[^.]+$/, ".h264.mp4");
  if (existsSync(fixed)) return fixed;
  const ffmpeg = ffmpegPath();
  const probe = spawnSync(ffmpeg, ["-hide_banner", "-i", video], { encoding: "utf8" }).stderr ?? "";
  const codec = /Video: (\w+)/.exec(probe)?.[1] ?? "";
  if (["h264", "vp8", "vp9", "av1"].includes(codec)) return video;
  const tmp = fixed.replace(/\.mp4$/, ".part.mp4");
  const r = spawnSync(ffmpeg, ["-v", "error", "-y", "-i", video, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", tmp]);
  if (r.status !== 0) throw new Error(`ffmpeg failed for ${video}: ${r.stderr?.toString().slice(0, 300)}`);
  renameSync(tmp, fixed);
  return fixed;
}

const stemOut = (dataset: string, sub: string, file: string) => join(OUT, dataset, sub, file.replace(/\.[^.]+$/, "") + ".npz");

function discover(dataset: string): Job[] {
  switch (dataset) {
    case "include":
    case "islrtc_dictionary":
      // raw/<dataset>/<sign_id>/<file>
      return walk(join(RAW, dataset))
        .filter((f) => VIDEO.test(f))
        .map((video) => {
          const sign_id = relative(join(RAW, dataset), video).split(sep)[0]!;
          return { video, out: stemOut(dataset, sign_id, video.split(sep).pop()!), dataset, sign_id, label: sign_id, signer: dataset === "islrtc_dictionary" ? "islrtc_ref" : "" };
        });
    case "isl_emergency": {
      // Files are <word>_<signer:3>_<take:2>.AVI. Chrome cannot demux AVI, so transcode to MP4 first.
      const xdir = unzipAll(dataset);
      transcodeAvi(xdir);
      return walk(xdir)
        .filter((f) => /\.mp4$/i.test(f) && !/\.part\.mp4$/i.test(f))
        .map((video) => {
          const name = video.split(sep).pop()!;
          const m = /^([a-z]+)_(\d{3})_(\d{2})\.mp4$/i.exec(name);
          const word = (m?.[1] ?? relative(xdir, video).split(sep)[0]!.replace(/_Raw$/i, "")).toLowerCase();
          return { video, out: stemOut(dataset, `isl_${word}`, name), dataset, sign_id: `isl_${word}`, label: word, signer: m ? `emergency_${m[2]}` : "" };
        });
    }
    case "isl_csltr": {
      // Sentence videos: label = sentence folder; no sign_id (used for segmentation / continuous training later).
      // Skip the ~18k frame/word images in the archive; keep videos and the annotation spreadsheets.
      const xdir = unzipAll(dataset, ["Videos_Sentence_Level/", "corpus_csv_files/", "ISL_CSLRT.txt"]);
      return walk(xdir)
        .filter((f) => VIDEO.test(f) && !/\.(h264|part)\.mp4$/i.test(f))
        .map((source) => {
          const rel = relative(xdir, source).split(sep);
          const label = rel.length >= 2 ? rel[rel.length - 2]! : "";
          const out = stemOut(dataset, "sentences", rel.slice(-2).join("__")); // "<sentence>__<clip>": short enough for Windows paths
          // Codec check only for clips still to do: probing runs ffmpeg once per file.
          const video = existsSync(out) ? source : chromeDecodable(source);
          return { video, out, dataset, sign_id: "", label, signer: "" };
        });
    }
    default:
      throw new Error(`no extraction rule for dataset ${dataset}`);
  }
}

// ---------------------------------------------------------------- local server (page, wasm, model, videos)

async function ensureModel(): Promise<string> {
  const path = join(DATA, "models", "holistic_landmarker.task");
  if (!existsSync(path)) {
    mkdirSync(dirname(path), { recursive: true });
    console.log("downloading Holistic model…");
    const r = await fetch(SPEC.landmarker.model);
    if (!r.ok) throw new Error(`model download failed: HTTP ${r.status}`);
    writeFileSync(path + ".part", Buffer.from(await r.arrayBuffer()));
    renameSync(path + ".part", path);
  }
  return path;
}

async function bundlePage(): Promise<string> {
  const out = join(HERE, "..", ".build", "page.js");
  await build({ entryPoints: [join(HERE, "page.ts")], bundle: true, format: "esm", platform: "browser", target: "chrome120", outfile: out, logLevel: "warning" });
  return out;
}

function serve(pageJs: string, modelPath: string): Promise<{ origin: string; close: () => void }> {
  const wasmDir = join(dirname(fileURLToPath(import.meta.resolve("@mediapipe/tasks-vision"))), "wasm");
  const TYPES: Record<string, string> = { ".js": "text/javascript", ".wasm": "application/wasm", ".mp4": "video/mp4", ".mov": "video/quicktime", ".task": "application/octet-stream" };
  const send = (req: http.IncomingMessage, res: http.ServerResponse, file: string) => {
    const size = statSync(file).size, type = TYPES[extname(file).toLowerCase()] ?? "application/octet-stream";
    const m = /bytes=(\d+)-(\d*)/.exec(req.headers.range ?? "");
    if (m) {
      const s = Number(m[1]), e = m[2] ? Number(m[2]) : size - 1;
      res.writeHead(206, { "content-type": type, "content-range": `bytes ${s}-${e}/${size}`, "accept-ranges": "bytes", "content-length": e - s + 1 });
      createReadStream(file, { start: s, end: e }).pipe(res);
    } else {
      res.writeHead(200, { "content-type": type, "content-length": size, "accept-ranges": "bytes" });
      createReadStream(file).pipe(res);
    }
  };
  // Only paths inside these roots are served.
  const inside = (root: string, p: string) => {
    const full = resolve(root, p);
    return full.startsWith(resolve(root) + sep) && existsSync(full) ? full : null;
  };
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent((req.url ?? "/").split("?")[0]!);
    let file: string | null = null;
    if (url === "/") {
      res.writeHead(200, { "content-type": "text/html" });
      return res.end('<!doctype html><meta charset="utf-8"><script type="module" src="/page.js"></script>');
    }
    if (url === "/page.js") file = pageJs;
    else if (url === "/model.task") file = modelPath;
    else if (url.startsWith("/wasm/")) file = inside(wasmDir, url.slice(6));
    else if (url.startsWith("/data/")) file = inside(RAW, url.slice(6));
    if (!file) {
      res.writeHead(404).end();
      return;
    }
    send(req, res, file);
  });
  return new Promise((r) => server.listen(0, "127.0.0.1", () => r({ origin: `http://127.0.0.1:${(server.address() as { port: number }).port}`, close: () => server.close() })));
}

// ---------------------------------------------------------------- main

const f32 = (b64: string) => {
  const b = Buffer.from(b64, "base64");
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};
const u8 = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));

async function main() {
  const datasets = args.datasets?.split(",").map((d) => d.trim()).filter(Boolean) ?? ["include", "islrtc_dictionary", "isl_emergency", "isl_csltr"];
  let jobs = datasets.flatMap(discover).filter((j) => !existsSync(j.out));
  const total = jobs.length;
  if (args.limit) jobs = jobs.slice(0, Number(args.limit));
  console.log(`${total} clips to extract${args.limit ? ` (limited to ${jobs.length})` : ""} from ${datasets.join(", ")}`);
  if (!jobs.length) return;

  mkdirSync(OUT, { recursive: true });
  const [pageJs, modelPath] = await Promise.all([bundlePage(), ensureModel()]);
  const srv = await serve(pageJs, modelPath);
  const browser = await chromium.launch({ executablePath: args.chrome, args: ["--autoplay-policy=no-user-gesture-required"] });

  let done = 0, failed = 0;
  const t0 = Date.now();
  const queue = [...jobs];

  async function openPage(): Promise<Page> {
    const page = await browser.newPage();
    await page.goto(srv.origin + "/");
    await page.waitForFunction(() => "mudra" in window);
    await page.evaluate(([w, m]) => (window as unknown as { mudra: { init: (a: string, b: string) => Promise<string> } }).mudra.init(w, m), [srv.origin + "/wasm", srv.origin + "/model.task"] as const);
    return page;
  }

  async function extractOne(page: Page, job: Job): Promise<void> {
    const url = srv.origin + "/data/" + relative(RAW, job.video).split(sep).map(encodeURIComponent).join("/");
    const r = await page.evaluate((u) => (window as unknown as { mudra: { extractVideo: (u: string) => Promise<PageResult> } }).mudra.extractVideo(u), url);
    const { n, dim, rawDim } = r;
    writeNpz(job.out, {
      values: { data: Float16Array.from(f32(r.values)), shape: [n, dim] },
      mask: { data: u8(r.mask), shape: [n, dim] },
      raw: { data: Float16Array.from(f32(r.raw)), shape: [n, rawDim] },
      raw_parts: { data: u8(r.rawParts), shape: [n, r.rawPartCount] },
    });
    appendIndex(OUT, {
      path: relative(OUT, job.out).split(sep).join("/"),
      dataset: job.dataset,
      sign_id: job.sign_id,
      label: job.label,
      signer: job.signer,
      frames: n,
      hand_frames: r.handFrames,
      fps: SPEC.target_fps,
      src_width: r.srcWidth,
      src_height: r.srcHeight,
      width: r.width,
      height: r.height,
      duration_s: r.duration.toFixed(3),
      feature_spec: SPEC.version,
      landmarker: LANDMARKER,
    });
  }

  // A tab whose media stack breaks (seen after Windows sleep: every video then fails with "video error 4")
  // is replaced with a fresh one and the clip retried once.
  async function worker() {
    let page = await openPage();
    for (let job = queue.shift(); job; job = queue.shift()) {
      for (let attempt = 1; ; attempt++) {
        try {
          await extractOne(page, job);
          done++;
          break;
        } catch (e) {
          if (attempt >= 2) {
            failed++;
            appendFileSync(join(OUT, "errors.log"), `${new Date().toISOString()} ${job.video}: ${e instanceof Error ? e.message.split("\n")[0] : e}\n`);
            break;
          }
          await page.close().catch(() => {});
          page = await openPage();
        }
      }
      const k = done + failed;
      if (k % 10 === 0 || k === jobs.length) {
        const rate = k / ((Date.now() - t0) / 1000);
        console.log(`${k}/${jobs.length} clips (${failed} failed) · ${rate.toFixed(2)} clips/s · ETA ${Math.round((jobs.length - k) / Math.max(rate, 1e-6) / 60)} min`);
      }
    }
    await page.close().catch(() => {});
  }

  const stayAwake = keepAwake();
  try {
    await Promise.all(Array.from({ length: Math.max(1, Number(args.workers)) }, worker));
  } finally {
    stayAwake();
    await browser.close();
    srv.close();
  }
  console.log(`done: ${done} written, ${failed} failed${failed ? ` (see ${join(OUT, "errors.log")})` : ""}`);
}

/** Windows: stop the PC sleeping while this process runs (sleep broke Chrome's video decoding mid-run). Returns a release function. */
function keepAwake(): () => void {
  if (process.platform !== "win32") return () => {};
  const ps = spawn(
    "powershell",
    ["-NoProfile", "-Command", `$t=Add-Type -PassThru -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'; $t::SetThreadExecutionState(0x80000001) | Out-Null; while ($true) { Start-Sleep 30 }`],
    { stdio: "ignore", windowsHide: true },
  );
  return () => ps.kill();
}

await main();
