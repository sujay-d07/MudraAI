// MediaPipe's WebAssembly prints routine start-up chatter through console.error/warn/log ("INFO: Created TensorFlow
// Lite XNNPACK delegate", "W1020 … Feedback manager …", "Graph successfully started running"). In dev, React attaches
// a long stack trace to each, which buries real messages. Drop only lines matching these known patterns.
const NOISE = [
  /^[IW]\d{4} \d\d:\d\d:\d\d\.\d+ +\d+ \w+\.cc:\d+\]/, // glog-style "I1020 11:05:56.487 … file.cc:123]" (info/warning only)
  /^INFO: Created TensorFlow Lite/,
  /^Graph successfully started running/,
  /^ERROR: Following operations are not supported by GPU delegate/,
  /^(DEQUANTIZE|STRIDED_SLICE):/,
  /operations will run on the GPU, and the remaining/,
];

let installed = false;

export function quietMediaPipeLogs(): void {
  if (installed || typeof window === "undefined") return;
  installed = true;
  for (const level of ["log", "info", "warn", "error"] as const) {
    const original = console[level].bind(console);
    console[level] = (...args: unknown[]) => {
      const first = typeof args[0] === "string" ? args[0].trimStart() : "";
      if (first && NOISE.some((re) => re.test(first))) return;
      original(...args);
    };
  }
}
