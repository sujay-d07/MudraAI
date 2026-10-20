import { inflateRawSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { npy, npz } from "../src/npz.ts";

// Tiny reader, independent of the writer, mirroring what numpy does.
function readNpy(buf: Buffer) {
  expect(buf.subarray(0, 6).toString("latin1")).toBe("\x93NUMPY");
  const hlen = buf.readUInt16LE(8);
  expect((10 + hlen) % 64).toBe(0);
  const header = buf.subarray(10, 10 + hlen).toString("latin1");
  const descr = /'descr': '([^']+)'/.exec(header)![1];
  const shape = /'shape': \(([^)]*)\)/.exec(header)![1]!.split(",").map((s) => s.trim()).filter(Boolean).map(Number);
  return { descr, shape, body: buf.subarray(10 + hlen) };
}

function readZip(buf: Buffer): Record<string, Buffer> {
  const out: Record<string, Buffer> = {};
  let p = 0;
  while (buf.readUInt32LE(p) === 0x04034b50) {
    const method = buf.readUInt16LE(p + 8), size = buf.readUInt32LE(p + 18), nlen = buf.readUInt16LE(p + 26), xlen = buf.readUInt16LE(p + 28);
    const name = buf.subarray(p + 30, p + 30 + nlen).toString();
    const data = buf.subarray(p + 30 + nlen + xlen, p + 30 + nlen + xlen + size);
    out[name] = method === 8 ? inflateRawSync(data) : Buffer.from(data);
    p += 30 + nlen + xlen + size;
  }
  return out;
}

describe("npy/npz writer", () => {
  it("writes a numpy-compatible float16 2D array", () => {
    const data = Float16Array.from([0, 1.5, -2, 65504, 0.25, 3]);
    const r = readNpy(npy({ data, shape: [2, 3] }));
    expect(r.descr).toBe("<f2");
    expect(r.shape).toEqual([2, 3]);
    expect(Array.from(new Float16Array(r.body.buffer.slice(r.body.byteOffset, r.body.byteOffset + r.body.byteLength)))).toEqual([0, 1.5, -2, 65504, 0.25, 3]);
  });

  it("rejects a shape that does not match the data", () => {
    expect(() => npy({ data: new Uint8Array(5), shape: [2, 3] })).toThrow();
  });

  it("bundles named arrays into a zip numpy can open", () => {
    const z = readZip(npz({ values: { data: new Float16Array(6), shape: [2, 3] }, mask: { data: Uint8Array.from([1, 0, 1]), shape: [3] } }));
    expect(Object.keys(z)).toEqual(["values.npy", "mask.npy"]);
    expect(readNpy(z["mask.npy"]!).descr).toBe("|u1");
    expect(Array.from(readNpy(z["mask.npy"]!).body)).toEqual([1, 0, 1]);
    expect(readNpy(z["mask.npy"]!).shape).toEqual([3]);
  });
});
