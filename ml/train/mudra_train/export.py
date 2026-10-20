"""ONNX export with a PyTorch-vs-ONNX parity check and a CPU latency benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch


def export_onnx(model: torch.nn.Module, in_dim: int, out_path: Path, example_len: int = 64) -> None:
    model = model.cpu().eval()
    x = torch.zeros(1, example_len, in_dim)
    valid = torch.ones(1, example_len, dtype=torch.bool)
    torch.onnx.export(
        model,
        (x, valid),
        str(out_path),
        input_names=["x", "valid"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch", 1: "frames"}, "valid": {0: "batch", 1: "frames"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def check_parity(model: torch.nn.Module, onnx_path: Path, in_dim: int, lengths=(12, 40, 96), tol: float = 1e-3) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    model = model.cpu().eval()
    worst = 0.0
    rng = np.random.default_rng(0)
    for T in lengths:
        x = rng.normal(0, 0.5, (1, T, in_dim)).astype(np.float32)
        valid = np.ones((1, T), dtype=bool)
        with torch.no_grad():
            ref = model(torch.from_numpy(x), torch.from_numpy(valid)).numpy()
        got = sess.run(["logits"], {"x": x, "valid": valid})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    if worst > tol:
        raise RuntimeError(f"ONNX parity failed: max |diff| = {worst:.2e} > {tol}")
    return worst


def benchmark(onnx_path: Path, in_dim: int, T: int = 64, runs: int = 100) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # pessimistic: one CPU core, like a busy laptop
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    feed = {"x": np.zeros((1, T, in_dim), np.float32), "valid": np.ones((1, T), bool)}
    for _ in range(5):
        sess.run(None, feed)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t) * 1000)
    return {"frames": T, "threads": 1, "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def write_labels(path: Path, classes: list[str], glosses: dict[str, str], spec_version: str, in_dim: int, max_len: int, blocks: list[str]) -> None:
    path.write_text(
        json.dumps(
            {
                "feature_spec": spec_version,
                "input": {"dim": in_dim, "max_frames": max_len, "layout": "449 encoded features (masked to 0) + one presence flag per block", "blocks": blocks},
                "classes": [{"index": i, "sign_id": c, "gloss": glosses.get(c, c)} for i, c in enumerate(classes)],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
