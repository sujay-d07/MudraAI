"""Metrics for a split: top-1/top-3, per-class precision/recall, confusion matrix, OTHER rejection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import OTHER


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, ys = [], []
    for x, valid, y in loader:
        logits.append(model(x.to(device), valid.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


def metrics(logits: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    top = np.argsort(-logits, axis=1)
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y, top[:, 0]):
        cm[t, p] += 1
    per_class = {}
    for i, c in enumerate(classes):
        tp, support, predicted = cm[i, i], cm[i].sum(), cm[:, i].sum()
        per_class[c] = {"support": int(support), "recall": float(tp / support) if support else None, "precision": float(tp / predicted) if predicted else None}
    out = {
        "n": int(len(y)),
        "top1": float((top[:, 0] == y).mean()) if len(y) else None,
        "top3": float((top[:, :3] == y[:, None]).any(1).mean()) if len(y) else None,
        "per_class": per_class,
        "confusion": cm.tolist(),
    }
    if OTHER in classes:
        o = classes.index(OTHER)
        neg, pos = y == o, y != o
        out["other_rejection_rate"] = float((top[neg, 0] == o).mean()) if neg.any() else None  # non-signs correctly rejected
        out["false_rejection_rate"] = float((top[pos, 0] == o).mean()) if pos.any() else None  # real signs wrongly rejected
        out["top1_signs_only"] = float((top[pos, 0] == y[pos]).mean()) if pos.any() else None
    return out


def save_confusion_png(cm: list[list[int]], labels: list[str], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = np.array(cm, dtype=float)
    norm = a / np.maximum(a.sum(1, keepdims=True), 1)
    size = max(6, len(labels) * 0.32)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(out_dir: Path, report: dict) -> None:
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
