"""Clip index, class vocabulary, splits, preprocessing and augmentation."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .spec import FeatureSpec

OTHER = "__other__"  # "not one of our signs" class, from unrelated words (e.g. Common Phrases extras)


@dataclass
class Clip:
    path: str
    dataset: str
    sign_id: str  # "" = not a vocabulary sign
    label: str
    signer: str
    frames: int
    hand_frames: int
    cls: str = ""  # assigned class name (sign_id or OTHER)


@dataclass
class Paths:
    """Works for both the repo layout (local) and the Colab bundle layout (everything under one folder)."""

    features: Path
    spec: Path
    registry: Path
    signs: Path

    @staticmethod
    def resolve(root: Path, features: Path | None = None) -> "Paths":
        root = Path(root)
        if (root / "feature_spec.v1.json").exists():  # bundle
            return Paths(features or root / "features", root / "feature_spec.v1.json", root / "registry.json", root / "signs.json")
        return Paths(  # repo checkout
            features or root / "features",
            root / "packages/feature-spec/feature_spec.v1.json",
            root / "ml/datasets/registry.json",
            root / "packages/lexicon/data/signs.json",
        )


def load_clips(paths: Paths) -> list[Clip]:
    with open(paths.features / "index.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    clips = {}
    for r in rows:  # later rows win (a re-extracted clip appends a new row)
        clips[r["path"]] = Clip(r["path"], r["dataset"], r["sign_id"], r["label"], r["signer"], int(r["frames"] or 0), int(r["hand_frames"] or 0))
    return [c for c in clips.values() if (paths.features / c.path).exists()]


def training_datasets(paths: Paths) -> set[str]:
    """Only licence-cleared sources (registry role=train and commercial_ok) feed the model."""
    reg = json.loads(paths.registry.read_text(encoding="utf-8"))
    return {d["id"] for d in reg["datasets"] if d["role"] == "train" and d["commercial_ok"]} | {"own"}


def gloss_map(paths: Paths) -> dict[str, str]:
    signs = json.loads(paths.signs.read_text(encoding="utf-8"))["signs"]
    return {"isl_" + s["gloss"].lower().replace("-", "_"): s["gloss"] for s in signs}


def build_vocab(clips: list[Clip], min_clips: int, include_other: bool, tiers: set[int] | None, paths: Paths) -> list[str]:
    """Classes = vocabulary signs with at least `min_clips` usable clips (+ OTHER)."""
    tier_of = {}
    if tiers:
        for s in json.loads(paths.signs.read_text(encoding="utf-8"))["signs"]:
            tier_of["isl_" + s["gloss"].lower().replace("-", "_")] = s["tier"]
    counts = Counter(c.sign_id for c in clips if c.sign_id)
    classes = sorted(s for s, n in counts.items() if n >= min_clips and (not tiers or tier_of.get(s) in tiers))
    if include_other and any(not c.sign_id for c in clips):
        classes.append(OTHER)
    return classes


def assign_classes(clips: list[Clip], classes: list[str]) -> list[Clip]:
    keep = []
    cset = set(classes)
    for c in clips:
        if c.sign_id in cset:
            c.cls = c.sign_id
        elif not c.sign_id and OTHER in cset and c.dataset == "isl_common_phrases":
            c.cls = OTHER  # unrelated isolated words; sentence-level clips (ISL-CSLTR) are not isolated negatives
        else:
            # Vocabulary signs below min_clips are dropped, never labelled OTHER: that would teach
            # the model a real sign is "not a sign".
            continue
        keep.append(c)
    return keep


def make_splits(clips: list[Clip], seed: int, val_frac: float, test_frac: float) -> tuple[dict[str, list[str]], str]:
    """
    Signer-independent when possible: our own recordings ("own" dataset, real signer IDs) provide the test set.
    Without them, falls back to a per-class clip-level split and says so: those numbers overestimate real accuracy.
    """
    rng = random.Random(seed)
    own_signers = sorted({c.signer for c in clips if c.dataset == "own" and c.signer})
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    if len(own_signers) >= 3:
        rng.shuffle(own_signers)
        n_test = max(2, round(len(own_signers) * 0.3))
        test_s, val_s = set(own_signers[:n_test]), {own_signers[n_test]}
        for c in clips:
            if c.dataset == "own" and c.signer in test_s:
                split["test"].append(c.path)
            elif c.dataset == "own" and c.signer in val_s:
                split["val"].append(c.path)
            else:
                split["train"].append(c.path)
        mode = f"signer-independent (test signers: {sorted(test_s)})"
    else:
        by_cls: dict[str, list[Clip]] = defaultdict(list)
        for c in clips:
            by_cls[c.cls].append(c)
        for cls, cs in by_cls.items():
            rng.shuffle(cs)
            n = len(cs)
            nt, nv = max(1, round(n * test_frac)), max(1, round(n * val_frac))
            split["test"] += [c.path for c in cs[:nt]]
            split["val"] += [c.path for c in cs[nt : nt + nv]]
            split["train"] += [c.path for c in cs[nt + nv :]]
        mode = "CLIP-LEVEL, NOT signer-independent (no own recordings yet): accuracy will be optimistic"
    return split, mode


# ---------------------------------------------------------------- preprocessing


def block_flags(mask: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Per-frame presence flag for each feature block (T, n_blocks), from the first channel of each block."""
    return np.stack([mask[:, s] for s, _ in spec.layout.values()], axis=1).astype(np.float32)


def load_clip(path: Path, spec: FeatureSpec) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(path)
    v, m = z["values"].astype(np.float32), z["mask"].astype(bool)
    if v.shape[1] != spec.dim:
        raise ValueError(f"{path}: feature dim {v.shape[1]} != spec {spec.dim}")
    v[~m] = 0.0
    return v, m


def trim_to_hands(v: np.ndarray, m: np.ndarray, spec: FeatureSpec, margin: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Drop leading/trailing frames with no hands (title cards, rest pose). Clips with no hands are kept whole."""
    l0, r0 = spec.layout["left_hand"][0], spec.layout["right_hand"][0]
    hands = np.nonzero(m[:, l0] | m[:, r0])[0]
    if len(hands) == 0:
        return v, m
    a, b = max(0, hands[0] - margin), min(len(v), hands[-1] + 1 + margin)
    return v[a:b], m[a:b]


def resample(v: np.ndarray, m: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear time resampling of values; nearest-frame for the mask."""
    T = len(v)
    if T == length:
        return v, m
    pos = np.linspace(0, T - 1, length)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0)[:, None]
    both = m[i0] & m[i1]
    out = np.where(both, v[i0] * (1 - w) + v[i1] * w, np.where(w < 0.5, v[i0], v[i1]))
    mk = np.where(w < 0.5, m[i0], m[i1])
    return out.astype(np.float32), mk


@dataclass
class Augment:
    stretch: tuple[float, float] = (0.8, 1.25)
    frame_drop: float = 0.1
    noise: float = 0.01
    scale: tuple[float, float] = (0.9, 1.1)
    shift: float = 0.1
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())

    def __call__(self, v: np.ndarray, m: np.ndarray, spec: FeatureSpec) -> tuple[np.ndarray, np.ndarray]:
        r = self._rng
        T = len(v)
        if T > 4 and self.frame_drop:
            keep = r.random(T) > self.frame_drop
            keep[[0, -1]] = True
            v, m = v[keep], m[keep]
        new_len = max(4, int(round(len(v) * r.uniform(*self.stretch))))
        v, m = resample(v, m, new_len)
        v = v.copy()
        # Spatial: same scale/shift for x,y of every absolute-coordinate block (pose stride 4, hands/face stride 3).
        s = r.uniform(*self.scale)
        dx, dy = r.uniform(-self.shift, self.shift, 2)
        for block, stride in (("pose", 4), ("left_hand", 3), ("right_hand", 3), ("face", 3)):
            a, n = spec.layout[block]
            xs, ys = slice(a, a + n, stride), slice(a + 1, a + n, stride)
            v[:, xs] = v[:, xs] * s + dx
            v[:, ys] = v[:, ys] * s + dy
        for block in ("hand_to_face_dist", "hand_to_chest_dist", "velocity"):
            a, n = spec.layout[block]
            v[:, a : a + n] *= s
        v += r.normal(0, self.noise, v.shape).astype(np.float32)
        v[~m] = 0.0
        return v, m


class ClipDataset(Dataset):
    """Preloads every clip (a few hundred MB as float16) so Colab data loading is never the bottleneck."""

    def __init__(self, clips: list[Clip], paths: Paths, spec: FeatureSpec, classes: list[str], max_len: int, augment: Augment | None):
        self.spec, self.max_len, self.augment = spec, max_len, augment
        self.class_index = {c: i for i, c in enumerate(classes)}
        self.items = []
        for c in clips:
            v, m = load_clip(paths.features / c.path, spec)
            v, m = trim_to_hands(v, m, spec)
            self.items.append((v.astype(np.float16), m, self.class_index[c.cls], c.path))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        v, m, y, path = self.items[i]
        v = v.astype(np.float32)
        if self.augment:
            v, m = self.augment(v, m, self.spec)
        if len(v) > self.max_len:
            v, m = resample(v, m, self.max_len)
        x = np.concatenate([v, block_flags(m, self.spec)], axis=1)
        return torch.from_numpy(x), y


def collate(batch):
    """Pad to the longest clip in the batch; returns x (B,T,D), valid (B,T) bool, y (B,)."""
    T = max(x.shape[0] for x, _ in batch)
    D = batch[0][0].shape[1]
    x = torch.zeros(len(batch), T, D)
    valid = torch.zeros(len(batch), T, dtype=torch.bool)
    for i, (xi, _) in enumerate(batch):
        x[i, : len(xi)] = xi
        valid[i, : len(xi)] = True
    return x, valid, torch.tensor([y for _, y in batch])


def input_dim(spec: FeatureSpec) -> int:
    return spec.dim + len(spec.layout)
