"""Train → evaluate → export the isolated-sign recogniser.

    python -m mudra_train.train --root /content/MudraAI --out /content/drive/MyDrive/MudraAI/runs/run1

Re-running with the same --out resumes from the last checkpoint (Colab disconnects are expected).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import OTHER, Augment, ClipDataset, Paths, assign_classes, build_vocab, collate, gloss_map, input_dim, load_clips, make_splits, training_datasets
from .evaluate import metrics, predict, save_confusion_png, write_report
from .export import benchmark, check_parity, export_onnx, write_labels
from .model import SignRecognizer, count_params
from .spec import load_spec


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="Colab bundle folder, or the repo root when running locally")
    p.add_argument("--features", type=Path, help="override the features folder (default: <root>/features)")
    p.add_argument("--out", type=Path, required=True, help="run folder: checkpoints, metrics, model.onnx")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=96, help="frames; longer clips are time-resampled down")
    p.add_argument("--min-clips", type=int, default=12, help="a sign needs this many clips to become a class (INCLUDE has 14-22 per sign)")
    p.add_argument("--tiers", type=str, default="1,2", help="vocabulary tiers to include, e.g. '1'")
    p.add_argument("--no-other", action="store_true", help="do not train an 'other / not a sign' class")
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit-steps", type=int, default=0, help="smoke test: stop each epoch after N steps")
    return p.parse_args(argv)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def data_report(clips, classes) -> str:
    by = defaultdict(Counter)
    for c in clips:
        by[c.cls][c.dataset] += 1
    lines = [f"{'class':<20}{'total':>7}  per dataset"]
    for cls in classes:
        lines.append(f"{cls:<20}{sum(by[cls].values()):>7}  " + ", ".join(f"{d}={n}" for d, n in sorted(by[cls].items())))
    return "\n".join(lines)


def main(argv=None) -> None:
    a = parse_args(argv)
    seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    paths = Paths.resolve(a.root, a.features)
    spec = load_spec(paths.spec)
    glosses = gloss_map(paths)

    # ---- data
    allowed = training_datasets(paths)
    all_clips = load_clips(paths)
    clips = [c for c in all_clips if c.dataset in allowed]
    skipped = Counter(c.dataset for c in all_clips if c.dataset not in allowed)
    tiers = {int(t) for t in a.tiers.split(",") if t}
    classes = build_vocab(clips, a.min_clips, not a.no_other, tiers, paths)
    clips = assign_classes(clips, classes)
    print(f"device={device} · feature_spec={spec.version} · {len(clips)} clips · {len(classes)} classes")
    if skipped:
        print(f"not used for training (registry role/licence): {dict(skipped)}")
    report = data_report(clips, classes)
    print(report)
    (a.out / "data_report.txt").write_text(report, encoding="utf-8")

    split_path = a.out / "splits.json"
    if split_path.exists():  # resume: keep the exact same split
        saved = json.loads(split_path.read_text(encoding="utf-8"))
        split, mode = saved["split"], saved["mode"]
        if saved["classes"] != classes:
            raise SystemExit("class list changed since this run started; use a new --out folder")
    else:
        split, mode = make_splits(clips, a.seed, val_frac=0.15, test_frac=0.15)
        split_path.write_text(json.dumps({"mode": mode, "classes": classes, "split": split}, indent=1), encoding="utf-8")
    print(f"split: {mode} · train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}")

    by_path = {c.path: c for c in clips}
    sets = {k: [by_path[p] for p in v if p in by_path] for k, v in split.items()}
    ds_train = ClipDataset(sets["train"], paths, spec, classes, a.max_len, Augment())
    ds_val = ClipDataset(sets["val"], paths, spec, classes, a.max_len, None)
    ds_test = ClipDataset(sets["test"], paths, spec, classes, a.max_len, None)
    dl = lambda ds, shuffle: DataLoader(ds, batch_size=a.batch, shuffle=shuffle, collate_fn=collate, num_workers=a.workers, persistent_workers=a.workers > 0, drop_last=shuffle and len(ds) > a.batch)
    dl_train, dl_val, dl_test = dl(ds_train, True), dl(ds_val, False), dl(ds_test, False)

    # Class weights ~ 1/sqrt(freq): INCLUDE has far more clips per sign than our own recordings.
    freq = Counter(c.cls for c in sets["train"])
    w = torch.tensor([1 / math.sqrt(max(freq[c], 1)) for c in classes])
    w = w / w.mean()

    # ---- model
    in_dim = input_dim(spec)
    model = SignRecognizer(in_dim, len(classes), dim=a.dim).to(device)
    print(f"model: {count_params(model) / 1e6:.2f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = max(1, a.limit_steps or len(dl_train))
    total = a.epochs * steps_per_epoch
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    loss_fn = torch.nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    start, best = 0, -1.0
    ckpt_path = a.out / "ckpt.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start} (best val top-1 {best:.3f})")

    # ---- train
    for epoch in range(start, a.epochs):
        model.train()
        t0, seen, loss_sum, correct = time.time(), 0, 0.0, 0
        for step, (x, valid, y) in enumerate(dl_train):
            if a.limit_steps and step >= a.limit_steps:
                break
            x, valid, y = x.to(device), valid.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x, valid)
                loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            seen += len(y)
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
        vl, vy = predict(model, dl_val, device)
        val_top1 = float((vl.argmax(1) == vy).mean()) if len(vy) else 0.0
        improved = val_top1 > best
        if improved:
            best = val_top1
            torch.save(model.state_dict(), a.out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch, "best": best}, ckpt_path)
        print(f"epoch {epoch + 1:>3}/{a.epochs}  loss {loss_sum / max(seen, 1):.3f}  train {correct / max(seen, 1):.3f}  val {val_top1:.3f}{'  *' if improved else ''}  ({time.time() - t0:.0f}s)")

    # ---- evaluate best weights
    model.load_state_dict(torch.load(a.out / "best.pt", map_location=device))
    labels = [c if c == OTHER else glosses.get(c, c) for c in classes]
    result = {"split_mode": mode, "classes": classes, "params": count_params(model), "feature_spec": spec.version, "args": {k: str(v) for k, v in vars(a).items()}}
    for name, loader in (("val", dl_val), ("test", dl_test)):
        lg, yy = predict(model, loader, device)
        m = metrics(lg, yy, classes)
        result[name] = m
        save_confusion_png(m["confusion"], labels, a.out / f"confusion_{name}.png", f"{name} · top-1 {m['top1']:.3f} · {mode[:60]}")
        print(f"{name}: top-1 {m['top1']:.3f} · top-3 {m['top3']:.3f}" + (f" · other rejected {m['other_rejection_rate']:.3f} · signs wrongly rejected {m['false_rejection_rate']:.3f}" if m.get("other_rejection_rate") is not None else ""))

    # ---- export
    onnx_path = a.out / "model.onnx"
    export_onnx(model, in_dim, onnx_path)
    result["onnx_parity_max_abs_diff"] = check_parity(model, onnx_path, in_dim)
    result["latency"] = benchmark(onnx_path, in_dim)
    write_labels(a.out / "labels.json", classes, glosses, spec.version, in_dim, a.max_len, spec.blocks)
    write_report(a.out, result)
    write_model_card(a.out, result, paths, sorted(allowed & {c.dataset for c in clips}))
    print(f"exported {onnx_path} · parity {result['onnx_parity_max_abs_diff']:.1e} · CPU p95 {result['latency']['p95_ms']:.1f} ms")
    gate(result)


def gate(r: dict) -> None:
    """Promotion targets from docs/TRAINING.md §1. Printed, not enforced: the team decides with the full picture."""
    t = r["test"]
    checks = [
        ("test top-1 ≥ 0.85", t["top1"] is not None and t["top1"] >= 0.85),
        ("test top-3 ≥ 0.95", t["top3"] is not None and t["top3"] >= 0.95),
        ("other rejected ≥ 0.90", t.get("other_rejection_rate") is None or t["other_rejection_rate"] >= 0.90),
        ("CPU p95 ≤ 15 ms", r["latency"]["p95_ms"] <= 15),
        ("signer-independent test", r["split_mode"].startswith("signer-independent")),
    ]
    print("\npromotion gate:")
    for name, ok in checks:
        print(f"  [{'x' if ok else ' '}] {name}")
    print("  → " + ("PROMOTE" if all(ok for _, ok in checks) else "do not promote yet"))


def write_model_card(out: Path, r: dict, paths: Paths, datasets: list[str]) -> None:
    reg = {d["id"]: d for d in json.loads(paths.registry.read_text(encoding="utf-8"))["datasets"]}
    lines = [
        "# MudraAI isolated-sign recogniser",
        "",
        f"- Feature spec: `{r['feature_spec']}` · parameters: {r['params']:,} · classes: {len(r['classes'])}",
        f"- Split: **{r['split_mode']}**",
        f"- Test top-1 {r['test']['top1']:.3f}, top-3 {r['test']['top3']:.3f} · CPU p95 {r['latency']['p95_ms']:.1f} ms",
        "",
        "## Training data and attribution",
        "",
        *[f"- {reg[d]['name']} ({reg[d]['licence'].split(':')[0]}), {reg[d]['url'] or 'own consented recordings'}" for d in datasets if d in reg],
        "",
        "## Architecture",
        "",
        "Adapted from the Google ISLR 2023 1st-place solution by Hoyeol Sohn (hoyso48), MIT License, Copyright (c) 2023 hoyso48.",
        "",
        "## Limits",
        "",
        "Recognises isolated signs from the demo vocabulary only. Not a replacement for an ISL interpreter.",
    ]
    (out / "model_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
