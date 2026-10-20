"""Pack everything Colab needs into one zip: training code, feature spec, dataset registry, vocabulary and features.

    python ml/train/make_bundle.py --data D:/mudraai-data            # → D:/mudraai-data/colab/MudraAI.zip

Upload the zip to Google Drive at MyDrive/MudraAI/MudraAI.zip, then run ml/notebooks/train_recogniser.ipynb.
Raw videos are never included: only landmark features (a few hundred MB).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    features = a.data / "features"
    if not (features / "index.csv").exists():
        raise SystemExit(f"{features / 'index.csv'} not found: run the extraction first")
    out = a.out or a.data / "colab" / "MudraAI.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    files: list[tuple[Path, str]] = [
        (REPO / "packages/feature-spec/feature_spec.v1.json", "feature_spec.v1.json"),
        (REPO / "ml/datasets/registry.json", "registry.json"),
        (REPO / "packages/lexicon/data/signs.json", "signs.json"),
        (REPO / "ml/train/requirements.txt", "requirements.txt"),
    ]
    files += [(p, f"mudra_train/{p.name}") for p in sorted((REPO / "ml/train/mudra_train").glob("*.py"))]
    files += [(features / "index.csv", "features/index.csv")]
    npz = sorted(features.rglob("*.npz"))
    files += [(p, "features/" + p.relative_to(features).as_posix()) for p in npz]

    tmp = out.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src, arc in files:
            z.write(src, arc)
    tmp.replace(out)
    print(f"{out}: {len(npz)} clips, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
