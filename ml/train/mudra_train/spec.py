"""Feature layout from feature_spec.v1.json, computed exactly as packages/feature-spec/src/encode.ts does."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FeatureSpec:
    version: str
    target_fps: int
    dim: int
    layout: dict[str, tuple[int, int]]  # block -> (start, length)

    @property
    def blocks(self) -> list[str]:
        return list(self.layout)


def load_spec(path: Path) -> FeatureSpec:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    pts = spec["points"]
    face_points = len(pts["face"]["pairs"]) * 2 + len(pts["face"]["midline"])
    sizes = {
        "pose": len(pts["pose"]["indices"]) * 4,
        "left_hand": 21 * 3,
        "right_hand": 21 * 3,
        "face": face_points * 3,
        "face_blendshapes": len(pts["face_blendshapes"]),
        "hand_rel_wrist": 2 * 21 * 3,
        "hand_to_face_dist": 2,
        "hand_to_chest_dist": 2,
        "velocity": 6,
    }
    layout, o = {}, 0
    for k in spec["layout_order"]:
        layout[k] = (o, sizes[k])
        o += sizes[k]
    return FeatureSpec(version=spec["version"], target_fps=spec["target_fps"], dim=o, layout=layout)
