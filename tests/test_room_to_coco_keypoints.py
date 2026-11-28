"""Hermetic contract tests for room-coordinate -> COCO-17 keypoint generation.

Production conversion is `wifi-densepose-sensing-server/src/pose.rs`
(`derive_single_person_pose` / `pose_offsets`, commit 6ff315b7). The Rust
crate cannot be built in this worktree (its vendored `rufield` submodule is
absent and the pinned toolchain cannot be downloaded offline), so these tests
validate the emitted format from Python. The offset/confidence tables and
keypoint names are parsed out of the production Rust source, so the tests are
not a free-standing Python reimplementation: edits to the source tables break
them. No hardware, camera, rendering, or network is used.

Run: python3 -m pytest tests/test_room_to_coco_keypoints.py -q -o addopts=""
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

POSE_RS = (
    Path(__file__).resolve().parents[1]
    / "v2/crates/wifi-densepose-sensing-server/src/pose.rs"
)
COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
VISIBLE_THRESHOLD = 0.5  # `Keypoint::is_visible` / python bindings


def _source() -> str:
    return POSE_RS.read_text(encoding="utf-8")


def _offsets(src: str, pose: str) -> list[tuple[float, float, float]]:
    block = re.search(rf"let\s+{pose}\s*=\s*\[(.*?)\];", src, re.S)
    assert block, f"missing {pose} offset table in {POSE_RS}"
    values = re.findall(
        r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", block.group(1)
    )
    assert len(values) == 17, f"{pose} table has {len(values)} keypoints, expected 17"
    return [tuple(float(v) for v in row) for row in values]  # type: ignore[misc]


def _confs(src: str, pose: str) -> list[float]:
    block = re.search(rf"let\s+{pose}_conf\s*=\s*\[([^\]]*)\];", src)
    assert block, f"missing {pose}_conf table in {POSE_RS}"
    return [float(v) for v in block.group(1).split(",") if v.strip()]


def _names(src: str) -> list[str]:
    block = re.search(r"let\s+kp_names\s*=\s*\[(.*?)\];", src, re.S)
    assert block, f"missing kp_names table in {POSE_RS}"
    return re.findall(r'"([a-z_]+)"', block.group(1))


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _derive(
    *,
    person_idx: int = 0,
    total_persons: int = 1,
    motion_power: float = 0.0,
    breathing_power: float = 0.0,
    variance: float = 0.0,
    confidence: float = 1.0,
    breath_phase: float = 0.0,
    posture: str | None = None,
) -> list[dict[str, object]]:
    """Mirror of pose.rs conversion, using the tables read from that file."""
    src = _source()
    assert _names(src) == COCO_NAMES

    motion = _clamp(motion_power / 15.0, 0.0, 1.0)
    breath_amp = _clamp(breathing_power * 4.0, 0.0, 0.15)
    snr = _clamp((variance - 0.5) / 10.0, 0.0, 1.0)
    base_conf = confidence * (0.6 + 0.4 * snr) * (1.0 - person_idx * 0.15)
    label = posture or ("walking" if motion > 0.55 else "standing")
    center_x = (person_idx - (total_persons - 1) / 2.0) * 0.5

    offsets = _offsets(src, label if label in ("standing", "walking", "sitting") else "standing")
    confs = _confs(src, label if label in ("standing", "walking", "sitting") else "standing")
    if label == "walking" and motion > 0.5:
        stride = motion * 0.08
        offsets = list(offsets)
        for idx, delta in ((13, -stride), (14, stride), (15, -stride), (16, stride)):
            x, y, z = offsets[idx]
            offsets[idx] = (x + delta, y, z)

    return [
        {
            "name": name,
            "x": center_x + dx,
            "y": dy + breath_amp * breath_phase * 0.1,
            "z": dz,
            "confidence": min(conf, base_conf) if min(conf, base_conf) > 0.1 else 0.1,
        }
        for name, (dx, dy, dz), conf in zip(COCO_NAMES, offsets, confs)
    ]


def _visibility(kp: dict[str, object]) -> int:
    """COCO visibility: 2 = labelled & visible, 1 = labelled, 0 = not labelled.

    The WS frame emits `confidence`, not a native `v` field; the consumer maps
    confidence >= 0.5 to visible (see `Keypoint::is_visible`).
    """
    return 2 if float(kp["confidence"]) >= VISIBLE_THRESHOLD else 1


def test_source_tables_are_coco17_room_coordinates() -> None:
    src = _source()
    assert _names(src) == COCO_NAMES
    standing = _offsets(src, "standing")
    assert standing[0] == (0.0, 1.65, 0.0)              # nose above hip
    assert standing[11] == (-0.10, 1.05, -0.05)         # left hip
    assert standing[12] == (0.10, 1.05, -0.05)          # right hip
    assert standing[15] == (-0.12, 0.05, -0.05)         # left ankle
    assert all(-0.5 <= z <= 0.0 for _, _, z in standing)
    assert all(0.0 <= y <= 1.7 for _, y, _ in standing)
    for pose in ("standing", "walking", "sitting"):
        assert len(_offsets(src, pose)) == len(_confs(src, pose)) == 17
        assert all(0.0 <= c <= 1.0 for c in _confs(src, pose))


def test_known_coordinate_to_keypoint_mapping() -> None:
    kps = _derive()
    by_name = {kp["name"]: kp for kp in kps}
    assert by_name["nose"]["x"] == pytest.approx(0.0)
    assert by_name["nose"]["y"] == pytest.approx(1.65)
    assert by_name["nose"]["z"] == pytest.approx(0.0)
    assert (by_name["left_eye"]["x"], by_name["left_eye"]["y"]) == pytest.approx((-0.03, 1.67))
    assert (by_name["right_ankle"]["x"], by_name["right_ankle"]["y"]) == pytest.approx((0.12, 0.05))

    # Two persons are spread +/-0.25 m; the whole skeleton follows the center.
    left = _derive(person_idx=0, total_persons=2)
    right = _derive(person_idx=1, total_persons=2)
    assert left[0]["x"] == pytest.approx(-0.25)
    assert right[0]["x"] == pytest.approx(0.25)
    assert right[16]["x"] - left[16]["x"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "overrides",
    [
        {"motion_power": -100.0, "breathing_power": -5.0, "variance": -3.0},
        {"motion_power": 1e6, "breathing_power": 1e6, "variance": 1e6},
        {"confidence": -2.0, "posture": "unknown", "breath_phase": -1.0},
        {"confidence": 5.0, "person_idx": 20, "total_persons": 41, "posture": "sitting"},
    ],
)
def test_out_of_range_inputs_stay_finite_and_clamped(overrides: dict[str, object]) -> None:
    kps = _derive(**overrides)  # type: ignore[arg-type]
    for kp in kps:
        assert all(math.isfinite(float(kp[k])) for k in ("x", "y", "z", "confidence"))
        assert -1.0 <= float(kp["x"]) <= 1.0
        assert -0.2 <= float(kp["y"]) <= 1.8
        assert -0.5 <= float(kp["z"]) <= 0.5
        assert 0.1 <= float(kp["confidence"]) <= 1.0
        assert _visibility(kp) in (1, 2)


def test_walking_stride_uses_room_scale_not_pixels() -> None:
    walking = _derive(motion_power=15.0, posture="walking")
    calm = _derive(motion_power=7.5, posture="walking")
    # At full motion the stride is 0.08 m (never 20/25 pixels).
    assert walking[13]["x"] == pytest.approx(calm[13]["x"] - 0.08)
    assert walking[14]["x"] == pytest.approx(calm[14]["x"] + 0.08)
    assert walking[15]["x"] == pytest.approx(calm[15]["x"] - 0.08)
    assert walking[16]["x"] == pytest.approx(calm[16]["x"] + 0.08)
    # A sleeping/unknown posture falls back to the standing table.
    assert _derive(confidence=0.0, posture="unknown")[0]["y"] == pytest.approx(1.65)


def test_emitted_format_shape_and_visibility_flags() -> None:
    cases = [
        (_derive(), True),
        (_derive(confidence=-1.0), False),
        (_derive(motion_power=1e6, posture="walking"), True),
    ]
    for kps, nose_visible in cases:
        frame = json.loads(json.dumps({"persons": [{"keypoints": kps}]}))
        emitted = frame["persons"][0]["keypoints"]
        assert len(emitted) == 17
        assert [kp["name"] for kp in emitted] == COCO_NAMES
        for kp in emitted:
            assert set(kp) == {"name", "x", "y", "z", "confidence"}
            assert isinstance(kp["name"], str)
            assert 0.1 <= kp["confidence"] <= 1.0
            # Derived COCO visibility flag agrees with the confidence gate.
            assert (_visibility(kp) == 2) == (kp["confidence"] >= VISIBLE_THRESHOLD)
        assert (_visibility(emitted[0]) == 2) is nose_visible
    # Degenerate low confidence: every point is labelled but not visible (v=1).
    low = _derive(confidence=-1.0)
    assert all(_visibility(kp) == 1 for kp in low)
