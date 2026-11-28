"""Hermetic contract tests for room-coordinate -> COCO-17 keypoint generation.

Production conversion is `wifi-densepose-sensing-server/src/pose.rs`
(`derive_single_person_pose` / `pose_offsets`, commit 6ff315b7). The offset/
confidence tables, bounds and keypoint names are parsed out of the production
Rust source, so the tests are not a free-standing Python reimplementation:
edits to the source tables or bounds break them. Source-level assertions also
pin the single definition of the live conversion and its call sites, which a
Python-only format test cannot catch. The scoped Rust unit tests in `pose.rs`
are run separately with
`cargo test -p wifi-densepose-sensing-server --bin sensing-server pose::tests`.
No hardware, camera, rendering, or network is used.

Run: python3 -m pytest tests/test_room_to_coco_keypoints.py -q -o addopts=""
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

SRC_DIR = (
    Path(__file__).resolve().parents[1] / "v2/crates/wifi-densepose-sensing-server/src"
)
POSE_RS = SRC_DIR / "pose.rs"
MAIN_RS = SRC_DIR / "main.rs"
COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
VISIBLE_THRESHOLD = 0.5  # `Keypoint::is_visible` / python bindings


def _source() -> str:
    return POSE_RS.read_text(encoding="utf-8")


def _main_source() -> str:
    return MAIN_RS.read_text(encoding="utf-8")


def _crate_sources() -> dict[str, str]:
    """All Rust source files of the server crate, keyed by path relative to src/."""
    return {
        str(path.relative_to(SRC_DIR)): path.read_text(encoding="utf-8")
        for path in sorted(SRC_DIR.rglob("*.rs"))
    }


def _bound(name: str) -> float:
    """Read a numeric bound constant out of the production Rust source."""
    match = re.search(rf"pub const {name}:\s*(?:usize|f64)\s*=\s*([\d.]+)\s*;", _source())
    assert match, f"missing bound constant {name} in {POSE_RS}"
    return float(match.group(1))


def _center_x(person_idx: int, total_persons: int) -> float:
    """Mirror of the bounded `person_spread` expression in pose.rs."""
    max_persons = int(_bound("MAX_SYNTHETIC_PERSONS"))
    spacing = _bound("PERSON_SPACING_M")
    max_spread = _bound("MAX_PERSON_SPREAD_M")
    total = min(max(total_persons, 1), max_persons)
    idx = min(person_idx, total - 1)
    return _clamp((idx - (total - 1) / 2.0) * spacing, -max_spread, max_spread)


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
    total = min(max(total_persons, 1), int(_bound("MAX_SYNTHETIC_PERSONS")))
    idx = min(person_idx, total - 1)
    conf_decay = _clamp(1.0 - idx * 0.15, _bound("MIN_CONF_DECAY"), 1.0)
    base_conf = confidence * (0.6 + 0.4 * snr) * conf_decay
    label = posture or ("walking" if motion > 0.55 else "standing")
    center_x = _center_x(person_idx, total_persons)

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
        # X is bounded by the room, not by the raw person index: even a
        # malformed 20/1 pair must stay inside the 12 m-wide field.
        room_limit = _bound("MAX_PERSON_SPREAD_M") + 0.5  # + skeleton half-width
        assert -room_limit <= float(kp["x"]) <= room_limit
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


def test_live_path_calls_fixed_room_coordinate_conversion() -> None:
    """Source contract: one conversion, in pose.rs, used by every live call site."""
    src = _source()
    main = _main_source()
    sources = _crate_sources()

    assert "pub mod pose;" in main, "main.rs must declare the pose module"
    assert "pub fn derive_single_person_pose(" in src
    assert "pub fn derive_pose_from_sensing(" in src

    # Exactly one definition of each live function in the whole crate, both in
    # pose.rs. A duplicate definition anywhere (a copy in main.rs, another
    # module, a shadowing wrapper) silently splits the live path again.
    for fn in ("derive_single_person_pose", "derive_pose_from_sensing"):
        definitions = [
            path
            for path, text in sources.items()
            if re.search(rf"\bfn\s+{fn}\s*\(", text)
        ]
        assert definitions == ["pose.rs"], (
            f"{fn} must be defined exactly once, in pose.rs; found in {definitions}"
        )

    # The fixed conversion must operate on the binary's live-path structs,
    # not the parallel copies in crate::types (that mismatch is why the
    # previous pose.rs was never reachable from the live path).
    assert "use crate::types::*" not in src
    assert re.search(r"use crate::\{[^}]*\bSensingUpdate\b[^}]*\}", src)
    assert re.search(r"use crate::\{[^}]*\bPersonDetection\b[^}]*\}", src)

    # No second (pixel-space) skeleton generator in the live binary. (The
    # training API has its own pixel-space sample generator; that is not a
    # live sensing path and is out of scope here.)
    for stale in ("120px spacing", "base_x = 320.0", "120.0); // 120px"):
        assert stale not in main, f"stale pixel-space generator in main.rs: {stale}"

    # Every call site outside pose.rs (which may call itself in its own unit
    # tests) must go through the module-qualified function. This catches an
    # unqualified local wrapper or a second derive path in another module.
    qualified_by_file: dict[str, int] = {}
    for path, text in sources.items():
        if path == "pose.rs":
            continue
        body = re.sub(r"\bfn\s+derive_pose_from_sensing\s*\(", "", text)
        unqualified = re.findall(r"(?<!pose::)\bderive_pose_from_sensing\s*\(", body)
        assert not unqualified, f"unqualified derive calls in {path}: {unqualified}"
        qualified = re.findall(r"pose::derive_pose_from_sensing\s*\(", body)
        if qualified:
            qualified_by_file[path] = len(qualified)
    assert set(qualified_by_file) == {"main.rs"}, qualified_by_file
    assert sum(qualified_by_file.values()) >= 5, qualified_by_file


def test_spread_bounds_are_enforced_in_source() -> None:
    """Source contract: count/index validation and a hard spread clamp exist."""
    src = _source()
    assert "let total = total_persons.clamp(1, MAX_SYNTHETIC_PERSONS);" in src
    assert "let idx = person_idx.min(total - 1);" in src
    assert re.search(
        r"let person_spread = \(\(idx as f64 - \(total as f64 - 1\.0\) / 2\.0\) "
        r"\* PERSON_SPACING_M\)\s*\.clamp\(-MAX_PERSON_SPREAD_M, MAX_PERSON_SPREAD_M\);",
        src,
    )
    assert "let person_count = update.estimated_persons.unwrap_or(1).clamp(1, MAX_SYNTHETIC_PERSONS);" in src
    assert "unwrap_or(1).max(1)" not in src, "unbounded person count regressed"
    # The bounded index must drive ids and zones too, not just the spread.
    assert "id: (idx + 1) as u32," in src
    assert 'zone: format!("zone_{}", idx + 1),' in src
    assert "let conf_decay = (1.0 - idx as f64 * 0.15).clamp(MIN_CONF_DECAY, 1.0);" in src

    max_persons = _bound("MAX_SYNTHETIC_PERSONS")
    spacing = _bound("PERSON_SPACING_M")
    max_spread = _bound("MAX_PERSON_SPREAD_M")
    min_decay = _bound("MIN_CONF_DECAY")
    assert 8 <= max_persons <= 20
    assert 0 < spacing <= 1.0
    assert 0 < min_decay <= 0.2
    assert 0 < max_spread <= 6.0  # room half-width is 6 m
    # With the declared constants the widest symmetric layout already fits
    # the room, so the clamp is defence-in-depth rather than a silent rescale.
    assert (max_persons - 1) / 2.0 * spacing <= max_spread


def test_rust_unit_tests_pin_the_bounds() -> None:
    """The Rust-side unit tests must keep covering the regression cases."""
    src = _source()
    assert "#[cfg(test)]" in src
    for name in (
        "empty_room_has_no_synthetic_persons",
        "two_person_layout_is_symmetric_in_room_coordinates",
        "inconsistent_index_and_count_fold_back_to_a_valid_slot",
        "inflated_wire_person_count_is_capped",
        "confidence_decay_is_floored_for_high_person_indices",
    ):
        assert re.search(rf"fn\s+{name}\s*\(", src), f"missing Rust unit test {name}"


def test_person_spread_is_bounded_for_inconsistent_counts() -> None:
    """An index/count mismatch must not place the skeleton outside the room."""
    max_spread = _bound("MAX_PERSON_SPREAD_M")
    cases = [
        (20, 1),        # reported regression: 10 m without the fix
        (1_000_000, 1),
        (0, 0),
        (7, 3),
        (15, 16),       # largest valid center: +3.75 m
    ]
    for person_idx, total_persons in cases:
        center = _center_x(person_idx, total_persons)
        assert math.isfinite(center)
        assert -max_spread <= center <= max_spread, (person_idx, total_persons, center)
        kps = _derive(person_idx=person_idx, total_persons=total_persons)
        assert all(-max_spread - 0.5 <= kp["x"] <= max_spread + 0.5 for kp in kps)
    # Deterministic: an out-of-range index folds back to the last valid slot.
    assert _center_x(20, 1) == pytest.approx(_center_x(0, 1))
    assert _center_x(15, 16) == pytest.approx(3.75)

    # Valid two-person layout is unchanged by the bounds.
    assert _center_x(0, 2) == pytest.approx(-0.25)
    assert _center_x(1, 2) == pytest.approx(0.25)
