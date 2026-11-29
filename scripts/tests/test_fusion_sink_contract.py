"""Hermetic contract test: ADR-063 sensor fusion -> Neo4j sensing MCP sink.

The mmWave + WiFi-CSI fusion bridge (``scripts/mmwave_fusion_bridge.py``) emits
fused vitals (heart rate, breathing rate, presence).  The room-scoped Neo4j
sensing MCP server (``v2/crates/wifi-densepose-sensing-server/src/bin/sensing-mcp.rs``)
reads those exact fields back out of ``SensingEvent``/``HAS_VITALS`` nodes via
its ``latest_event`` tool.  This is the hand-off between the two components;
until now nothing pinned it.

This test keeps the hand-off verified WITHOUT a Neo4j instance, a serial port,
a network socket, or even pyserial installed: ``serial`` is stubbed in
``sys.modules`` while the bridge is loaded from source, and the sink's Cypher
projection is read as plain text.  Drift on either side (a renamed sensor
field, or a dropped Cypher alias) fails here.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_PATH = REPO_ROOT / "scripts" / "mmwave_fusion_bridge.py"
SINK_PATH = (
    REPO_ROOT
    / "v2"
    / "crates"
    / "wifi-densepose-sensing-server"
    / "src"
    / "bin"
    / "sensing-mcp.rs"
)

# Fused snapshot key -> the alias the sensing MCP sink projects in
# ``latest_event``.  This mapping IS the contract under test.
FUSION_TO_SINK = {
    "hr": "v.heart_rate AS heart_rate",
    "br": "v.breathing_rate AS breathing_rate",
    "presence": "e.presence AS presence",
}


@pytest.fixture(scope="module")
def sink_source() -> str:
    assert SINK_PATH.is_file(), f"missing sensing MCP sink: {SINK_PATH}"
    return SINK_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def bridge():
    """Load the fusion bridge without importing/needing real pyserial."""
    spec = importlib.util.spec_from_file_location("mmwave_fusion_bridge", BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    had_serial = "serial" in sys.modules
    saved_serial = sys.modules.get("serial")
    sys.modules["serial"] = types.ModuleType("serial")  # serial.Serial unused at import
    try:
        spec.loader.exec_module(module)
    finally:
        if had_serial:
            sys.modules["serial"] = saved_serial
        else:
            sys.modules.pop("serial", None)
    return module


def test_fusion_state_emits_the_vitals_fields_the_sink_reads(bridge):
    state = bridge.SensorState()
    state.update(heart_rate=72.0, breathing_rate=16.0, presence=True)

    snapshot = state.snapshot()
    for fused_key in FUSION_TO_SINK:
        assert fused_key in snapshot, f"fusion bridge no longer emits {fused_key!r}"
    assert snapshot["hr"] == pytest.approx(72.0)
    assert snapshot["br"] == pytest.approx(16.0)
    assert snapshot["presence"] is True


def test_sensing_mcp_sink_projects_the_fused_fields(sink_source: str):
    for fused_key, cypher_alias in FUSION_TO_SINK.items():
        assert cypher_alias in sink_source, (
            f"sensing MCP sink no longer projects fused field {fused_key!r} "
            f"(expected {cypher_alias!r} in latest_event)"
        )


def test_mmwave_parsers_feed_the_fused_vitals_fields(bridge):
    """The mmWave ESPHome log parsers still populate the fields sent to the sink."""
    hr = bridge.RE_HR.search("[mmwave] 'Real-time heart rate': 73.5 bpm")
    br = bridge.RE_BR.search("[mmwave] 'Real-time respiratory rate': 17.0")
    presence = bridge.RE_PRESENCE.search("[mmwave] 'Person Information': state ON")
    assert hr and float(hr.group(1)) == pytest.approx(73.5)
    assert br and float(br.group(1)) == pytest.approx(17.0)
    assert presence and presence.group(1).upper() == "ON"


def test_missing_or_null_vitals_are_not_fabricated_across_the_handoff(bridge, sink_source: str):
    """Absent vitals stay absent — neither side invents a BPM.

    When fusion has no reading (``None``), ``snapshot()`` must carry the
    ``None`` through instead of coercing it to a number.  On the sink side
    ``latest_event`` reads vitals with ``OPTIONAL MATCH`` and projects the raw
    ``v.*`` aliases, while ``bolt_to_json`` maps a Bolt NULL to JSON null.  An
    event with no ``HAS_VITALS`` node therefore comes back with null vitals,
    never a fabricated 0/default: drifting to a mandatory MATCH, a
    ``COALESCE(..., 0)`` default, or a non-null Bolt mapping breaks this.
    """
    # Fusion: an explicitly missing reading is preserved, never coerced to 0.
    state = bridge.SensorState()
    state.update(heart_rate=None, breathing_rate=None)
    snapshot = state.snapshot()
    assert snapshot["hr"] is None, "fusion fabricated a heart rate from a null reading"
    assert snapshot["br"] is None, "fusion fabricated a breathing rate from a null reading"

    # Isolate the ``latest_event`` tool body (plain-text sink source; no Neo4j).
    start = sink_source.index("let latest_event = ")
    end = sink_source.index('.with_description("Get the latest event', start)
    latest_event = sink_source[start:end]

    # An event with no HAS_VITALS node must still be returned, with null vitals.
    assert "OPTIONAL MATCH (e)-[:HAS_VITALS]->(v)" in latest_event, (
        "latest_event must not drop events whose vitals are missing"
    )
    for fused_key, cypher_alias in FUSION_TO_SINK.items():
        if fused_key == "presence":
            continue  # presence lives on the event, not the vitals node
        assert cypher_alias in latest_event, f"latest_event no longer projects {fused_key!r}"
    assert "COALESCE" not in latest_event.upper(), (
        "latest_event fabricated a default vital value (COALESCE)"
    )
    assert "BoltType::Null(_) => Value::Null" in sink_source, (
        "Bolt NULL must cross the wire as JSON null, not a fabricated value"
    )
