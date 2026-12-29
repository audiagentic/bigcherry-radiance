#!/usr/bin/env python3
"""Card-free C++/Python recorder-snapshot-v1 compatibility test."""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tools"))
from bigcherry.core.recorder import validate_snapshot, worst_case_serialized_size


def main(executable: str) -> None:
    result = subprocess.run([executable, "--emit"], capture_output=True, text=True, check=True)
    raw_lines = result.stdout.splitlines()
    snapshots = [validate_snapshot(line) for line in raw_lines]
    assert len(snapshots) == 6, result.stdout
    bound = int(result.stderr.strip().removeprefix("bound="))
    assert bound == worst_case_serialized_size(snapshots[0]), (
        bound, worst_case_serialized_size(snapshots[0])
    )
    for index, (raw, snap) in enumerate(zip(raw_lines, snapshots), start=1):
        assert snap["recorder_schema"] == 1
        assert snap["engine_instance"] == 17
        assert snap["process"]["generation"] == 2
        assert snap["process"]["model_instance"] == "ModelA"
        assert snap["process"]["clock_domain"] == "steady"
        assert snap["capture"]["sequence"] == index
        assert (snap["process"]["start_mono_ns"]
                <= snap["capture"]["start_mono_ns"]
                <= snap["capture"]["end_mono_ns"])
        assert len(raw.encode("ascii")) <= bound
        assert len(snap["providers"]) == 2
        assert [p["namespace"] for p in snap["providers"]] == [
            "source.counters", "unrelated.sensor"
        ]
        assert snap["providers"][1]["status"] == "ok"
    for snap in snapshots[:5]:
        assert snap["providers"][1]["values"] == {"active": True, "voltage": 0.25}
    first = snapshots[0]["providers"][0]
    assert snapshots[0]["complete"] is True
    assert first["values"] == {"count": 0}  # missing != zero
    thrown = snapshots[1]["providers"][0]
    assert snapshots[1]["complete"] is False
    assert thrown["status"] == "error" and thrown["reason"] == "snapshot_error"
    assert thrown["values"] == {}  # first staged value discarded
    wrong = snapshots[2]["providers"][0]
    assert wrong["status"] == "error" and wrong["reason"] == "invalid_payload"
    assert wrong["values"] == {}
    present = snapshots[3]["providers"][0]
    assert snapshots[3]["capture"]["final"] is True
    assert snapshots[3]["complete"] is True
    assert present["values"] == {"count": 11, "optional": 0}
    unavailable = snapshots[4]["providers"][0]
    assert snapshots[4]["complete"] is False
    assert unavailable["status"] == "unavailable"
    assert unavailable["reason"] == "not_ready"
    assert unavailable["values"] == {}
    extremes = snapshots[5]
    assert extremes["complete"] is True
    assert extremes["providers"][0]["values"] == {
        "count": (1 << 64) - 1, "optional": -(1 << 63),
    }
    assert extremes["providers"][1]["values"] == {
        "active": True, "voltage": sys.float_info.max,
    }
    print("C++ output -> Python recorder.py validation PASS (6 snapshots; partial included)")
    print(f"Computed upper bound matches Python: {bound} bytes")


if __name__ == "__main__":
    main(sys.argv[1])
