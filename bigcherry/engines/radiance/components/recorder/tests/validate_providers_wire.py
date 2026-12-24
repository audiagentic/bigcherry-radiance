#!/usr/bin/env python3
"""Composed C++ providers -> native v1 JSON -> owner Python contract."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(root / "tools"))
from bigcherry.core.recorder import validate_snapshot, worst_case_serialized_size

def main(exe):
    result = subprocess.run([exe, "--emit"], capture_output=True, text=True, check=True)
    snapshots = [validate_snapshot(line) for line in result.stdout.splitlines()]
    assert len(snapshots) == 3
    first, off, error = snapshots
    assert first["complete"] is True
    assert [p["namespace"] for p in first["providers"]] == ["host_kv_tier", "scheduler_steps"]
    assert first["providers"][0]["values"]["issued_flush_entries"] == 5
    assert first["providers"][0]["values"]["paced_ticks"] == 3
    if first["providers"][0]["data_version"] == 2:
        assert first["providers"][0]["values"]["paced"] == 3
        assert first["providers"][0]["values"]["store_full"] == 7
        assert len(first["providers"][0]["values"]["restore_landed_hist"]) == 1900
        assert first["providers"][0]["values"]["restore_landed_hist"][900] == 2
    else:
        assert first["providers"][0]["data_version"] == 1
        assert "restore_landed_hist" not in first["providers"][0]["values"]
    assert first["providers"][1]["values"]["steps_decode"] == 7
    assert off["providers"][0]["values"]["host_on"] is False
    assert all((all(n == 0 for n in v) if isinstance(v, list) else v == 0)
               for k, v in off["providers"][0]["values"].items() if k != "host_on")
    assert error["providers"][0]["status"] == "error"
    assert error["providers"][0]["values"] == {}
    assert error["providers"][1]["status"] == "ok"
    assert all(len(line.encode("ascii")) <= worst_case_serialized_size(first)
               for line in result.stdout.splitlines())
    print("composed engine providers -> recorder.py validate_snapshot PASS (3 snapshots)")

if __name__ == "__main__":
    main(sys.argv[1])
