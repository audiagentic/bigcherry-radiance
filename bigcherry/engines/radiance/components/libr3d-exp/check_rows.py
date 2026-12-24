"""Check the compiled XTX experiment against its release identity and row inventory."""
import ctypes
import json
import sys
import tomllib
from pathlib import Path

from tools.tests.release.test_libr3d_bc_reference_rows import answers


class PluginInfo(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_uint32), ("name", ctypes.c_char_p)]


def check(path: str) -> None:
    root = Path(__file__).resolve().parent
    component = tomllib.loads((root / "component.toml").read_text())
    plugin = ctypes.CDLL(path)
    plugin.rad_plugin_info.restype = ctypes.POINTER(PluginInfo)
    embedded = plugin.rad_plugin_info().contents.name.decode()
    if not component["experimental"] or embedded != component["name"]:
        raise ValueError(f"experimental component {component['name']} registered as {embedded}")
    rows = tomllib.loads((root / "rows.toml").read_text())["row"]
    built = answers(path)
    if built.keys() != rows.keys():
        raise ValueError(f"row inventory mismatch: {built.keys() ^ rows.keys()}")
    plans = root.parents[3] / "docs/planning/active"
    for name, row in rows.items():
        if not row.get("hold") and not any(plans.glob(f"*/{row['plan']}.md")):
            raise ValueError(f"{name} needs an active plan or a reason to hold")
    for name, answer in json.loads((root / "row_answers.json").read_text()).items():
        if built[name] != answer:
            raise ValueError(f"changed descriptor for {name}: {built[name]}")


if __name__ == "__main__":
    check(sys.argv[1])
