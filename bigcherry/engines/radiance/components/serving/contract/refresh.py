#!/usr/bin/env python3
"""Rewrite the committed schema and field reference from serving.toml, without an engine build.

    python3 engines/radiance/components/serving/contract/refresh.py [--check]

Compiles only the generator (the same sources as CMake's bc_contract_gen) into a temporary directory. --check writes
nothing and exits 1, naming the stale files. Defaults are still verified against their sources by CI's
bc_contract_check, which needs the engine source tree.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CONTRACT = Path(__file__).resolve().parent
SERVING = CONTRACT.parent
DOCS = SERVING.parents[3] / "docs/design/serving-manifest-v2"
COPIES = {"serving-v3.schema.json": "serving-manifest.v3.schema.json", "serving-fields.md": "serving-fields.md"}


def main(argv: list[str]) -> int:
    check = argv == ["--check"]
    if argv and not check:
        print(__doc__, file=sys.stderr)
        return 2
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not compiler:
        print("refresh: no C++ compiler", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT")) as temp:
        generator, out = Path(temp) / "bc_contract_gen", Path(temp) / "out"
        sources = [CONTRACT / "generate.cpp", CONTRACT / "registry.cpp", SERVING / "jcs.cpp", SERVING / "sha256.cpp"]
        subprocess.run([compiler, "-std=c++20", f"-I{CONTRACT}", f"-I{SERVING}", "-isystem", str(SERVING / "third_party"),
                        *map(str, sources), "-o", str(generator)], check=True)
        subprocess.run([str(generator), str(CONTRACT / "serving.toml"), str(out)], check=True, stdout=subprocess.DEVNULL)
        stale = [name for built, name in COPIES.items()
                 if not (DOCS / name).exists() or (DOCS / name).read_bytes() != (out / built).read_bytes()]
        for built, name in COPIES.items():
            if not check and name in stale:
                shutil.copyfile(out / built, DOCS / name)
    print(("stale: " if check else "rewrote: ") + ", ".join(stale) if stale else "up to date")
    return 1 if check and stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
