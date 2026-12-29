#!/usr/bin/env python3
"""Copy libr4d's sources into the build tree with libr3's textual rewrites applied (run at configure time).

Most of what gfx11 lacks is supplied by r3_compat.h as functions. What cannot be supplied that way is text inside a
string, such as an inline-assembly mnemonic, so those are rewritten in a copy. libr4d's sources are not edited and
nothing is copied into this repository; the copy lives in the build directory.

rewrites.txt holds one rule per line:   <text to find> ==> <replacement>
Blank lines and lines starting with '#' are ignored. A rule that matches nowhere is an error: it means libr4d
changed and the rule has to be looked at again.

--native names a directory of block rules, one file per libr4d source: <source name>.rw. They replace a
kernel's own lines with a native gfx11 form (see native/). A block is

    @@ find <count>
    <lines to find, exactly>
    @@ replace
    <lines to put there>
    @@ end

and must occur exactly <count> times in that source, or the configure step fails: the kernel changed upstream and
the native form has to be looked at again. Lines outside blocks are comments. A header `@@ find <count> or 0` also
accepts no occurrence: used in pairs, one block for the text of the production source and one for the text an
experiment patch (kv-bf16-packed) leaves, so a build with or without the patch passes and an upstream change still
fails the pair (check: at least one of a pair's blocks must match, see the unpaired rule below).

Two directives may stand in rewrites.txt: `# shared-native: <dir>` adds the block rules of
components/kernel-shared/<dir>, and `# also-source: <path from the source directory>` rewrites one more file (a header
that libr4d takes from kernelcommon) and writes it beside the others, where their quoted includes find it first.

Usage: r3_rewrite.py --source <libr4d dir> --rules <rewrites.txt> [--native <native dir>] (--out <out dir> | --check)

--check writes nothing: it applies every rule and block to each source in memory and prints one JSON document on
stdout, {"failures": {<file>: [<what failed>, ...]}}, listing every failing block per file (the build stops at the
first; the check lists them all, so a bump sees the whole port at once). Exit 0 when nothing drifted, 1 when
something did. bigcherry pin-bump runs it right after pulling a bumped radiance.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path


#: the sources the rules and blocks apply to: libr4d's own top-level files with these suffixes
SOURCE_SUFFIXES = (".hip", ".h", ".cpp", ".inc")


def sources(source: Path) -> list[Path]:
    """The files of ``source`` the rewrite reads, in the order it applies the rules to them."""
    return [path for path in sorted(source.iterdir()) if not path.is_dir() and path.suffix in SOURCE_SUFFIXES]


@dataclass(frozen=True)
class Rule:
    line: int           # 1-based line of the rule in rewrites.txt
    find: str
    replace: str


@dataclass(frozen=True)
class Block:
    header: int         # 1-based line of `@@ find`
    replace_line: int   # 1-based line of `@@ replace`
    end: int            # 1-based line of `@@ end`
    count: int
    find: str
    replace: str
    optional: bool      # `@@ find <count> or 0`


def rule_entries(path: Path) -> list[Rule]:
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if " ==> " not in line:
            raise SystemExit(f"{path}:{number}: expected '<find> ==> <replace>'")
        find, replace = line.split(" ==> ", 1)
        out.append(Rule(number, find, replace))
    return out


def rules(path: Path) -> list[tuple[str, str]]:
    return [(rule.find, rule.replace) for rule in rule_entries(path)]


def block_entries(path: Path) -> list[Block]:
    out, state, count, find, replace, opt, header, middle = [], "", 0, [], [], False, 0, 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("@@ find "):
            if state:
                raise SystemExit(f"{path}:{number}: '@@ find' inside a block")
            words = line.split()
            opt = words[3:] == ["or", "0"]
            if words[3:] and not opt:
                raise SystemExit(f"{path}:{number}: expected '@@ find <count>' or '@@ find <count> or 0'")
            state, count, find, replace, header = "find", int(words[2]), [], [], number
        elif line.strip() == "@@ replace" and state == "find":
            state, middle = "replace", number
        elif line.strip() == "@@ end" and state == "replace":
            out.append(Block(header, middle, number, count, "\n".join(find) + "\n", "\n".join(replace) + "\n", opt))
            state = ""
        elif line.startswith("@@"):
            raise SystemExit(f"{path}:{number}: unexpected {line.strip()!r}")
        elif state == "find":
            find.append(line)
        elif state == "replace":
            replace.append(line)
    if state:
        raise SystemExit(f"{path}: unterminated block")
    return out


def blocks(path: Path) -> list[tuple[int, str, str, bool]]:
    return [(block.count, block.find, block.replace, block.optional) for block in block_entries(path)]


def rewrite(source: Path, rule_file: Path, native: Path | None) -> tuple[dict[str, str], dict[str, list[str]], list[str]]:
    """Apply the rules and native blocks to every libr4d source in memory.

    Returns (rewritten text by file name, failures by file name, report lines). A failure names the rule file and the
    block, so one run lists everything that no longer matches."""
    # A component and its experimental sibling share the native blocks for
    # common translation units. Apply them in both configure and bump checks.
    directories = [native] if native else []
    also: list[Path] = []
    for line in rule_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("# shared-native: "):
            name = line.split(": ", 1)[1]
            shared = rule_file.parent.parent / "kernel-shared" / name
            if not name.isalnum() or not shared.is_dir():
                raise ValueError(f"{rule_file}: invalid shared native directory {name}")
            directories.append(shared)
        elif line.startswith("# also-source: "):
            also.append(source / line.split(": ", 1)[1])
    native_rules = {}
    for directory in directories:
        for path in sorted(directory.glob("*.rw")):
            if path.stem in native_rules:
                raise ValueError(f"duplicate native rules for {path.stem}")
            native_rules[path.stem] = blocks(path)
    failures: dict[str, list[str]] = {}
    for name in native_rules:
        if not (source / name).is_file() and not any(path.name == name and path.is_file() for path in also):
            failures.setdefault(f"native/{name}.rw", []).append(f"libr4d has no source {name}")
    todo = rules(rule_file)
    hits = {find: 0 for find, _ in todo}
    texts: dict[str, str] = {}
    report: list[str] = []
    for path in [*sources(source), *(path for path in also if path.is_file())]:
        text = path.read_text(encoding="utf-8")
        for find, replace in todo:
            count = text.count(find)
            if count:
                hits[find] += count
                text = text.replace(find, replace)
        run: list[tuple[int, str, bool]] = []   # the consecutive `or 0` blocks so far: (index, find line, matched)

        def close_run() -> None:
            if run and not any(matched for _, _, matched in run):
                failures.setdefault(f"native/{path.name}.rw", []).append(
                    "none of the paired `or 0` blocks " + ", ".join(str(i) for i, _, _ in run)
                    + f" occurs: {run[0][1]!r}")
            run.clear()

        for index, (count, find, replace, opt) in enumerate(native_rules.get(path.name, []), 1):
            found = text.count(find)
            if not opt:
                close_run()
            elif found == 0:
                run.append((index, find.splitlines()[0].strip(), False))
                continue
            if found != count:
                failures.setdefault(f"native/{path.name}.rw", []).append(
                    f"block {index} expected {count} time(s) occurs {found} time(s): {find.splitlines()[0].strip()!r}")
                continue
            if opt:
                run.append((index, find.splitlines()[0].strip(), True))
            text = text.replace(find, replace)
        close_run()
        if path.name in native_rules:
            report.append(f"r3_rewrite: native form of {path.name}: {len(native_rules[path.name])} block(s)")
        texts[path.name] = text
    # A quoted include that belongs to the upstream source directory must
    # survive materialization. Do not try to resolve external SDK headers here.
    for name, text in texts.items():
        for include in re.findall(r'^\s*#\s*include\s+"([^"]+)"', text, re.M):
            target = source / include
            if target.is_file() and target.resolve().is_relative_to(source.resolve()):
                if include not in texts:
                    failures.setdefault(name, []).append(f"local include not copied: {include}")
            elif include.startswith("r4d_") and target.suffix == ".inc":
                failures.setdefault(name, []).append(f"missing local include: {include}")
    for find, count in hits.items():
        report.append(f"r3_rewrite: {count} x {find!r}")
        if count == 0:
            failures.setdefault(rule_file.name, []).append(f"rule matched nothing: {find!r}")
    return texts, failures, report


def main() -> int:
    parser = argparse.ArgumentParser(description="libr3's textual and native rewrites of libr4d's sources")
    parser.add_argument("--source", type=Path, required=True, help="libr4d source directory")
    parser.add_argument("--rules", type=Path, required=True, help="rewrites.txt")
    parser.add_argument("--native", type=Path, help="directory of <source>.rw block rules")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="write the rewritten copy here")
    mode.add_argument("--check", action="store_true", help="write nothing; print the failing rules and blocks as JSON")
    args = parser.parse_args()
    texts, failures, report = rewrite(args.source, args.rules, args.native)
    if args.check:
        print(json.dumps({"failures": failures}, indent=2, sort_keys=True))
        return 1 if failures else 0
    for line in report:
        print(line)
    if failures:
        for name, problems in sorted(failures.items()):
            for problem in problems:
                print(f"r3_rewrite: {name}: {problem}", file=sys.stderr)
        return 1
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        target = out / name
        # leave an unchanged file alone so the build does not recompile it
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            target.write_text(text, encoding="utf-8", newline="\n")
    for stale in out.iterdir():
        if stale.is_file() and stale.name not in texts:
            stale.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
