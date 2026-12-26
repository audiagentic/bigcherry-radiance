"""Build only the H256 page-4 packed-cache entries from libr3d's native templates, for one query count a cache head.

generate.py LIBR3D OUT GQA: 12 (libr3d-exp) or 8 (libr3d-bc)."""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / "rewrite"))
from r3_rewrite import blocks


def between(text, start, end):
    if text.count(start) != 1:
        raise ValueError(f"expected one {start}")
    left = text.index(start)
    return text[left:text.index(end, left)]


def unit(root, stage, gqa):
    name = f"r3d_attn_{stage}_h256.hip"
    source = (root / name).read_text()
    body = source[:source.index('#define A_HEAD_DIM')]
    if stage == "decode":
        body += between(source, "enum { AP_GQ_G", "\n") + "\n"
        body += between(source, "[[maybe_unused]] static long long gq_row_pitch", "\n}\n") + "\n}\n"
        body += between(source, "[[maybe_unused]] static int gate_quant_args", "\n}\n") + "\n}\n"
        body += between(source, "[[maybe_unused]] static int gate_had_quant_args", "\n}\n") + "\n}\n"
    for rules in ("layout", stage):
        for count, old, new, _ in blocks(here / (rules + ".rw")):
            if body.count(old) != count:
                raise ValueError(f"{name}: expected {count} matches for {old}")
            body = body.replace(old, new)
    return f"#define BC_PACKED_GQA {gqa}\n" + body + (here / (stage + ".inc")).read_text()


if __name__ == "__main__":
    for stage in ("prefill", "decode"):
        (Path(sys.argv[2]) / f"packed_{stage}.hip").write_text(unit(Path(sys.argv[1]), stage, int(sys.argv[3])))
