"""Build the packed-cache units from upstream's own sources.

generate.py LIBR3D OUT GQA: the H256 page-4 attention entries from libr3d's templates, 12 queries a cache head (libr3d-exp) or 8 (libr3d-bc).
generate.py LIBR3D OUT 6: H256 page-16 attention for six queries per KV head (libr3d-bc).
generate.py LIBR3D OUT h128: Glimmer page-16 attention on the XTX.
generate.py SOURCE OUT qkv: the fused q/k norm, rotary and store at head size 128 from libgeneric (libr3d-bc and libr4d-bc)."""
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
    if gqa == "h128":
        if stage == "prefill":
            body += between(source, "#ifndef G8_P_NWARPS", "// ---- prefill ---")
        for rules in ("layout", stage, stage + "_h128"):
            body = rewrite(body, rules, name)
        return body + (here / (stage + "_h128.inc")).read_text()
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
    if gqa == 6 and stage == "prefill":
        # Match the 48 workgroup processors on the XTX. Launch and scratch share the split rule.
        stock_slots, units_per_slot = 20, 8
        for old, new in (
            (f"#define R3DH_P_SLOTS     {stock_slots}", "#define R3DH_P_SLOTS     48"),
            (f"#define R3DH_P_UNITS_MAX {units_per_slot * stock_slots}",
             f"#define R3DH_P_UNITS_MAX ({units_per_slot} * R3DH_P_SLOTS)"),
        ):
            if body.count(old) != 1:
                raise ValueError(f"{name}: expected one {old}")
            body = body.replace(old, new)
    if gqa == 6 and stage == "decode":
        # The stock XTX split_of returns zero. Row 23 accepts explicit split overrides.
        key = "const int sp = split_of(a);"
        if body.count(key) != 2:
            raise ValueError("expected scratch and launch split readers")
        body = body.replace(key, 'const int sp = (int)r3dh_geti_or(a, "splits", 0);')
    return f"#define BC_PACKED_GQA {gqa}\n" + body + (here / (stage + ".inc")).read_text()


def rewrite(body, rules, name):
    for count, old, new, _ in blocks(here / (rules + ".rw")):
        if body.count(old) != count:
            raise ValueError(f"{name}: expected {count} matches for {old}")
        body = body.replace(old, new)
    return body


def qkv_unit(source_root):
    name = "gen_qkv_norm_rope.hip"
    source = (source_root / "libgeneric" / name).read_text()
    body = source[:source.index('extern "C" int gen_rad_qkv_norm_rope(')]
    codec = (source_root / "libr4d" / "r4d_b16_kv.h").read_text()
    codec = "".join(between(codec, f"__device__ __forceinline__ uint32_t {f}(", "\n}\n") + "\n}\n"
                    for f in ("r4d_b16_scale_bits", "r4d_b16_i8_code"))
    # upstream's kv_put (E4M3, bf16, int8) gives way to the packed forms
    put = between(body, "/* KV 1: E4M3 cache", "template <uint32_t HD, bool WF32, bool VK, int KV>\n__device__")
    body = body.replace(put, codec + "\n" + (here / "qkv_put.inc").read_text())
    return rewrite(body, "qkv", name) + (here / "qkv.inc").read_text()


if __name__ == "__main__":
    if sys.argv[3] == "qkv":
        (Path(sys.argv[2]) / "packed_qkv.hip").write_text(qkv_unit(Path(sys.argv[1])))
        sys.exit()
    if sys.argv[3] == "6":
        for stage in ("prefill", "decode"):
            (Path(sys.argv[2]) / f"packed_{stage}_g6.hip").write_text(unit(Path(sys.argv[1]), stage, 6))
        sys.exit()
    if sys.argv[3] == "h128":
        for stage in ("prefill", "decode"):
            (Path(sys.argv[2]) / f"packed_{stage}_h128.hip").write_text(unit(Path(sys.argv[1]), stage, "h128"))
        sys.exit()
    for stage in ("prefill", "decode"):
        (Path(sys.argv[2]) / f"packed_{stage}.hip").write_text(unit(Path(sys.argv[1]), stage, int(sys.argv[3])))
