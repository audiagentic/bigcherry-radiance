// libr4d's one attention tunable (the number of split-KV segments per sequence), shared by the attention row tables of libr3d-bc (RCS29 S08c). Each table
// includes this header, so the tunable and its values array have internal linkage in each unit and `sizeof(tAttnSplit)` is a complete-array size there.
// tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py compares the table (key, values, default, doc, count) with libr4d's.
#pragma once
#include <cstdint>
#include "rad_abi.h"

namespace {

const int64_t kSplits[] = { 0, 8, 16, 32, 64 };
const RadTunable tAttnSplit[] = {
  { "splits", kSplits, (int)(sizeof(kSplits) / sizeof(kSplits[0])), 0, "split-KV segments per sequence. 0 = libr4d's split law" },
};

}  // namespace
