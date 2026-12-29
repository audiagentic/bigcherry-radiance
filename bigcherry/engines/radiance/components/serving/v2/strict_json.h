#pragma once
/* Strict JSON for v2 documents (spec §8, errors.md; RSC08 slice 2 gates): a size limit, UTF-8 checked before parsing,
 * duplicate members refused while parsing (escape-equivalent names included) with the holding object's path, and
 * every number an integer within I-JSON's +/-(2^53 - 1), and nesting no deeper than the closed schema allows
 * (kMaxDepth, derived by the contract generator). Nothing that fails here reaches hashing. */
#include "document_bytes.h"
#include "error.h"
#include "serving_types.h"   // kMaxDepth (spec §11 amendment 8)

#include <cstddef>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace bc::serving::v2 {

/* The parsed document, or BC_CFG_INVALID_FORMAT (size, encoding, syntax, number) or BC_CFG_DUPLICATE_FIELD, with
 * `source` as the error's source file and, for syntax errors, its line and column. */
// Same strict reader; only the native reserve field may carry a finite fraction in (0, 1).
Result<nlohmann::json> parse_native_inspector_json(std::string_view bytes, const std::string& source);
Result<nlohmann::json> parse_strict_json(std::string_view bytes, const std::string& source);

}  // namespace bc::serving::v2
