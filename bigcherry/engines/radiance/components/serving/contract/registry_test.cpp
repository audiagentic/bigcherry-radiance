// bc_contract_test: the registry loader refuses what the contract forbids, naming the fault, and the emitters keep
// their promises (patch defs are partial, the real registry loads).
#include "registry.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <regex>
#include <rad_builder.h>
#include <sstream>
#include <string>
#include <vector>
#include <utility>

#ifndef BC_CONTRACT_SOURCE_DIR
#error "BC_CONTRACT_SOURCE_DIR must name engines/radiance/components/serving"
#endif
#ifndef BC_CONTRACT_RADIANCE_SRC
#error "BC_CONTRACT_RADIANCE_SRC must name the radiance source tree (core/config.cpp, abi/rad_builder.h)"
#endif

namespace {
int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

const std::string kBase = R"(
[contract]
api_version = "bigcherry/v1"
kind = "ServingManifest"
contract_version = 1
schema_dialect = "https://json-schema.org/draft/2020-12/schema"
schema_id = "https://example.invalid/test.json"
title = "test"
namespace = "bc::serving::test"
lifecycle = "startup_only"

[[class_default]]
path = "/spec"
class = "policy"

[[calibration_key]]
key = "a.b_mib"
value_kind = "ref"
value_ref = "uint"
doc = "A calibrated size."

[[def]]
name = "uint"
kind = "integer"
minimum = 0
doc = "Unsigned."

[[def]]
name = "group"
kind = "object"
cpp = "Group"
doc = "A group."

[[field]]
path = "$defs/group/on"
kind = "boolean"
doc = "On."

[[def]]
name = "groupPatch"
kind = "patch"
of = "group"
cpp = "GroupPatch"
doc = "A partial group."

[[class_default]]
path = "/apiVersion"
class = "envelope"

[[class_default]]
path = "/kind"
class = "envelope"

[[class_default]]
path = "/metadata"
class = "envelope"

[[field]]
path = ""
kind = "object"
cpp = "Doc"
doc = "The document."

[[field]]
path = "/apiVersion"
kind = "string"
const = "bigcherry/v1"
cpp_member = "api_version"
doc = "Identity."

[[field]]
path = "/kind"
kind = "string"
const = "ServingManifest"
doc = "Kind."

[[field]]
path = "/metadata"
kind = "object"
cpp = "Meta"
doc = "Metadata."

[[field]]
path = "/metadata/contract_version"
kind = "integer"
const = 1
doc = "Version."

[[field]]
path = "/spec"
kind = "object"
cpp = "Spec"
doc = "Spec."

[[field]]
path = "/spec/calibration"
kind = "array"
item_kind = "object"
doc = "Calibration."

[[field]]
path = "/spec/calibration/[]"
kind = "object"
cpp = "Cal"
doc = "One entry."

[[field]]
path = "/spec/calibration/[]/key"
kind = "calibration_key"
doc = "Key."

[[field]]
path = "/spec/calibration/[]/value"
kind = "calibration_value"
doc = "Value."

[[field]]
path = "/spec/n"
kind = "ref"
ref = "uint"
doc = "A count."

[[field]]
path = "/spec/patch"
kind = "ref"
ref = "groupPatch"
optional = true
doc = "A patch."
)";

std::string replaced(const std::string& from, const std::string& to) {
    std::string s = kBase;
    const size_t at = s.find(from);
    if (at == std::string::npos) {
        std::printf("FAIL: test fixture lacks '%s'\n", from.c_str());
        ++failures;
        return s;
    }
    return s.replace(at, from.size(), to);
}

void refused(const std::string& text, const std::string& needle, const std::string& what) {
    bc::contract::Registry r;
    std::string why;
    const bool ok = bc::contract::load_registry(text, "test.toml", &r, &why);
    check(!ok && why.find(needle) != std::string::npos, what + ": " + (ok ? "loaded" : why));
}

// ---- the engine parser guard for engine.kv_cache_dtype --------------------------------------------------------------
//
// The registry is the one authoritative description of the managed enum, but the engine parser it binds to lives in
// the pinned source tree (BC_CONTRACT_RADIANCE_SRC, the same tree bc_contract_check reads for defaults): the positive
// literals of parse_kv_cache_dtype in core/config.cpp, plus the managed packed-layout names of the
// RAD_KV_LAYOUTS table in abi/rad_builder.h. No engine option enumerates the accepted values, so the guard compares
// the managed enum against exactly those pinned literals. It does not make the schema equal to pristine
// upstream: every parser value must be managed or a documented omission below, every managed value must still parse,
// and the managed packed additions stay in the enum.

std::string read_engine_file(const std::string& path, std::string* why) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        *why = "cannot read " + path;
        return "";
    }
    return {std::istreambuf_iterator<char>(in), {}};
}

std::string join_names(const std::set<std::string>& names) {
    std::string out;
    for (const auto& name : names) {
        if (!out.empty()) out += ", ";
        out += name;
    }
    return out;
}

std::string set_diff_msg(const std::set<std::string>& a, const std::string& a_name, const std::set<std::string>& b,
                         const std::string& b_name) {
    std::set<std::string> only_a, only_b;
    for (const auto& v : a)
        if (!b.count(v)) only_a.insert(v);
    for (const auto& v : b)
        if (!a.count(v)) only_b.insert(v);
    if (only_a.empty() && only_b.empty()) return "identical";
    return "in " + a_name + " not in " + b_name + ": " + join_names(only_a) + "; in " + b_name + " not in " + a_name +
           ": " + join_names(only_b);
}

// Remove comments and raw-string decoys while preserving ordinary string tokens.
// A source-shape change still fails closed in the admission recognizer below.
std::string code_text(const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, 2, "//") == 0 || text.compare(i, 2, "/*") == 0) {
            const bool line = text[i + 1] == '/';
            const size_t end = text.find(line ? "\n" : "*/", i + 2);
            if (end == std::string::npos) return line ? out : "";
            out += ' ';
            i = end + (line ? 0 : 2);
        } else if (text.compare(i, 2, "R\"") == 0) {
            const size_t open = text.find('(', i + 2);
            if (open == std::string::npos || open - i > 18) return "";
            const std::string close = ")" + text.substr(i + 2, open - i - 2) + "\"";
            const size_t end = text.find(close, open + 1);
            if (end == std::string::npos) return "";
            out += "\"\"";
            i = end + close.size();
        } else if (text[i] == '"' || text[i] == '\'') {
            const char quote = text[i];
            out += text[i++];
            while (i < text.size()) {
                const char ch = text[i++];
                out += ch;
                if (ch == '\\' && i < text.size()) out += text[i++];
                else if (ch == quote) break;
            }
        } else {
            out += text[i++];
        }
    }
    return out;
}

// The value list of the resolver's add("engine.kv_cache_dtype", ...) statement in serving.cpp: the schema enum the
// runtime actually enforces. The statement must end with the list and ");", so a re-ordered signature fails here.
bool resolver_schema_values(const std::string& serving_cpp, std::set<std::string>* out, std::string* why) {
    const std::string code = code_text(serving_cpp);
    const std::string anchor = "add(\"engine.kv_cache_dtype\"";
    const size_t at = code.find(anchor);
    if (at == std::string::npos) {
        *why = "no add(\"engine.kv_cache_dtype\") statement in serving.cpp";
        return false;
    }
    if (code.find(anchor, at + anchor.size()) != std::string::npos) {
        *why = "duplicate KV resolver schema";
        return false;
    }
    const size_t end = code.find(");", at + anchor.size());
    if (end == std::string::npos) {
        *why = "the add(\"engine.kv_cache_dtype\") statement is unterminated";
        return false;
    }
    const std::string stmt = code.substr(at, end - at + 2);
    const size_t open = stmt.find('{');
    const size_t close = open == std::string::npos ? std::string::npos : stmt.find('}', open);
    if (open == std::string::npos || close == std::string::npos ||
        !std::regex_match(stmt.substr(close + 1), std::regex(R"(\s*\);)"))) {
        *why = "the add(\"engine.kv_cache_dtype\") statement no longer ends with its value list";
        return false;
    }
    const std::string list = stmt.substr(open + 1, close - open - 1);
    if (!std::regex_match(list, std::regex(R"rx(\s*"[a-z0-9_]+"(?:\s*,\s*"[a-z0-9_]+")*\s*,?\s*)rx"))) {
        *why = "the value list is empty or reshaped";
        return false;
    }
    const std::regex name(R"rx("([a-z0-9_]+)")rx");
    for (std::sregex_iterator it(list.begin(), list.end(), name), end; it != end; ++it)
        out->insert((*it)[1]);
    return true;
}

// The values core/config.cpp admits for --kv-cache-dtype: the option table binds the flag to parse_kv_cache_dtype once,
// and that function refuses what is none of its literals and no packed layout name. Another shape fails.
bool parser_positive_literals(const std::string& config_cpp, std::set<std::string>* out, std::string* why) {
    const std::string code = code_text(config_cpp);
    // In the table, only string literals (the metavariable and help) stand between the flag and the function.
    const std::string flag = "opt_custom(\"--kv-cache-dtype\"", function = "parse_kv_cache_dtype";
    const size_t entry = code.find(flag);
    size_t next = entry == std::string::npos ? code.size() : entry + flag.size();
    while (next < code.size()) {
        if (code[next] == '"') {
            for (++next; next < code.size() && code[next] != '"'; ++next)
                if (code[next] == '\\') ++next;
            ++next;
        } else if (code[next] == ',' || std::isspace(static_cast<unsigned char>(code[next]))) {
            ++next;
        } else {
            break;
        }
    }
    if (next >= code.size() || code.find(flag, entry + 1) != std::string::npos ||
        code.compare(next, function.size() + 1, function + ",") != 0) {
        *why = "the option table does not bind --kv-cache-dtype to parse_kv_cache_dtype exactly once";
        return false;
    }
    const size_t at = code.find("bool parse_kv_cache_dtype(");
    const size_t end = at == std::string::npos ? at : code.find("\n}", at);
    if (end == std::string::npos) {
        *why = "no parse_kv_cache_dtype function";
        return false;
    }
    const std::string body = code.substr(at, end - at);
    if (!std::regex_search(body, std::regex(R"rx(configured_b16_kv_layout\s*\(\s*v\s*\)\s*==\s*RAD_KVQ_NONE\s*\)\s*\{[^}]*return false;)rx")) ||
        body.find("c->kv_cache_dtype = v;") == std::string::npos) {
        *why = "parse_kv_cache_dtype no longer refuses unknown names and assigns the value";
        return false;
    }
    const std::regex literal(R"rx(std::strcmp\s*\(\s*v\s*,\s*"([a-z0-9_]+)"\s*\)\s*&&)rx");
    for (std::sregex_iterator it(body.begin(), body.end(), literal), done; it != done; ++it) out->insert((*it)[1]);
    if (out->empty()) *why = "parse_kv_cache_dtype admits no literal names";
    return !out->empty();
}

// Use the real pinned ABI table and lookup, rather than extracting quoted prose
// from the header. This remains host-only and links no engine or model plugin.
bool packed_layout_names(std::set<std::string>* out) {
#define BC_KV_NAME(id, number, name, row, value, ks, vs, group) \
    if (rad_kvq_from_name(name) != RAD_KVQ_##id) return false; \
    out->insert(name);
    RAD_KV_LAYOUTS(BC_KV_NAME)
#undef BC_KV_NAME
    return !out->empty() && rad_kvq_from_name("not_a_kv_layout") == RAD_KVQ_NONE;
}

void kv_cache_dtype_parser_guard(const bc::contract::Registry& reg) {
    const std::string path = "/spec/processes/engine/execution/kv_cache_dtype";
    const auto found = reg.by_path.find(path);
    check(found != reg.by_path.end(), "the registry declares " + path);
    if (found == reg.by_path.end()) return;
    const auto& node = reg.nodes[found->second];
    check(node.kind == "enum", path + " is an enum, not " + node.kind);
    check(node.radiance_option == "--kv-cache-dtype", path + " binds --kv-cache-dtype, not " + node.radiance_option);
    std::set<std::string> managed;
    for (const auto& value : node.values) {
        check(value.is_string(), "every " + path + " value is a string");
        if (value.is_string()) managed.insert(value.get<std::string>());
    }
    check(!managed.empty(), "the managed enum is not empty");
    if (node.kind != "enum" || managed.empty()) return;

    std::string why;
    std::set<std::string> schema;
    const std::string serving = read_engine_file(std::string(BC_CONTRACT_SOURCE_DIR) + "/serving.cpp", &why);
    const bool schema_ok = resolver_schema_values(serving, &schema, &why);
    check(schema_ok, "the resolver schema statement is intact: " + why);
    check(managed == schema, "the registry enum and the resolver schema agree: " + set_diff_msg(managed, "registry", schema, "resolver schema"));

    std::set<std::string> literals, packed;
    const std::string config = read_engine_file(std::string(BC_CONTRACT_RADIANCE_SRC) + "/core/config.cpp", &why);
    why.clear();
    const bool parser_ok = parser_positive_literals(config, &literals, &why);
    check(parser_ok, "the engine parser is intact: " + why);
    check(packed_layout_names(&packed), "the pinned packed layout table and lookup agree");
    std::set<std::string> parser = literals;
    parser.insert(packed.begin(), packed.end());
    if (parser.empty()) return;

    // The explicit, owned omissions: parser values the managed schema deliberately excludes. A value joins this list
    // only by an intentional edit here, with the decision that owns it.
    // i6r, i4r: the rotated (Hadamard) int6/int4 KV cache. The parser admits these names; the current managed enum
    // omits them. Qwen35 refuses both, while the owner plugin opts in through a separate geometry-qualified path.
    // Record the current discrepancy pending a managed policy decision (RUM19 KV audit); parser admission alone
    // establishes neither model support nor a reason to widen the managed enum.
    // fp8_v4, k6_v4, bf16_fp8: retired packed formats (owner direction 2026-11-30, MEN24 check 2026-12-11,
    // docs/evidence/2026-12-11-men24-packed-kv-retirement). The engine still parses them; bc-serve refuses them.
    const std::set<std::string> kDocumentedOmissions = {"i6r", "i4r", "fp8_v4", "k6_v4", "bf16_fp8"};

    std::set<std::string> undocumented;
    for (const auto& v : parser)
        if (!managed.count(v) && !kDocumentedOmissions.count(v)) undocumented.insert(v);
    check(undocumented.empty(),
          "new engine parser values with no managed enum entry and no documented omission (update the list or the enum): " +
              join_names(undocumented));

    std::set<std::string> stale;
    for (const auto& v : kDocumentedOmissions)
        if (!parser.count(v)) stale.insert(v);
    check(stale.empty(), "documented omissions the engine parser no longer accepts (edit the list): " + join_names(stale));

    std::set<std::string> phantom;
    for (const auto& v : managed)
        if (!parser.count(v)) phantom.insert(v);
    check(phantom.empty(), "managed enum values the matched engine parser no longer accepts: " + join_names(phantom));

    std::set<std::string> dropped;
    for (const auto& v : packed)
        if (!managed.count(v) && !kDocumentedOmissions.count(v)) dropped.insert(v);
    check(dropped.empty(), "managed packed additions missing from the enum: " + join_names(dropped));

    std::set<std::string> omitted;
    for (const auto& v : parser)
        if (!managed.count(v)) omitted.insert(v);
    std::printf("kv_cache_dtype guard: managed {%s}, parser {%s}, documented omissions {%s}\n", join_names(managed).c_str(),
                join_names(parser).c_str(), join_names(omitted).c_str());
}
// ---- every radiance_config names the member its option writes ---------------------------------------------------------
//
// A field's radiance_config is either "Config.<member>" or a "native ..." note. Where it names a member, the option's
// entry in core/config.cpp's table (from its opt_* or ConfigOpt start to the next one) must write or read that member.
void config_binding_guard(const bc::contract::Registry& reg) {
    std::string why;
    const std::string code = code_text(read_engine_file(std::string(BC_CONTRACT_RADIANCE_SRC) + "/core/config.cpp", &why));
    check(!code.empty(), "core/config.cpp is readable: " + why);
    std::vector<std::pair<std::string, std::string>> entries;  // option name, entry text
    const std::regex start(R"rx((?:\bopt_[a-z_]+\s*\(|\bConfigOpt\s*\{)\s*"(--[a-z0-9-]+)")rx");
    std::vector<std::pair<std::string, size_t>> starts;
    for (std::sregex_iterator it(code.begin(), code.end(), start), end; it != end; ++it)
        starts.emplace_back((*it)[1], static_cast<size_t>(it->position()));
    for (size_t i = 0; i < starts.size(); ++i)
        entries.emplace_back(starts[i].first,
                             code.substr(starts[i].second, i + 1 < starts.size() ? starts[i + 1].second - starts[i].second : 2000));
    check(entries.size() > 150, "the option table is recognised: " + std::to_string(entries.size()) + " entries");

    // Options a BigCherry patch outside the composed tree adds; each is checked whenever its entry is present.
    const std::set<std::string> kPatchOptions = {"--allow-mixed-arch", "--expert-route-record", "--expert-route-replay"};

    size_t checked = 0;
    for (const auto& node : reg.nodes) {
        if (node.radiance_option.empty()) continue;
        const std::string where = node.path + " (" + node.radiance_option + ", " + node.radiance_config + ")";
        if (node.radiance_config.rfind("native ", 0) == 0) continue;
        const bool named = node.radiance_config.rfind("Config.", 0) == 0;
        check(named, where + ": radiance_config is Config.<member> or a native note");
        if (!named) continue;
        const std::string* entry = nullptr;
        for (const auto& [name, text] : entries)
            if (name == node.radiance_option) { entry = &text; break; }
        if (!entry)  // an alias: the quoted name alone inside another option's entry
            for (const auto& [name, text] : entries)
                if (text.find("\"" + node.radiance_option + "\"") != std::string::npos) { entry = &text; break; }
        if (!entry) {
            check(kPatchOptions.count(node.radiance_option), where + ": the option table has no such option");
            continue;
        }
        const std::string member = std::regex_replace(node.radiance_config.substr(7), std::regex(R"(\.)"), R"(\.)");
        const std::regex use(R"((&Config::|\bc\.|\bc->))" + member + R"((?![A-Za-z0-9_]))");
        check(std::regex_search(*entry, use), where + ": the option's entry does not use that member");
        ++checked;
    }
    check(checked > 50, "bindings were compared: " + std::to_string(checked));
}
}  // namespace

int main() {
    bc::contract::Registry r;
    std::string why;
    check(bc::contract::load_registry(kBase, "test.toml", &r, &why), "the base registry loads: " + why);
    {
        const std::string owner = R"(
[[owner_setting]]
name = "host_kv_auto"
default = "1.5x kv"
doc = "Owner-requested target."
)";
        bc::contract::Registry policy;
        check(bc::contract::load_registry(kBase + owner, "owner.toml", &policy, &why), "owner setting loads: " + why);
        check(bc::contract::emit_types(policy).find("kOwnerDefault_host_kv_auto = \"1.5x kv\"") != std::string::npos,
              "owner default is generated as a named constant");
        check(bc::contract::emit_fields_md(policy).find("Owner-requested target") != std::string::npos,
              "owner default rationale is generated into the field reference");
        refused(kBase + owner + owner, "duplicate owner setting", "owner setting names are unique");
        refused(kBase + owner + "extra = 1\n", "unknown key", "owner setting keys are closed");
    }
    if (failures) return 1;
    const auto schema = nlohmann::json::parse(bc::contract::emit_schema(r));
    check(schema["properties"]["spec"]["required"] == nlohmann::json::array({"calibration", "n"}),
          "optional members are not required: " + schema["properties"]["spec"]["required"].dump());
    check(schema["additionalProperties"] == false && schema["properties"]["spec"]["additionalProperties"] == false,
          "objects are closed");
    const auto& patch = schema["$defs"]["groupPatch"];
    check(patch["minProperties"] == 1 && !patch.contains("required") && patch["properties"].contains("on"),
          "a patch def is a nonempty partial copy: " + patch.dump());
    const auto& cal = schema["properties"]["spec"]["properties"]["calibration"]["items"];
    check(cal["properties"]["key"]["enum"] == nlohmann::json::array({"a.b_mib"}) &&
              cal["allOf"][0]["then"]["properties"]["value"]["$ref"] == "#/$defs/uint",
          "calibration keys and their value types come from [[calibration_key]]: " + cal.dump());
    const std::string types = bc::contract::emit_types(r);
    check(types.find("std::optional<GroupPatch> patch;") != std::string::npos &&
              types.find("std::optional<bool> on;") != std::string::npos &&
              types.find("enum class CalibrationKey : uint8_t { kABMib };") != std::string::npos,
          "typed model: optional members, patch members optional, calibration keys");

    refused(replaced("minimum = 0\n", "minimum = 0.5\n"), "non-integer number", "a float bound");
    refused(replaced("kind = \"integer\"", "kind = \"number\""), "integers only", "a number type");
    refused(replaced("doc = \"A count.\"", "doc = \"A count.\"\nunits = \"MiB\""), "unknown key 'units'", "unknown key");
    refused(replaced("doc = \"A count.\"", ""), "missing 'doc'", "missing doc");
    refused(replaced("doc = \"A count.\"", "doc = \"\""), "empty doc", "empty doc");
    refused(kBase + "\n[[field]]\npath = \"/spec/n\"\nkind = \"boolean\"\ndoc = \"x\"\n", "defined twice", "duplicate path");
    refused(kBase + "\n[[field]]\npath = \"/spec/x/y\"\nkind = \"boolean\"\ndoc = \"x\"\n", "comes before", "orphan");
    refused(replaced("ref = \"uint\"\ndoc = \"A count.\"", "ref = \"nat\"\ndoc = \"A count.\""), "names no def",
            "unknown ref");
    refused(kBase + "\n[[field]]\npath = \"/spec/e\"\nkind = \"enum\"\nvalues = [\"a\"]\ndoc = \"x\"\n", "cpp_type",
            "an enum without a C++ type");
    refused(kBase + "\n[[field]]\npath = \"/spec/e\"\nkind = \"enum\"\nvalues = [\"a\", \"a\"]\ncpp_type = \"E\"\ndoc = \"x\"\n",
            "repeated enum value", "a repeated enum value");
    refused(kBase + "\n[[field]]\npath = \"/spec/class\"\nkind = \"boolean\"\ndoc = \"x\"\n", "cpp_member",
            "a keyword member");
    refused(kBase + "\n[[field]]\npath = \"/spec/o\"\nkind = \"object\"\ncpp = \"Spec\"\ndoc = \"x\"\n", "C++ type Spec",
            "a repeated struct name");
    refused(replaced("cpp = \"Spec\"\ndoc = \"Spec.\"",
                     "cpp = \"Spec\"\nconstraints = '[{\"if\": {\"minimum\": 1.5}}]'\ndoc = \"Spec.\""),
            "non-integer number", "a float inside constraints");
    refused(replaced("api_version = \"bigcherry/v1\"", "api_version = \"bigcherry/v2\""), "contract_version",
            "an api_version that disagrees with contract_version");
    refused(kBase + "\n[[unit]]\nname = \"MiB\"\n", "unknown key 'unit'", "an unknown table");
    refused(kBase + "\n[[field]]\npath = \"/spec/o\"\nkind = \"object\"\nnullable = true\ncpp = \"O\"\ndoc = \"x\"\n",
            "not nullable", "a nullable object");
    refused(replaced("path = \"/spec\"\nclass = \"policy\"", "path = \"/spec\"\nclass = \"vibes\""), "unknown class",
            "an unknown class");
    refused(replaced("value_ref = \"uint\"", "value_ref = \"nat\""), "names no def", "a calibration value of no def");

    refused(replaced("kind = \"ServingManifest\"\ncontract_version", "kind = \"ChangedManifest\"\ncontract_version"),
            "[contract] identity", "a [contract] kind that is not the document's /kind");
    refused(replaced("value_ref = \"uint\"", "value_ref = \"group\""), "integer or string def",
            "a calibration value referring to an object def");
    refused(kBase + "\n[[field]]\npath = \"/spec/t\"\nkind = \"array\"\nitem_kind = \"tuple\"\ntuple = [\"group\", \"uint\"]\n"
                    "doc = \"x\"\n",
            "tuple elements must be integer defs", "a tuple element that is not an integer def");
    refused(kBase + "\n[[field]]\npath = \"/spec/s\"\nkind = \"string\"\npattern = \"^a+$\"\ndoc = \"x\"\n",
            "a pattern needs a max_length", "a pattern without a max_length (spec §11 amendment 7)");
    refused(kBase + "\n[[field]]\npath = \"/spec/s\"\nkind = \"string\"\npattern = \"^a+$\"\nmax_length = 200000\ndoc = \"x\"\n",
            "at most 1024", "a pattern max_length past 1024");
    refused(kBase + "\n[[field]]\npath = \"/spec/s\"\nkind = \"string\"\nmin_length = -1\ndoc = \"x\"\n",
            "min_length is not negative", "a negative string length");
    refused(kBase + "\n[[field]]\npath = \"/spec/e\"\nkind = \"enum\"\nvalues = [\"a.b\", \"a_b\"]\ncpp_type = \"E\"\ndoc = \"x\"\n",
            "same C++ enumerator", "two enum values with one C++ enumerator");
    {
        std::string many = "[";
        for (int i = 0; i < 257; ++i) many += (i ? ", \"v" : "\"v") + std::to_string(i) + "\"";
        many += "]";
        refused(kBase + "\n[[field]]\npath = \"/spec/e\"\nkind = \"enum\"\nvalues = " + many + "\ncpp_type = \"E\"\ndoc = \"x\"\n",
                "at most 256 values", "an enum past 256 values");
        std::string keys;
        for (int i = 0; i < 257; ++i)
            keys += "\n[[calibration_key]]\nkey = \"k" + std::to_string(i) + "\"\nvalue_kind = \"ref\"\nvalue_ref = \"uint\"\ndoc = \"x\"\n";
        refused(replaced("[[def]]\nname = \"uint\"", keys + "\n[[def]]\nname = \"uint\""), "at most 256 calibration keys",
                "calibration keys past 256");
    }
    refused(kBase + "\n[[field]]\npath = \"/spec/a\"\nkind = \"array\"\nitem_kind = \"boolean\"\nmin_items = 3\nmax_items = 2\n"
                    "doc = \"x\"\n",
            "min_items exceeds max_items", "min_items above max_items");
    refused(kBase + "\n[[field]]\npath = \"/spec/t\"\nkind = \"array\"\nitem_kind = \"tuple\"\ntuple = [\"uint\", \"uint\"]\n"
                    "item_minimum = 1\ndoc = \"x\"\n",
            "takes only 'tuple'", "a scalar attribute on a tuple item");
    refused(kBase + "\n[[field]]\npath = \"/spec/m\"\nkind = \"map\"\nkey_ref = \"uint\"\nrequired_keys = []\ndoc = \"x\"\n"
                    "\n[[field]]\npath = \"/spec/m/*\"\nkind = \"boolean\"\ndoc = \"x\"\n",
            "key_ref must name a string def", "a map keyed by an integer def");
    refused(kBase + "\n[[field]]\npath = \"/spec/a\"\nkind = \"array\"\nitem_kind = \"boolean\"\nmin_items = -1\ndoc = \"x\"\n",
            "not negative", "a negative count");
    refused(kBase + "\n[[field]]\npath = \"/spec/x\"\nkind = \"boolean\"\ncpp_member = \"n\"\ndoc = \"x\"\n",
            "C++ member n is repeated", "two members with one C++ name");
    refused(replaced("[[def]]\nname = \"uint\"", "[[calibration_key]]\nkey = \"a_b.mib\"\nvalue_kind = \"ref\"\n"
                                                  "value_ref = \"uint\"\ndoc = \"x\"\n\n[[def]]\nname = \"uint\""),
            "twice", "calibration keys with one C++ enumerator");
    refused(kBase + "\n[[field]]\npath = \"/spec/e\"\nkind = \"enum\"\nvalues = [\"a/b\"]\ncpp_type = \"E\"\ndoc = \"x\"\n",
            "invalid C++ enumerator", "an enum value that is no C++ identifier");
    refused(replaced("namespace = \"bc::serving::test\"", "namespace = \"bc::1x\""), "namespace", "a bad namespace");
    refused(replaced("[[class_default]]\npath = \"/spec\"\nclass = \"policy\"",
                     "[[class_default]]\npath = \"/spec\"\nclass = \"policy\"\n\n[[class_default]]\npath = \"/spec\"\nclass = \"fact\""),
            "two class defaults", "a repeated class default");

    check(r.max_depth == 4, "the fixture's depth: root, spec, calibration array, entry = 4, is " + std::to_string(r.max_depth));
    refused(kBase + "\n[[field]]\npath = \"$defs/group/self\"\nkind = \"ref\"\nref = \"group\"\noptional = true\ndoc = \"x\"\n",
            "reaches itself", "a recursive $ref (amendment 8)");
    refused(replaced("[[def]]\nname = \"groupPatch\"",
                     "[[def]]\nname = \"other\"\nkind = \"object\"\ncpp = \"Other\"\ndoc = \"x\"\n\n"
                     "[[field]]\npath = \"$defs/other/back\"\nkind = \"ref\"\nref = \"group\"\noptional = true\ndoc = \"x\"\n\n"
                     "[[field]]\npath = \"$defs/group/next\"\nkind = \"ref\"\nref = \"other\"\noptional = true\ndoc = \"x\"\n\n"
                     "[[def]]\nname = \"groupPatch\""),
            "reaches itself", "a ref cycle through two defs");
    refused(kBase + "\n[[field]]\npath = \"$defs/group/patch\"\nkind = \"ref\"\nref = \"groupPatch\"\noptional = true\ndoc = \"x\"\n",
            "reaches itself", "a def that refers to its own patch");

    // ---- radiance_switch (spec section 11 amendment 11): a bound flag that takes no value; presence is the flag ----
    {
        bc::contract::Registry d;
        std::string why;
        auto sw = [&](const std::string& attrs) {
            return std::string(kBase) + "\n[[field]]\npath = \"/spec/f\"\n" + attrs + "doc = \"A flag.\"\n";
        };
        const std::string bind = "radiance_option = \"--flag\"\nradiance_config = \"Config.flag\"\n";
        const std::string one = "kind = \"enum\"\nvalues = [\"on\"]\ncpp_type = \"FlagOn\"\n";
        check(bc::contract::load_registry(sw(bind + "radiance_switch = true\n" + one), "t", &d, &why), "a switch is an enum of the one value on: " + why);
        refused(sw(bind + "radiance_switch = true\nkind = \"enum\"\nvalues = [\"on\", \"off\"]\ncpp_type = \"FlagOn\"\n"), "one value",
                "a switch with a second spelling");
        refused(sw(bind + "radiance_switch = true\nkind = \"string\"\n"), "one value", "a switch that is not an enum");
        refused(sw("radiance_switch = true\n" + one), "needs a radiance_option", "a switch with no binding");
        bc::contract::Registry plain;
        check(bc::contract::load_registry(sw(bind + one), "t", &plain, &why), "the same field without the switch loads: " + why);
        check(bc::contract::emit_types(d).find("\"--flag\", \"Config.flag\", true,") != std::string::npos, "the field table carries the switch");
    }

    // the real registry loads and generates
    // ---- defaults (spec section 7): a literal of the field's own kind, from a named place, fitting the field's bounds ----
    {
        auto with = [&](const std::string& extra) {
            return replaced("[[field]]\npath = \"/spec/n\"\nkind = \"ref\"\nref = \"uint\"\n",
                            "[[field]]\npath = \"/spec/n\"\nkind = \"ref\"\nref = \"uint\"\n" + extra);
        };
        bc::contract::Registry d;
        check(bc::contract::load_registry(with("default = 7\ndefault_source = \"setting:R3_SOME_COUNT\"\n"), "t", &d, &why),
              "a default on a ref to an integer def loads: " + why);
        const auto schema2 = nlohmann::json::parse(bc::contract::emit_schema(d));
        check(schema2["properties"]["spec"]["properties"]["n"]["default"] == 7, "the schema carries the default");
        check(bc::contract::emit_types(d).find("\"7\", \"setting:R3_SOME_COUNT\"") != std::string::npos,
              "the field table carries the default and its source");
        refused(with("default = 7\n"), "go together", "a default without its source");
        refused(with("default_source = \"setting:R3_SOME_COUNT\"\n"), "go together", "a source without its default");
        refused(with("default = \"7\"\ndefault_source = \"setting:R3_X\"\n"), "integer default must be an integer", "a wrong-typed default");
        refused(with("default = -1\ndefault_source = \"setting:R3_X\"\n"), "outside the field's numeric bounds", "a default below the bound");
        refused(with("default = 7\ndefault_source = \"somewhere\"\n"), "default_source is", "an unknown kind of source");
        refused(with("default = 7\ndefault_source = \"radiance:Config.max_seqs\"\n"), "must name the field's own radiance_config",
                "a radiance source that is not the field's binding");
        refused(replaced("path = \"/spec\"\nkind = \"object\"\ncpp = \"Spec\"\n",
                         "path = \"/spec\"\nkind = \"object\"\ncpp = \"Spec\"\ndefault = 1\ndefault_source = \"setting:R3_X\"\n"),
                "cannot have a default", "a default on a container");

        // a default must be what its own schema accepts: a const, a pattern, a date format
        refused(replaced("path = \"/metadata/contract_version\"\nkind = \"integer\"\nconst = 1\n",
                         "path = \"/metadata/contract_version\"\nkind = \"integer\"\nconst = 1\ndefault = 2\ndefault_source = \"setting:R3_X\"\n"),
                "is not the field's const", "a default that is not the const");
        check(bc::contract::load_registry(replaced("path = \"/metadata/contract_version\"\nkind = \"integer\"\nconst = 1\n",
                                                  "path = \"/metadata/contract_version\"\nkind = \"integer\"\nconst = 1\ndefault = 1\ndefault_source = \"setting:R3_X\"\n"),
                                        "t", &d, &why),
              "a default equal to the const loads: " + why);

        auto string_field = [&](const std::string& attrs) {
            return std::string(kBase) + "\n[[field]]\npath = \"/spec/s\"\nkind = \"string\"\n" + attrs + "doc = \"A string.\"\n";
        };
        const std::string src = "default_source = \"setting:R3_X\"\n";
        refused(string_field("pattern = \"^gfx[0-9a-f]+$\"\nmax_length = 32\ndefault = \"invalid\"\n" + src), "does not match the field's pattern",
                "a default that does not match the pattern");
        check(bc::contract::load_registry(string_field("pattern = \"^gfx[0-9a-f]+$\"\nmax_length = 32\ndefault = \"gfx1100\"\n" + src), "t", &d, &why),
              "a default that matches the pattern loads: " + why);
        refused(string_field("format = \"date\"\ndefault = \"2026-13-40\"\n" + src), "is not a date", "a default that is not a date");
        refused(string_field("format = \"date\"\ndefault = \"2026-02-31\"\n" + src), "is not a date", "a day that does not exist");
        refused(string_field("format = \"date\"\ndefault = \"2025-02-29\"\n" + src), "is not a date", "29 February in a common year");
        check(bc::contract::load_registry(string_field("format = \"date\"\ndefault = \"2024-02-29\"\n" + src), "t", &d, &why),
              "29 February in a leap year loads: " + why);
        // length is counted in characters, not bytes
        refused(string_field("min_length = 2\nmax_length = 2\ndefault = \"\xC3\xA9\"\n" + src), "length bounds", "one multibyte character is below min_length 2");
        check(bc::contract::load_registry(string_field("min_length = 1\nmax_length = 1\ndefault = \"\xC3\xA9\"\n" + src), "t", &d, &why),
              "one multibyte character fits length 1: " + why);
        check(bc::contract::load_registry(string_field("format = \"date\"\ndefault = \"2026-11-03\"\n" + src), "t", &d, &why),
              "a date default loads: " + why);

        // verification against the sources: equal passes; a divergence names both values; a non-literal is no source
        const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "bc-contract-defaults";
        std::filesystem::create_directories(tmp / "core");
        auto write = [&](const std::filesystem::path& file, const std::string& body) { std::ofstream(file, std::ios::trunc) << body; };
        write(tmp / "core" / "rad_core.h", "struct Config {\n    int64_t max_seqs = 256;   /* comment (with parens) */\n    int64_t derived = compute();\n};\n");
        write(tmp / "comp.toml", "[setting.R3_SOME_COUNT]\ndefault = \"7\"\nstatus = \"x\"\n");
        auto verify = [&](const std::string& registry_text, std::string* out) {
            bc::contract::Registry v;
            std::string e;
            if (!bc::contract::load_registry(registry_text, "t", &v, &e)) { *out = "load: " + e; return false; }
            return bc::contract::verify_defaults(v, tmp.string(), {(tmp / "comp.toml").string()}, out);
        };
        std::string msg;
        check(verify(with("default = 7\ndefault_source = \"setting:R3_SOME_COUNT\"\n"), &msg), "a setting default equal to its source: " + msg);
        check(!verify(with("default = 8\ndefault_source = \"setting:R3_SOME_COUNT\"\n"), &msg) && msg.find("source says 7") != std::string::npos,
              "a diverging setting default: " + msg);
        check(!verify(with("default = 8\ndefault_source = \"setting:R3_MISSING\"\n"), &msg) && msg.find("no [setting.R3_MISSING]") != std::string::npos,
              "a setting the component files do not have: " + msg);
        const std::string cfg = "radiance_option = \"--max-num-seqs\"\nradiance_config = \"Config.max_seqs\"\n";
        check(verify(with(cfg + "default = 256\ndefault_source = \"radiance:Config.max_seqs\"\n"), &msg),
              "a Config default equal to its initialiser, a comment with parentheses notwithstanding: " + msg);
        check(!verify(with(cfg + "default = 255\ndefault_source = \"radiance:Config.max_seqs\"\n"), &msg) && msg.find("source says 256") != std::string::npos,
              "a diverging Config default: " + msg);
        const std::string cfg2 = "radiance_option = \"--derived\"\nradiance_config = \"Config.derived\"\n";
        check(!verify(with(cfg2 + "default = 1\ndefault_source = \"radiance:Config.derived\"\n"), &msg) && msg.find("not a simple literal") != std::string::npos,
              "an initialiser that is an expression is no source: " + msg);
        // a commented-out initialiser is not the declaration, nor is text inside a string; two real ones are ambiguous
        write(tmp / "core" / "rad_core.h",
              "struct Config {\n    int64_t max_seqs = 256;\n    // int64_t host_headroom_mib = 4096;\n    int64_t host_headroom_mib = 1;\n"
              "    /* int64_t hidden = 5; */ const char* s = \"int64_t quoted = 9;\";\n};\n");
        const std::string cfg3 = "radiance_option = \"--host-headroom-mib\"\nradiance_config = \"Config.host_headroom_mib\"\n";
        check(!verify(with(cfg3 + "default = 4096\ndefault_source = \"radiance:Config.host_headroom_mib\"\n"), &msg) && msg.find("source says 1") != std::string::npos,
              "the real initialiser (1), not the commented one (4096), is the source: " + msg);
        check(verify(with(cfg3 + "default = 1\ndefault_source = \"radiance:Config.host_headroom_mib\"\n"), &msg), "and the real one verifies: " + msg);
        // text inside a string literal is never a declaration; a raw string or a digit separator does not confuse the scan
        write(tmp / "core" / "rad_core.h", "struct Config {\n    const char* decoy = \"; int64_t max_seqs = 256;\";\n};\n");
        check(!verify(with(cfg + "default = 256\ndefault_source = \"radiance:Config.max_seqs\"\n"), &msg) && msg.find("no `= <literal>;` initialiser") != std::string::npos,
              "a declaration inside a string literal certifies nothing: " + msg);
        write(tmp / "core" / "rad_core.h", "struct Config {\n    const char* raw = R\"x(; int64_t max_seqs = 256;)x\";\n    int64_t max_seqs = 1'000;\n};\n");
        check(!verify(with(cfg + "default = 256\ndefault_source = \"radiance:Config.max_seqs\"\n"), &msg) && msg.find("source says 1000") != std::string::npos,
              "a raw string is a literal and 1'000 reads as 1000: " + msg);
        check(verify(with(cfg + "default = 1000\ndefault_source = \"radiance:Config.max_seqs\"\n"), &msg), "the digit-separated initialiser verifies: " + msg);
        // a string default against a plain string initialiser (the literal's text comes back from the code-only scan)
        write(tmp / "core" / "rad_core.h", "struct Config {\n    const char* mode = \"exact\";   // \"wht6\"\n};\n");
        const std::string strcfg = "radiance_option = \"--mode\"\nradiance_config = \"Config.mode\"\n";
        check(verify(string_field(strcfg + "default = \"exact\"\ndefault_source = \"radiance:Config.mode\"\n"), &msg), "a string default equal to its initialiser: " + msg);
        check(!verify(string_field(strcfg + "default = \"wht6\"\ndefault_source = \"radiance:Config.mode\"\n"), &msg) && msg.find("source says \"exact\"") != std::string::npos,
              "a string default diverging from its initialiser (the commented value is not it): " + msg);
        // a raw string with quotes inside it (plain and every encoding prefix) hides the declaration-like text it holds
        for (const char* prefix : {"", "u8", "u", "U", "L"}) {
            write(tmp / "core" / "rad_core.h",
                  std::string("struct Config {\n    const char* decoy = ") + prefix + "R\"z(x\"; int64_t max_seqs = 256; \"y)z\";\n};\n");
            check(!verify(with(cfg + "default = 256\ndefault_source = \"radiance:Config.max_seqs\"\n"), &msg) && msg.find("no `= <literal>;` initialiser") != std::string::npos,
                  std::string("a declaration inside a ") + prefix + "R raw string with quotes certifies nothing: " + msg);
        }
        write(tmp / "core" / "rad_core.h", "struct Config {\n    int64_t max_seqs = 256;\n    int64_t max_seqs = 256;\n};\n");
        check(!verify(with(cfg + "default = 256\ndefault_source = \"radiance:Config.max_seqs\"\n"), &msg) && msg.find("declared more than once") != std::string::npos,
              "a member declared twice is ambiguous: " + msg);
        std::filesystem::remove_all(tmp);
    }

    std::ifstream in(std::string(BC_CONTRACT_SOURCE_DIR) + "/contract/serving.toml", std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    bc::contract::Registry real;
    check(bc::contract::load_registry(text.str(), "serving.toml", &real, &why), "the v2 registry loads: " + why);
    if (failures) return 1;
    kv_cache_dtype_parser_guard(real);
    config_binding_guard(real);
    if (failures) return 1;
    check(bc::contract::generate_all(real).size() == 5, "five generated files");
    if (failures) return 1;
    std::printf("ok\n");
    return 0;
}
