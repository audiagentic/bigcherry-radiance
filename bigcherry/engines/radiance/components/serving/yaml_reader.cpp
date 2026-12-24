#include "yaml_reader.h"

#include <ryml.hpp>

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace bc::serving {
namespace {

using Json = nlohmann::json;

std::string text_of(c4::csubstr s) { return std::string(s.str, s.len); }

Json scalar(const ryml::ConstNodeRef& node, bool value_side_key) {
    const c4::csubstr s = value_side_key ? node.key() : node.val();
    const bool quoted = value_side_key ? node.is_key_quoted() : node.is_val_quoted();
    const std::string t = text_of(s);
    if (quoted) return t;
    if (t.empty() || t == "~" || t == "null" || t == "Null" || t == "NULL") return nullptr;
    if (t == "true" || t == "True" || t == "TRUE") return true;
    if (t == "false" || t == "False" || t == "FALSE") return false;
    // Integers (decimal, no leading plus handling beyond from_chars), then floats; anything else is a string.
    int64_t i = 0;
    const char* end = t.data() + t.size();
    if (auto [p, ec] = std::from_chars(t.data(), end, i); ec == std::errc{} && p == end) return i;
    // Decimal floats only: strtod would also take hexadecimal ones (0x1.8p1).
    if (t.find_first_not_of("0123456789+-.eE") != std::string::npos)
        return t;
    char* stop = nullptr;
    const double d = std::strtod(t.c_str(), &stop);
    if (stop == t.c_str() + t.size() && std::isfinite(d) && (t.find('.') != std::string::npos ||
                                                             t.find('e') != std::string::npos ||
                                                             t.find('E') != std::string::npos))
        return d;
    return t;
}

Json convert(const ryml::ConstNodeRef& node, const std::string& what) {
    if (node.has_val_anchor() || node.has_key_anchor() || node.is_ref() || node.is_key_ref())
        throw std::runtime_error("YAML anchors and aliases are not accepted");
    if (node.has_val_tag() || node.has_key_tag())
        throw std::runtime_error("YAML tags are not accepted");
    if (node.is_map()) {
        Json out = Json::object();
        for (const ryml::ConstNodeRef& child : node.children()) {
            const std::string key = text_of(child.key());
            if (key == "<<")
                throw std::runtime_error("YAML merge keys are not accepted");
            if (out.contains(key))
                throw std::runtime_error("duplicate key '" + key + "'");
            out[key] = convert(child, what);
        }
        return out;
    }
    if (node.is_seq()) {
        Json out = Json::array();
        for (const ryml::ConstNodeRef& child : node.children())
            out.push_back(convert(child, what));
        return out;
    }
    if (node.has_val())
        return scalar(node, false);
    return nullptr;
}

} // namespace

Json parse_yaml(std::string_view text, const std::string& what) {
    std::string copy(text);
    ryml::Callbacks callbacks = ryml::get_callbacks();
    callbacks.set_error_basic([](c4::csubstr msg, const ryml::ErrorDataBasic&, void*) {
        throw std::runtime_error(text_of(msg));
    });
    callbacks.set_error_parse([](c4::csubstr msg, const ryml::ErrorDataParse& data, void*) {
        throw std::runtime_error("line " + std::to_string(data.ymlloc.line) + ": " + text_of(msg));
    });
    callbacks.set_error_visit([](c4::csubstr msg, const ryml::ErrorDataVisit&, void*) {
        throw std::runtime_error(text_of(msg));
    });
    try {
        ryml::Tree tree(callbacks);
        ryml::parse_in_place(ryml::to_substr(copy), &tree);
        if (tree.empty() || tree.root_id() == ryml::NONE)
            return nullptr;
        const ryml::ConstNodeRef root = tree.rootref();
        if (root.is_stream()) {
            if (root.num_children() != 1)
                throw std::runtime_error("only one document per file is accepted");
            return convert(root.child(0), what);
        }
        return convert(root, what);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(what + ": " + error.what());
    }
}

} // namespace bc::serving
