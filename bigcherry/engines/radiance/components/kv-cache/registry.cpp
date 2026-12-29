#include "cache_method.h"

namespace bc::kv_cache {
namespace {
struct Entry {
    std::string_view name;
    std::unique_ptr<CacheMethod> (*make)();
};
constexpr Entry kMethods[] = {{"copy-all", make_copy_all}, {"overlap", [] { return make_overlap(); }}};
}  // namespace

const std::vector<std::string_view>& cache_method_names() {
    static const std::vector<std::string_view> names = [] {
        std::vector<std::string_view> v;
        for (const Entry& e : kMethods) v.push_back(e.name);
        return v;
    }();
    return names;
}

bool is_cache_method(std::string_view name) {
    for (const Entry& e : kMethods)
        if (e.name == name) return true;
    return false;
}

std::unique_ptr<CacheMethod> make_cache_method(std::string_view name) {
    if (name.empty()) name = kDefaultCacheMethod;
    for (const Entry& e : kMethods)
        if (e.name == name) return e.make();
    return nullptr;
}

std::string cache_method_list() {
    std::string out;
    for (const Entry& e : kMethods) {
        if (!out.empty()) out += ", ";
        out += e.name;
    }
    return out;
}

}  // namespace bc::kv_cache
