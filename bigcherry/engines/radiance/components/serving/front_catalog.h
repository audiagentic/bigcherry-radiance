#pragma once

#include "config_init.h"
#include "config_loader.h"
#include "front_routes.h"

namespace bc::serving::front {

struct Catalog {
    std::vector<Route> routes;
    std::vector<std::string> left_out;   // one line for each layout that is not served: which one and why
};

// Use the same precedence as serve. A layout hidden by an earlier folder stays hidden when that folder's file cannot
// be served, otherwise discovery and launch disagree. The folders follow main, so one of them can hold a layout that
// this engine cannot serve: it is left out with its reason and the others are served.
inline Catalog catalog(const std::vector<std::filesystem::path>& given, const std::filesystem::path& radiance_home,
                       const std::filesystem::path& model_root, int public_port) {
    namespace fs = std::filesystem;
    const auto root = fs::canonical(model_root);
    Catalog out;
    std::set<std::string> seen;
    for (const auto& c : config_init::candidates(config_dirs(given), {}, {}, &out.left_out)) {
        if (c.path != config_yaml_for(c.name, given) || !seen.insert(c.name).second) continue;
        try {
            const auto need = [](bool ok, const char* why) { if (!ok) throw std::invalid_argument(why); };
            need(!c.name.starts_with("-"), "a name cannot start with -");
            const auto& models = c.doc.at("models");
            need(models.size() == 1, "it has more than one model");
            const auto model = models.begin();
            const auto file = root / model.value().value("model", "");
            std::error_code error;
            need(fs::is_regular_file(file, error), "its model file is not under the model root");
            const auto relative = fs::canonical(file).lexically_relative(root);
            need(!relative.empty() && *relative.begin() != "..", "its model file is outside the model root");
            const auto& server = c.doc.at("server");
            need(server.value("host", "") == "127.0.0.1", "its server.host is not 127.0.0.1");
            const auto& port = server.at("port");
            need(port.is_number_integer() && port >= 1 && port <= 65535, "its server.port is not a port");
            need(port != public_port, "its server.port is the front's own port");
            if (c.doc.contains("x-bigcherry") && c.doc.at("x-bigcherry").contains("min-release"))
                (void)check_min_release(c.name, c.doc.at("x-bigcherry").at("min-release").get<std::string>(), radiance_home);
            out.routes.push_back({c.name, model.key(), port.get<int>()});
        } catch (const std::exception& error) {
            out.left_out.push_back(c.path.string() + ": " + error.what());
        }
    }
    return out;
}
} // namespace bc::serving::front
