#include "front_catalog.h"
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace bc::serving::front;
using namespace std::chrono_literals;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("front queue check failed");
}

static void one(const std::vector<Event>& actions, Action action, Id id, const std::string& config) {
    check(actions.size() == 1 && actions.front().action == action &&
          actions.front().id == id && actions.front().config == config);
}

static void catalog_test(const char* shipped) {
    namespace fs = std::filesystem;
    char tmp[] = "/tmp/bc-front-XXXXXX";
    check(mkdtemp(tmp) != nullptr);
    const fs::path root(tmp);
    const auto local = root / "local", second = root / "second", models = root / "models";
    const auto home = root / "releases/bc-radiance-2100.0.0/radiance_home";
    fs::create_directory(local);
    fs::create_directory(second);
    fs::create_directory(models);
    std::ofstream(models / "good.rad") << "fixture";
    std::ofstream(root / "outside.rad") << "fixture";
    fs::create_symlink(root / "outside.rad", models / "outside.rad");
    auto write = [](fs::path where, std::string file, std::string host = "127.0.0.1") {
        std::ofstream(where) << "server: {host: " << host << ", port: 9000}\n"
                            << "models: {alias: {model: " << file << "}}\n";
    };
    write(second / "one.yaml", "good.rad");
    write(second / "two.yaml", "good.rad");
    write(local / "one.yaml", "missing.rad");
    write(local / "three.yaml", "outside.rad");
    auto found = catalog({local, second}, home, models, 9001);
    check(found.routes.size() == 1 && found.routes[0].config == "two" && found.routes[0].model == "alias");
    check(found.left_out.size() == 2);
    // The folder follows main: one unreadable layout and one for a newer release leave the third one served.
    const auto follows = root / "follows";
    fs::create_directory(follows);
    write(follows / "fits.yaml", "good.rad");
    write(follows / "newer.yaml", "good.rad");
    std::ofstream(follows / "newer.yaml", std::ios::app) << "x-bigcherry: {min-release: \"2100.0.1\"}\n";
    std::ofstream(follows / "broken.yaml") << "models: [\n";
    found = catalog({follows}, home, models, 9001);
    check(found.routes.size() == 1 && found.routes[0].config == "fits" && found.left_out.size() == 2);
    check(found.left_out[0].find("broken.yaml: ") != std::string::npos);
    check(found.left_out[1].find("newer.yaml: ") != std::string::npos && found.left_out[1].find("2100.0.1") != std::string::npos);
    // The front's own port and a layout open to the network are left out as well.
    check(catalog({second}, home, models, 9000).routes.empty());
    write(local / "two.yaml", "good.rad", "0.0.0.0");
    check(catalog({local, second}, home, models, 9001).routes.empty());
    if (shipped) {
        auto entries = bc::serving::config_init::candidates({shipped}, {}, {});
        for (const auto& c : entries) {
            const fs::path file = c.doc.at("models").begin().value().at("model").get<std::string>();
            check(file.is_relative() && file.string().find("..") == std::string::npos);
            fs::create_directories((models / file).parent_path());
            std::ofstream(models / file) << "fixture";
        }
        const auto available = catalog({shipped}, root, models, 9001);   // no release folder: min-release is not checked
        for (const auto& line : available.left_out) std::cerr << line << '\n';
        check(!available.routes.empty() && available.left_out.empty() && available.routes.size() == entries.size());
        std::cout << available.routes.size() << " configs discovered\n";
    }
    fs::remove_all(root);
}

int main(int argc, char** argv) {
    catalog_test(argc > 1 ? argv[1] : nullptr);
    const Time t{};
    const auto end = t + 15min;
    try {
        Access network(false, "");
        return 1;
    } catch (const std::invalid_argument&) {}
    check(Access(true, "").allows({}));
    Access auth(false, "secret");
    check(!auth.allows({}) && !auth.allows({"Bearer wrong!"}));
    check(!auth.allows({"Bearer secret", "Bearer secret"}));
    check(auth.allows({"Bearer secret"}));

    const std::vector<Route> configs{{"pair", "flash", 9010}, {"four", "flash", 9011}, {"small", "q", 9012}};
    const std::vector<std::string> key{"Bearer secret"};
    const Routes routes(auth, configs, {});
    for (const auto& denied : {routes.resolve({}, {}), routes.resolve({}, "pair"),
                               routes.resolve({"Bearer invalid"}, "flash")})
        check(denied.status == 401 && !denied.route && denied.names.empty());
    check(routes.resolve(key, {}).names == std::vector<std::string>({"four", "pair", "small"}));
    const auto ambiguous = routes.resolve(key, "flash");
    check(ambiguous.status == 404 && !ambiguous.route &&
          ambiguous.names == std::vector<std::string>({"four", "pair"}));
    check(routes.resolve(key, "q").route->config == "small");
    check(routes.resolve(key, "pair").route->model == "flash");
    check(routes.resolve(key, "unknown").status == 404);
    const Routes preferred(auth, configs, {{"flash", "four"}});
    check(preferred.resolve(key, "flash").route->port == 9011);
    try {
        Routes invalid(auth, configs, {{"flash", "small"}});
        return 1;
    } catch (const std::invalid_argument&) {}

    Queue q(10s);
    one(q.request(1, "a", t, end), Action::start, 0, "a");
    one(q.ready(t), Action::relay, 1, "a");
    one(q.request(2, "a", t, end), Action::relay, 2, "a");
    check(q.request(3, "b", t, end).empty());
    check(q.state() == State::draining);
    check(q.request(4, "a", t, end).empty());
    check(q.done(1, t).empty());
    one(q.done(2, t), Action::stop, 0, "a");
    check(q.dispatch(t).empty());
    one(q.exited(t, ""), Action::start, 0, "b");
    one(q.ready(t), Action::relay, 3, "b");
    one(q.done(3, t), Action::stop, 0, "b");
    one(q.exited(t, ""), Action::start, 0, "a");
    check(q.request(5, "a", t, end).empty());
    auto failed = q.exited(t, "start refused");
    check(failed.size() == 2 && failed[0].id == 4 && failed[1].id == 5);
    for (const auto& e : failed) check(e.action == Action::unavailable && e.reason == "start refused");
    one(q.request(6, "a", t, end), Action::start, 0, "a");
    one(q.ready(t), Action::relay, 6, "a");
    check(q.request(7, "b", t, t + 1s).empty());
    check(q.deadline() == t + 1s);
    one(q.dispatch(t + 1s), Action::unavailable, 7, "b");
    check(q.state() == State::loaded && q.deadline() == Time::max());
    check(q.request(8, "b", t + 2s, end).empty());
    check(q.request(9, "a", t + 2s, end).empty());
    one(q.done(8, t + 2s), Action::relay, 9, "a");
    check(q.done(6, t + 2s).empty());
    check(q.done(9, t + 3s).empty());
    check(q.deadline() == t + 13s);
    one(q.dispatch(q.deadline()), Action::stop, 0, "a");
    check(q.exited(t + 14s, "").empty());

    Queue stop;
    one(stop.request(1, "a", t, end), Action::start, 0, "a");
    one(stop.ready(t), Action::relay, 1, "a");
    check(stop.request(2, "b", t, end).empty());
    auto actions = stop.shutdown(t);
    check(actions.size() == 2 && actions[0].action == Action::unavailable && actions[1].action == Action::cancel);
    one(stop.done(1, t), Action::stop, 0, "a");
    check(stop.exited(t, "").empty());
    one(stop.request(3, "b", t, end), Action::unavailable, 3, "b");
}
