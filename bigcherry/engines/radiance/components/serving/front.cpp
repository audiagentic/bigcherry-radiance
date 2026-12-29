#include "callback_boundary.h"
#include "front.h"
#include "front_catalog.h"
#include "keep_disk.h"
#include "session_control.h"
#include "session_limits.h"
#include "sha256.h"

#include <httplib.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/inotify.h>
#include <sys/signalfd.h>
#include <sys/wait.h>
#include <unistd.h>

#include <charconv>
#include <condition_variable>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

namespace bc::serving::front {
namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;

int number(std::string_view value, int max) {
    int n = 0;
    auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (ec != std::errc{} || ptr != value.data() + value.size() || n <= 0 || n > max)
        throw std::invalid_argument("front: invalid positive number");
    return n;
}

std::chrono::seconds duration(std::string_view value) {
    int scale = 1;
    if (value.ends_with('h')) scale = 3600;
    if (value.ends_with('m')) scale = 60;
    if (scale > 1 || value.ends_with('s')) value.remove_suffix(1);
    return std::chrono::seconds(number(value, INT_MAX / scale) * scale);
}

struct Options {
    fs::path exe = fs::read_symlink("/proc/self/exe"), run, root, work;
    std::vector<fs::path> dirs;
    std::vector<std::string> prefix;
    std::map<std::string, std::string> defaults;
    std::string host = "127.0.0.1", key_env;
    int port = 8080;
    bool power = false, keep = true, disk = false, overflow = false;
    std::chrono::milliseconds wait = Timing{}.health_timeout, idle{};

    Options(int argc, char** argv) {
        for (int i = 2; i < argc; ++i) {
            std::string arg(argv[i]);
            if (arg == "--allow-power-apply") { power = true; continue; }
            if (++i == argc) throw std::invalid_argument("front: missing argument for " + arg);
            std::string v(argv[i]);
            if (v.empty()) throw std::invalid_argument("front: empty argument for " + arg);
            if (arg == "--host") host = v;
            else if (arg == "--port") port = number(v, 65535);
            else if (arg == "--api-key-env") key_env = v;
            else if (arg == "--run-dir") run = fs::absolute(v);
            else if (arg == "--work-root") work = fs::absolute(v);
            else if (arg == "--model-root") root = fs::absolute(v);
            else if (arg == "--configs") dirs.push_back(fs::absolute(v));
            else if (arg == "--swap-wait") wait = duration(v);
            else if (arg == "--keep-cache") {
                if (v != "ram" && v != "disk" && v != "off")
                    throw std::invalid_argument("front: --keep-cache is ram, disk or off");
                keep = v == "ram";
                disk = v == "disk";
            } else if (arg == "--keep-cache-overflow") {
                if (v != "disk" && v != "drop")
                    throw std::invalid_argument("front: --keep-cache-overflow is disk or drop");
                overflow = v == "disk";
            }
            else if (arg == "--idle-stop") idle = duration(v);
            else if (arg == "--hold") {
                std::istringstream words(v);
                for (std::string word; words >> word;) prefix.push_back(word);
                if (prefix.empty()) throw std::invalid_argument("front: empty hold command");
            } else if (arg == "--default") {
                const auto pos = v.find('=');
                if (pos == std::string::npos || !defaults.emplace(v.substr(0, pos), v.substr(pos + 1)).second)
                    throw std::invalid_argument("front: expected unique model=config");
            } else throw std::invalid_argument("front: unknown option " + arg);
        }
        if (overflow && !keep) throw std::invalid_argument("front: disk overflow requires --keep-cache ram");
        if (run.empty() || work.empty() || !fs::is_directory(root))
            throw std::invalid_argument("front: need --run-dir, --work-root and --model-root");
    }

    // RSC38: where the models keep their RAM cache over a swap. In shared memory, one folder a front run folder, so
    // two fronts never read each other's files.
    fs::path kept() const {
        return fs::path("/dev/shm") /
               ("bc-front-" + std::to_string(getuid()) + "-" + sha256_hex(run.string()).substr(0, 16));
    }

    fs::path disk_folder() const { return work / "cache" / "kept" / kept().filename(); }

    Access access() const {
        in_addr addr{};
        if (inet_pton(AF_INET, host.c_str(), &addr) != 1)
            throw std::invalid_argument("front: --host must be an IPv4 address");
        std::string key;
        if (!key_env.empty()) {
            const auto* value = std::getenv(key_env.c_str());
            if (!value || !*value) throw std::invalid_argument("front: API key is unset or empty");
            key = value;
            if (unsetenv(key_env.c_str())) throw std::runtime_error("front: cannot isolate API key");
        }
        return Access((ntohl(addr.s_addr) >> 24) == 127, std::move(key));
    }
};

struct Descriptor {
    int fd;
    explicit Descriptor(int value) : fd(value) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "front");
    }
    Descriptor(const Descriptor&) = delete;
    ~Descriptor() { close(fd); }
};

// Whether the client has left. A check that throws counts as a departure.
struct Client {
    callback::Guarded<bool()> closed;
    bool gone() const {
        const auto answer = closed.invoke("front.client");
        return !answer || answer.value();
    }
};

struct Ticket {
    std::condition_variable changed;
    bool admitted = false;
    std::string error;
    Client client;
    httplib::Client engine;
    explicit Ticket(int port) : engine("127.0.0.1", port) {}
};

// HTTP workers own their upstream connections. Only the manager starts and
// reaps children. A session record rename wakes the manager for a status check.
class Front {
    const Options& opt;
    const Routes routes;
    Queue queue;
    std::mutex mutex;
    std::map<Id, Ticket*> jobs;
    Id serial = 0;
    Descriptor wake{eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)};
    std::deque<Event> pending;
    pid_t pid = -1;
    using Identity = std::pair<int, std::string>;
    Identity previous_record{};
    Identity serving_record{};   // the session the relayed requests go to (RUM31)
    static Identity identity(const std::optional<Json>& record) {
        if (!record) return {};
        return {record->value("owner_pid", 0), record->value("started_at", "")};
    }
    Time status_retry = Time::max();
    int port = 0;
    bool closing = false, unsafe_exit = false;
    httplib::Server server;

    void signal_manager() {
        eventfd_write(wake.fd, 1);
    }
    void apply(const std::vector<Event>& events) {
        for (const auto& e : events) {
            if (e.action == Action::start || e.action == Action::stop) {
                pending.push_back(e);
                signal_manager();
                continue;
            }
            Ticket& t = *jobs.at(e.id);
            if (e.action == Action::relay) t.admitted = true;
            else {
                t.error = e.reason;
                if (e.action == Action::cancel) t.engine.stop();
            }
            t.changed.notify_one();
        }
    }
    struct Finish {
        Front& front;
        Id id;
        ~Finish() {
            std::lock_guard lock(front.mutex);
            front.jobs.erase(id);
            front.apply(front.queue.done(id, Clock::now()));
            front.signal_manager();
        }
    };

    // RUM31: why the engine's connection dropped, as the session's owner recorded it: the owner writes it as soon as it
    // has seen the exits, so this waits a few seconds at most. Empty when it says nothing. Called without the mutex.
    std::string gone_cause(const Identity& of, const Client& client) const {
        const auto until = Clock::now() + 3s;
        for (;;) {
            const auto record = session::read_record(opt.run);
            if (record && identity(record) == of) {
                for (const auto& e : record->value("events", Json::array()))
                    if (e.value("kind", "") == "child_gone") return e.value("cause", "");
                const auto state = record->value("state", "");
                if (state == "stopped" || state == "failed") return {};
            }
            if (client.gone() || Clock::now() >= until) return {};
            std::this_thread::sleep_for(100ms);
        }
    }

    static void error(httplib::Response& res, int status, const std::string& why) {
        res.status = status;
        if (status == 503) res.set_header("Retry-After", "1");
        if (status == 401) res.set_header("WWW-Authenticate", "Bearer");
        res.set_content(Json{{"error", {{"message", why}}}}.dump(), "application/json");
    }

    void relay(const Route& route, const std::string& path, const std::string& body,
               const Client& client, httplib::Response* res, httplib::DataSink* sink) {
        Ticket ticket(route.port);
        ticket.client = client;
        std::unique_lock lock(mutex);
        const Id id = ++serial;
        jobs.emplace(id, &ticket);
        const auto now = Clock::now();
        apply(queue.request(id, route.config, now, now + opt.wait));
        signal_manager();
        lock.unlock();
        Finish finish{*this, id};
        auto fail = [&](const std::string& why) {
            if (res) return error(*res, 503, why);
            const auto data = "event: error\ndata: " + Json{{"error", {{"message", why}}}}.dump() + "\n\n";
            sink->write(data.data(), data.size());
        };
        {
            std::unique_lock guard(mutex);
            while (ticket.error.empty() && !ticket.admitted) {
                if (ticket.changed.wait_until(guard, std::min(now + opt.wait, Clock::now() + 2s))
                    == std::cv_status::timeout) {
                    apply(queue.dispatch(Clock::now()));
                    if (ticket.admitted || !ticket.error.empty()) break;
                    guard.unlock();
                    if (client.gone() || (sink && !sink->write(": waiting\n\n", 11))) return;
                    guard.lock();
                }
            }
            if (!ticket.error.empty()) {
                const auto why = ticket.error;
                guard.unlock();
                return fail(why);
            }
        }
        if (client.gone()) return;
        httplib::Request request;
        request.method = "POST";
        request.path = path;
        request.set_header("Content-Type", "application/json");
        request.body = body;
        httplib::Response reply;
        httplib::Error err{};
        ticket.engine.set_read_timeout(-1); // swap-wait never limits active generation
        std::string upstream_error;
        int failed_status = 0;
        if (sink) {
            request.response_handler = [&](const httplib::Response& response) {
                if (response.status < 200 || response.status >= 300) failed_status = response.status;
                return true;
            };
            request.content_receiver = [&](const char* data, size_t size, size_t, size_t) {
                if (failed_status) {
                    constexpr size_t limit = 64 * 1024;
                    upstream_error.append(data, std::min(size, limit - upstream_error.size()));
                    return upstream_error.size() < limit;
                }
                return !client.gone() && sink->write(data, size);
            };
        }
        {
            std::unique_lock guard(mutex);
            if (!ticket.error.empty()) {
                const auto why = ticket.error;
                guard.unlock();
                return fail(why);
            }
        }
        Identity session_of_request;
        {
            std::lock_guard guard(mutex);
            session_of_request = serving_record;
        }
        const bool sent = ticket.engine.send(request, reply, err);
        if (failed_status) {
            const Json detail = {{"status", failed_status}, {"body", upstream_error}};
            const auto data = "event: error\ndata: " +
                Json{{"error", detail}}.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
            sink->write(data.data(), data.size());
            return;
        }
        if (!sent) {
            {
                std::unique_lock guard(mutex);
                // A stop or a swap this front asked for has its own reason.
                if (!ticket.error.empty() || closing || queue.state() == State::stopping) {
                    guard.unlock();
                    return fail("managed connection closed");
                }
            }
            if (client.gone()) return;
            const auto cause = gone_cause(session_of_request, client);
            return fail(cause.empty() ? "managed connection closed" : "managed connection closed: " + cause);
        }
        if (res) {
            res->status = reply.status;
            res->set_content(std::move(reply.body), reply.get_header_value("Content-Type", "application/json"));
        }
    }

    void endpoints() {
        server.new_task_queue = [] { return new httplib::ThreadPool(8, 32, 64); };
        server.set_payload_max_length(512 * 1024 * 1024);
        server.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
            if (routes.resolve(credentials(req), {}).status == 401) {
                error(res, 401, "unauthorized");
                return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });
        server.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
            auto list = Json::array();
            std::lock_guard lock(mutex);
            for (const auto& name : routes.resolve(credentials(req), {}).names) {
                const char* state = "idle";
                if (name == queue.current()) {
                    switch (queue.state()) {
                        case State::loading: state = "loading"; break;
                        case State::loaded: state = "loaded"; break;
                        case State::draining: state = "draining"; break;
                        case State::stopping: state = "stopping"; break;
                        default: break;
                    }
                }
                list.push_back({{"id", name}, {"object", "model"}, {"state", state}});
            }
            res.set_content(Json{{"object", "list"}, {"data", list}}.dump(), "application/json");
        });
        server.Post(R"(/v1/(chat/completions|completions|embeddings|responses))",
                    [this](const httplib::Request& req, httplib::Response& res) {
            auto type = req.get_header_value("Content-Type");
            type = type.substr(0, type.find(';'));
            if (req.get_header_value_count("Content-Type") != 1 || strcasecmp(type.c_str(), "application/json"))
                return error(res, 415, "expected application/json");
            auto doc = Json::parse(req.body, nullptr, false);
            if (!doc.is_object() || !doc["model"].is_string() ||
                (doc.contains("stream") && !doc["stream"].is_boolean()))
                return error(res, 400, "expected a JSON request naming a model");
            auto d = routes.resolve(credentials(req), doc.at("model").get<std::string>());
            if (!d.route) return error(res, d.status, "unknown or ambiguous model: " + Json(d.names).dump());
            doc["model"] = d.route->model;
            if (!doc.value("stream", false))
                return relay(*d.route, req.path, doc.dump(), Client{req.is_connection_closed}, &res, nullptr);
            res.set_chunked_content_provider("text/event-stream",
                [this, route = *d.route, path = req.path, body = doc.dump(), client = Client{req.is_connection_closed}]
                (size_t, httplib::DataSink& sink) {
                    relay(route, path, body, client, nullptr, &sink);
                    sink.done();
                    return true;
                });
        });
    }

    static std::vector<std::string> credentials(const httplib::Request& req) {
        std::vector<std::string> values;
        const auto [begin, end] = req.headers.equal_range("Authorization");
        for (auto i = begin; i != end; ++i) values.push_back(i->second);
        return values;
    }

    void launch(const std::string& name) {
        port = routes.port(name);
        std::vector<std::string> words = opt.prefix;
        words.insert(words.end(), {opt.exe, "serve", name, "--run-dir", opt.run,
                                   "--work-root", opt.work, "--model-root", opt.root});
        for (const auto& dir : opt.dirs) words.insert(words.end(), {"--configs", dir.string()});
        if (opt.power) words.push_back("--allow-power-apply");
        if (opt.disk || opt.overflow)
            words.insert(words.end(), {"--keep-cache-disk-dir", opt.disk_folder().string()});
        if (opt.keep) words.insert(words.end(), {"--keep-cache-dir", opt.kept().string()});
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        argv.push_back(nullptr);
        posix_spawnattr_t attr;
        sigset_t empty;
        sigemptyset(&empty);
        posix_spawnattr_init(&attr);
        posix_spawnattr_setsigmask(&attr, &empty);
        posix_spawnattr_setpgroup(&attr, 0);
        posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETPGROUP);
        previous_record = identity(session::read_record(opt.run));
        // A prefix can refuse before there is a session record. Only its bounded
        // diagnostic belongs in the response, never the existing owner's log.
        posix_spawn_file_actions_t actions;
        int rc = posix_spawn_file_actions_init(&actions);
        if (!rc) {
            if (!opt.prefix.empty())
                rc = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, (opt.run / "front-child.log").c_str(),
                                                       O_CREAT | O_WRONLY | O_TRUNC | O_NOFOLLOW, 0600);
            if (!rc) rc = posix_spawnp(&pid, argv[0], &actions, &attr, argv.data(), environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        posix_spawnattr_destroy(&attr);
        if (rc) {
            pid = -1;
            apply(queue.exited(Clock::now(), std::string("cannot start session: ") + strerror(rc)));
        }
    }

    bool owned(const Json& record) const {
        int owner = record.value("owner_pid", 0);
        return pid > 0 && owner > 0 && (owner == pid ||
               (!opt.prefix.empty() && getpgid(owner) == pid));
    }

    void changed(std::unique_lock<std::mutex>& guard) {
        status_retry = Time::max();
        if (queue.state() != State::loading || pid <= 0) return;
        auto record = session::read_record(opt.run);
        if (!record || !owned(*record) || record->value("state", "") != "running") return;
        guard.unlock();
        auto status = session::control(opt.run, "status", 2s);
        guard.lock();
        if (!status || identity(status) != identity(record) || status->value("state", "") != "running") {
            status_retry = Clock::now() + 2s;
            return;
        }
        if (record->value("port", 0) != port) {
            std::cerr << "front: engine port differs from catalog\n";
            kill(-pid, SIGTERM);
            return;
        }
        serving_record = identity(record);
        apply(queue.ready(Clock::now()));
    }

    void reap() {
        int status = 0;
        if (pid <= 0 || waitpid(pid, &status, WNOHANG) != pid) return;
        pid = -1;
        std::string reason;
        auto record = session::read_record(opt.run);
        if (identity(record) == previous_record) record.reset();
        const auto state = record ? record->value("state", "") : "";
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            reason = WIFEXITED(status) ? "managed start failed (exit " + std::to_string(WEXITSTATUS(status)) + ")"
                                       : "managed session terminated";
            if (record && record->contains("errors") && !record->at("errors").empty())
                reason += ": " + record->at("errors").back().dump();
            if (!record && !opt.prefix.empty()) {
                std::ifstream log(opt.run / "front-child.log");
                char lines[2048]{};
                log.read(lines, sizeof lines);
                if (log.gcount()) reason += ": " + Json(std::string(lines, log.gcount())).dump(
                    -1, ' ', false, Json::error_handler_t::replace);
            }
        }
        if (state == "exit_unverified" || state == "running" ||
            (queue.state() == State::stopping && state != "stopped" && state != "failed" && !closing)) {
            unsafe_exit = true;
            closing = true;
            apply(queue.shutdown(Clock::now()));
        }
        apply(queue.exited(Clock::now(), reason));
    }

public:
    Front(const Options& args, Routes table) : opt(args), routes(std::move(table)), queue(opt.idle) {}

    int run() {
        fs::create_directories(opt.run);
        Descriptor lockfd(open((opt.run / "front.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600));
        if (flock(lockfd.fd, LOCK_EX | LOCK_NB)) throw std::runtime_error("front already running");
        if (session::control(opt.run, "status", 2s))
            throw std::runtime_error("front: session already running, run bc-serve stop --run-dir " + opt.run.string());
        keep::prepare(opt.kept(), opt.disk_folder(), opt.keep, opt.disk || opt.overflow);
        Descriptor changes(inotify_init1(IN_CLOEXEC | IN_NONBLOCK));
        if (inotify_add_watch(changes.fd, opt.run.c_str(), IN_MOVED_TO) < 0)
            throw std::runtime_error("front: cannot watch run directory");
        sigset_t mask;
        sigemptyset(&mask);
        for (int sig : {SIGTERM, SIGINT, SIGHUP, SIGCHLD}) sigaddset(&mask, sig);
        pthread_sigmask(SIG_BLOCK, &mask, nullptr);
        Descriptor signals(signalfd(-1, &mask, SFD_CLOEXEC));
        endpoints();
        if (!server.bind_to_port(opt.host, opt.port)) throw std::runtime_error("front: cannot bind");
        std::atomic<bool> ended{false};
        std::thread listener([&] {
            server.listen_after_bind();
            ended = true;
            signal_manager();
        });
        std::cerr << "front listening on " << opt.host << ":" << opt.port << std::endl;
        int rc = 0;
        try {
            for (;;) {
                std::unique_lock guard(mutex);
                if (ended && !closing) { rc = 1; closing = true; apply(queue.shutdown(Clock::now())); }
                while (!pending.empty()) {
                    auto event = pending.front();
                    pending.pop_front();
                    if (event.action == Action::start) {
                        if (!closing) launch(event.config);
                    } else if (pid > 0) {
                        const auto record = session::read_record(opt.run);
                        if (record && owned(*record)) {
                            guard.unlock();
                            const auto reply = session::control(opt.run, "stop", 2s);
                            // stop replies only after teardown. A verified owner also handles
                            // SIGTERM through the same teardown if the socket disappeared.
                            if (!reply && owned(*record)) kill(record->at("owner_pid").get<int>(), SIGTERM);
                            guard.lock();
                        } else kill(-pid, SIGTERM);
                    }
                }
                if (closing && pid <= 0 && jobs.empty()) break;
                auto next = std::min(queue.deadline(), status_retry);
                // A non-streaming engine may send no bytes until generation ends.
                // Interrupt its read on client departure even during that silence.
                for (const auto& [_, ticket] : jobs) {
                    if (!ticket->admitted) continue;
                    // httplib clears an earlier stop when send starts. Cover
                    // cancellation between the final check and the actual send.
                    if (ticket->error.empty() && ticket->client.gone()) ticket->error = "client disconnected";
                    if (!ticket->error.empty()) ticket->engine.stop();
                    next = std::min(next, Clock::now() + 2s);
                }
                int ms = next == Time::max() ? -1 : int(std::clamp<int64_t>(
                    std::chrono::ceil<std::chrono::milliseconds>(next - Clock::now()).count(), 0, INT_MAX));
                guard.unlock();
                pollfd fds[] = {{signals.fd, POLLIN, 0}, {changes.fd, POLLIN, 0}, {wake.fd, POLLIN, 0}};
                if (poll(fds, 3, ms) < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error("front: event wait failed");
                }
                guard.lock();
                if (fds[0].revents) {
                    signalfd_siginfo sig{};
                    if (read(signals.fd, &sig, sizeof sig) == sizeof sig) {
                        if (sig.ssi_signo == SIGCHLD) reap();
                        else if (!closing) { closing = true; apply(queue.shutdown(Clock::now())); }
                    }
                }
                if (fds[1].revents) {
                    alignas(inotify_event) char data[4096];
                    if (read(changes.fd, data, sizeof data) > 0) changed(guard);
                }
                if (status_retry <= Clock::now()) changed(guard);
                if (fds[2].revents) {
                    eventfd_t value;
                    eventfd_read(wake.fd, &value);
                }
                apply(queue.dispatch(Clock::now()));
            }
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            rc = 1;
            if (pid > 0) { kill(-pid, SIGTERM); waitpid(pid, nullptr, 0); }
            std::lock_guard guard(mutex);
            apply(queue.shutdown(Clock::now()));
        }
        server.stop();
        listener.join();
        return unsafe_exit ? 1 : rc;
    }
};
} // namespace

int command(int argc, char** argv) {
    Options opt(argc, argv);
    auto access = opt.access();
    if (config_dirs(opt.dirs).empty())
        throw std::invalid_argument("front: no layouts folder: pass --configs DIR or set BIGCHERRY_CONFIGS");
    // <release>/radiance_home/bin/bc-serve
    const auto found = catalog(opt.dirs, opt.exe.parent_path().parent_path(), opt.root, opt.port);
    for (const auto& line : found.left_out) std::cerr << "front: not served: " << line << '\n';
    if (found.routes.empty())
        throw std::invalid_argument("front: no layout to serve: pass --configs DIR or set BIGCHERRY_CONFIGS");
    return Front(opt, Routes(std::move(access), found.routes, opt.defaults)).run();
}
} // namespace bc::serving::front
