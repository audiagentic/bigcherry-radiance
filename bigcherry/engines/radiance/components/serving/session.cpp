#include "owner_map.h"
#include "session.h"
#include "effective.h"
#include "effective_features.h"
#include "keep_disk.h"
#include "learned_placement.h"
#include "power_transaction.h"

#include "config_loader.h"
#include "yaml_reader.h"
#include "native_tuning_fields.h"
#include "feature_state.h"
#include "helper_memory.h"
#include "helper_vram.h"
#include "worker_footprint.h"
#include "live_policy_ingest.h"
#include "calibration_watch.h"
#include "recorder_capture.h"
#include "engine_admission.h"
#include "manifest_writer.h"
#include "v2/helper_settings.h"
#include "plan_cache.h"
#include "records_rekey.h"
#include "rank_demand.h"
#include "resources.h"
#include "s8_replay.h"
#include "sha256.h"
#include "stored_manifest.h"
#include "stored_manifest_cache.h"
#include "effective_history.h"
#include "power_profile_file.h"
#include "v2/document_bytes.h"
#include "v2/s8_rules.h"
#include "experts.h"
#include "serving_codec.h"
#include "serving_fault.h"
#include "moe_remote_shm.h"
#include "v2/strict_json.h"
#include "start_rates.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <linux/memfd.h>
#include <limits>
#include <rad_abi.h>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace bc::serving::session {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

class NativeExecutionRoot final {
  public:
    explicit NativeExecutionRoot(const fs::path& root) {
        std::error_code error;
        path_ = fs::canonical(root, error);
        if (error || !fs::is_directory(path_, error) || error)
            throw PlanFailed("native config admission: resolution root is not an existing directory");
        fd_ = ::open(path_.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (fd_ < 0)
            throw PlanFailed(std::string("native config admission: cannot retain the resolution root: ") +
                             std::strerror(errno));
        if (fd_ < 3) {
            ::close(fd_);
            fd_ = -1;
            throw PlanFailed("native config admission: root descriptor must be greater than 2");
        }
        try {
            require_matches(path_);
        } catch (...) {
            ::close(fd_);
            fd_ = -1;
            throw;
        }
    }
    ~NativeExecutionRoot() { if (fd_ >= 0) ::close(fd_); }
    NativeExecutionRoot(const NativeExecutionRoot&) = delete;
    NativeExecutionRoot& operator=(const NativeExecutionRoot&) = delete;
    int descriptor() const noexcept { return fd_; }

    static void require_descriptor_matches(int fd, const fs::path& expected_root) {
        std::error_code error;
        const fs::path canonical = fs::canonical(expected_root, error);
        struct stat held{}, named{};
        if (fd < 3 || error || ::fstat(fd, &held) != 0 || ::stat(canonical.c_str(), &named) != 0 ||
            !S_ISDIR(held.st_mode) || held.st_dev != named.st_dev || held.st_ino != named.st_ino)
            throw PlanFailed("native config admission: retained resolution root no longer matches its recorded path");
    }

    void require_matches(const fs::path& expected_root) const {
        require_descriptor_matches(fd_, expected_root);
        std::error_code error;
        if (fs::canonical(expected_root, error) != path_ || error)
            throw PlanFailed("native config admission: retained resolution root no longer matches its recorded path");
    }

  private:
    int fd_ = -1;
    fs::path path_;
};

struct NativeEngineLaunch {
    NativeEngineLaunch(const fs::path& resolution_root, Env complete_environment, fs::path system_root)
        : root(resolution_root), environment(std::move(complete_environment)), sys_root(std::move(system_root)) {}

    NativeExecutionRoot root;
    Env environment;
    fs::path sys_root;
};

// An admitted v2 document or native config snapshot is held in a kernel-sealed
// anonymous file. The path is only a view of these exact bytes; it does not
// reopen the operator's replaceable pathname. The owner retains its descriptor
// until the last child has verified its exit.
class PinnedManifest final {
  public:
    explicit PinnedManifest(std::string_view admitted) {
        fd_ = static_cast<int>(::syscall(SYS_memfd_create, "bc-stored-v2", MFD_CLOEXEC | MFD_ALLOW_SEALING));
        if (fd_ < 0)
            throw PlanFailed("replay: cannot allocate an authenticated manifest descriptor");
        try {
            size_t offset = 0;
            while (offset < admitted.size()) {
                const ssize_t n = ::write(fd_, admitted.data() + offset, admitted.size() - offset);
                if (n < 0 && errno == EINTR)
                    continue;
                if (n <= 0)
                    throw PlanFailed("replay: cannot copy admitted bytes into the sealed handoff");
                offset += static_cast<size_t>(n);
            }
            if (::lseek(fd_, 0, SEEK_SET) != 0)
                throw PlanFailed("replay: cannot rewind admitted manifest");
            constexpr unsigned int seals =
                static_cast<unsigned int>(F_SEAL_WRITE) | static_cast<unsigned int>(F_SEAL_SHRINK) |
                static_cast<unsigned int>(F_SEAL_GROW) | static_cast<unsigned int>(F_SEAL_SEAL);
            if (::fcntl(fd_, F_ADD_SEALS, static_cast<int>(seals)) != 0)
                throw PlanFailed("replay: cannot seal admitted manifest bytes");
            const int applied = ::fcntl(fd_, F_GET_SEALS);
            if (applied < 0 || (static_cast<unsigned int>(applied) & seals) != seals)
                throw PlanFailed("replay: cannot verify admitted manifest seals");
        } catch (...) {
            ::close(fd_);
            fd_ = -1;
            throw;
        }
    }
    ~PinnedManifest() {
        if (fd_ >= 0)
            ::close(fd_);
    }
    PinnedManifest(const PinnedManifest&) = delete;
    PinnedManifest& operator=(const PinnedManifest&) = delete;
    int descriptor() const noexcept {
        return fd_;
    }
    fs::path path() const {
        return "/proc/self/fd/" + std::to_string(fd_);
    }

  private:
    int fd_ = -1;
};

std::filesystem::path EngineStart::execution_manifest() const {
    return pinned_manifest ? pinned_manifest->path() : manifest;
}

v2::Result<v2::Manifest> EngineStart::admitted_manifest() const {
    if (admitted) return *admitted;
    return v2::load_manifest(execution_manifest(), v2::PlanUse::serving);
}

namespace {
// What an engine child is given instead of a manifest: the admitted raw YAML and the engine admission document (what the
// owner derived, v2/engine_admission.h), both sealed and inherited. The manifest stays the owner's own record.
struct EngineInputs {
    std::shared_ptr<PinnedManifest> config, admission;
};
EngineInputs engine_inputs(const v2::Manifest& manifest, bool measuring,
                           std::optional<EngineAdmission::Quality> quality = std::nullopt,
                           const std::string& split = {}, const std::string& reason = {}) {
    const auto native = v2::native_config_view(manifest);
    if (!native) throw PlanFailed("native engine start: the admitted manifest carries no native YAML snapshot");
    auto admission = engine_admission_from_manifest(manifest, measuring, std::move(quality));
    if (!admission) throw PlanFailed(v2::render_human("native engine admission", admission.error()));
    if (measuring) {
        admission.value().effective_expert_split = split;
        admission.value().expert_split_reason = reason;
    }
    return {std::make_shared<PinnedManifest>(std::string(native->yaml_utf8)),
            std::make_shared<PinnedManifest>(engine_admission_to_json(admission.value()).dump())};
}
std::vector<std::string> engine_argv(const fs::path& engine, const EngineInputs& inputs) {
    return {engine.string(), "--config", inputs.config->path().string(), "--bc-admission-fd",
            std::to_string(inputs.admission->descriptor())};
}
}  // namespace

namespace {

std::string errno_text();

struct PinnedManifestSnapshot {
    std::shared_ptr<PinnedManifest> pinned;
    v2::Manifest parsed;
    std::string sha256;
    std::string file_identity;
};

std::string read_manifest_file(const fs::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0)
        throw PlanFailed("manifest: cannot open " + path.string() + ": " + errno_text());
    struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } close{fd};

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) > v2::kMaxDocumentBytes)
        throw PlanFailed("manifest: input is not a bounded regular file: " + path.string());

    std::string bytes;
    bytes.reserve(static_cast<size_t>(st.st_size));
    std::array<char, 64 * 1024> chunk{};
    for (;;) {
        const ssize_t n = ::read(fd, chunk.data(), chunk.size());
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0)
            throw PlanFailed("manifest: cannot read " + path.string() + ": " + errno_text());
        if (n == 0)
            break;
        if (bytes.size() + static_cast<size_t>(n) > v2::kMaxDocumentBytes)
            throw PlanFailed("manifest: input exceeds the strict document size limit: " + path.string());
        bytes.append(chunk.data(), static_cast<size_t>(n));
    }
    return bytes;
}

PinnedManifestSnapshot pin_manifest_file(const fs::path& path, v2::PlanUse use) {
    const std::string bytes = read_manifest_file(path);
    auto parsed = v2::read_manifest(bytes, path.string(), use);
    if (!parsed)
        throw PlanFailed(v2::render_human("bc-serve manifest admission", parsed.error()));
    auto pinned = std::make_shared<PinnedManifest>(bytes);
    const std::string file_identity = complete_file_identity_bytes(bytes);
    return {std::move(pinned), std::move(parsed.value()), sha256_hex(bytes), file_identity};
}

} // namespace

namespace {

volatile std::sig_atomic_t g_signal = 0;
void on_signal(int sig) {
    g_signal = sig;
}

std::string errno_text() {
    return std::strerror(errno);
}

std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::string stamp() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y%m%dT%H%M%SZ", &tm);
    return std::string(buf) + "-" + std::to_string(::getpid());
}

void write_atomic(const fs::path& path, const std::string& text) {
    const fs::path tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("cannot write " + tmp.string());
        out << text;
        out.flush();
        if (!out)
            throw std::runtime_error("cannot write " + tmp.string());
    }
    fs::rename(tmp, path);
}

std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// MRC02's native owner writes only passive start-of-session host evidence.
// Python is not loaded by bc-serve. The platform ingester validates this
// timestamped receipt instead of sampling the host after calibration finishes.
Json start_fact(std::optional<Json> value, const std::string& reason = "unreadable") {
    if (!value)
        return {{"value", nullptr}, {"readable", false}, {"reason", reason}};
    return {{"value", *value}, {"readable", true}};
}

std::optional<std::string> host_line(const fs::path& path) {
    std::ifstream input(path);
    if (!input)
        return std::nullopt;
    std::string value;
    std::getline(input, value);
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return std::nullopt;
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

Json host_text(const fs::path& path, const std::string& missing = "unreadable") {
    const auto value = host_line(path);
    return start_fact(value ? std::optional<Json>(*value) : std::nullopt, missing);
}

// The kernel version line without the account and machine that built it ("(user@host)"): the record keeps the
// release, compiler and build date, not who compiled it.
Json host_kernel_build(const fs::path& path) {
    auto value = host_line(path);
    if (value)
        *value = std::regex_replace(*value, std::regex("\\s*\\([^()\\s@]+@[^()\\s]+\\)"), "",
                                    std::regex_constants::format_first_only);
    return start_fact(value ? std::optional<Json>(*value) : std::nullopt, "unreadable");
}

Json host_positive_number(const fs::path& path, const std::string& zero = "invalid_zero") {
    const auto raw = host_line(path);
    if (!raw)
        return start_fact(std::nullopt);
    if (!std::regex_match(*raw, std::regex("[0-9]+")))
        return start_fact(std::nullopt, "malformed");
    try {
        const auto n = std::stoull(*raw);
        return n > 0 ? start_fact(Json(n)) : start_fact(std::nullopt, zero);
    } catch (const std::exception&) {
        return start_fact(std::nullopt, "malformed");
    }
}

Json host_available_kib(const fs::path& path) {
    std::ifstream input(path);
    if (!input)
        return start_fact(std::nullopt);
    std::string line;
    static const std::regex pattern(R"(^MemAvailable:\s+([0-9]+)\s+kB$)");
    while (std::getline(input, line)) {
        std::smatch match;
        if (!std::regex_match(line, match, pattern))
            continue;
        try {
            return start_fact(Json(std::stoull(match[1].str())));
        } catch (const std::exception&) {
            return start_fact(std::nullopt, "malformed_mem_available");
        }
    }
    return start_fact(std::nullopt, "mem_available_unobserved");
}

Json host_clock(const fs::path& path) {
    std::ifstream input(path);
    if (!input)
        return start_fact(std::nullopt);
    std::string line;
    const std::regex mhz("([0-9]+(?:\\.[0-9]+)?)\\s*(M|G)Hz", std::regex_constants::icase);
    while (std::getline(input, line)) {
        if (line.find('*') == std::string::npos)
            continue;
        std::smatch found;
        if (std::regex_search(line, found, mhz)) {
            try {
                const double magnitude = std::stod(found[1].str());
                const double scale = found[2].str() == "G" || found[2].str() == "g" ? 1000.0 : 1.0;
                return start_fact(Json(static_cast<unsigned long long>(magnitude * scale)));
            } catch (const std::exception&) {
                return start_fact(std::nullopt, "malformed_clock");
            }
        }
    }
    return start_fact(std::nullopt, "no_active_clock");
}

Json host_card(const fs::path& device, const std::string& bdf) {
    Json card = {
        {"bdf", start_fact(Json(bdf))},
        {"vram_total_bytes", host_positive_number(device / "mem_info_vram_total")},
        {"firmware_version", host_text(device / "firmware_version")},
        {"sclk_current_mhz", host_clock(device / "pp_dpm_sclk")},
        {"mclk_current_mhz", host_clock(device / "pp_dpm_mclk")},
        {"sclk_od_max_mhz", start_fact(std::nullopt, "native_od_max_unobserved")},
        {"mclk_od_max_mhz", start_fact(std::nullopt, "native_od_max_unobserved")},
    };
    const auto arch = host_line(device / "gfx_target_version");
    std::smatch match;
    if (arch && std::regex_match(*arch, match, std::regex("([0-9]+)\\.([0-9])\\.([0-9])")))
        card["arch"] = start_fact(Json("gfx" + match[1].str() + match[2].str() + match[3].str()));
    else if (arch && std::regex_match(*arch, std::regex("gfx[0-9a-z]+")))
        card["arch"] = start_fact(Json(*arch));
    else
        card["arch"] = start_fact(std::nullopt, arch ? "malformed" : "unreadable");
    fs::path hwmon;
    std::error_code ec;
    if (fs::is_directory(device / "hwmon", ec)) {
        for (const auto& item : fs::directory_iterator(device / "hwmon", ec)) {
            if (item.is_directory(ec) && (hwmon.empty() || item.path() < hwmon))
                hwmon = item.path();
        }
    }
    auto power_reading = [&](const char* name, const std::string& zero = "invalid_zero") {
        if (hwmon.empty())
            return start_fact(std::nullopt, "no_hwmon");
        return host_positive_number(hwmon / name, zero);
    };
    card["power"] = {
        {"cap_uw", power_reading("power1_cap", "zero_cap_suspect")},
        {"cap_default_uw", power_reading("power1_cap_default", "zero_cap_suspect")},
        {"cap_min_uw", power_reading("power1_cap_min")},
        {"cap_max_uw", power_reading("power1_cap_max")},
        {"average_uw", power_reading("power1_average")},
        {"perf_level", host_text(device / "power_dpm_force_performance_level")},
    };
    card["pcie"] = {
        {"card", {
            {"current_speed", host_text(device / "current_link_speed")},
            {"current_width", host_positive_number(device / "current_link_width")},
            {"max_speed", host_text(device / "max_link_speed")},
            {"max_width", host_positive_number(device / "max_link_width")},
        }},
        {"upstream", Json::array()},
        {"upstream_readability", start_fact(std::nullopt, "native_upstream_unobserved")},
    };
    return card;
}

Json native_start_host_facts(const fs::path& sys_root = "/sys", const fs::path& proc_root = "/proc") {
    Json facts = {
        {"kernel_release", host_text(proc_root / "sys/kernel/osrelease")},
        {"kernel_build", host_kernel_build(proc_root / "version")},
        {"amdgpu_version", host_text(sys_root / "module/amdgpu/version")},
        {"amdgpu_srcversion", host_text(sys_root / "module/amdgpu/srcversion")},
        {"mem_available_kib", host_available_kib(proc_root / "meminfo")},
        {"memory", {
            {"populated_dimms", start_fact(std::nullopt, "native_dmidecode_unobserved")},
            {"configured_speed_mt_s", start_fact(std::nullopt, "native_dmidecode_unobserved")},
            {"profile", start_fact(std::nullopt, "native_dmidecode_unobserved")},
        }},
        {"gpu_lease_holder", start_fact(std::nullopt, "native_lease_api_unavailable")},
    };
    const char* rocm = std::getenv("ROCM_PATH");
    facts["rocm_version"] = rocm && *rocm ? host_text(fs::path(rocm) / ".info/version")
                                          : start_fact(std::nullopt, "sdk_not_selected");
    const fs::path env_file = "/etc/bigcherry/environment.toml";
    const auto environment = host_line(env_file);
    facts["environment_sha256"] = environment ? start_fact(Json(sha256_hex(read_file(env_file))))
                                             : start_fact(std::nullopt, "environment_unreadable");
    Json cards = Json::object();
    std::error_code ec;
    const fs::path drm = sys_root / "class/drm";
    if (fs::is_directory(drm, ec)) {
        for (const auto& entry : fs::directory_iterator(drm, ec)) {
            const auto name = entry.path().filename().string();
            if (!std::regex_match(name, std::regex("card[0-9]+")))
                continue;
            const auto device = fs::weakly_canonical(entry.path() / "device", ec);
            if (ec)
                continue;
            const auto bdf = device.filename().string();
            if (!std::regex_match(bdf, std::regex("[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\\.[0-7]")))
                continue;
            cards[bdf] = host_card(device, bdf);
        }
    }
    facts["cards"] = cards;
    facts["cards_readability"] = cards.empty() ? start_fact(std::nullopt, "no_cards_detected")
                                                : start_fact(Json(cards.size()));
    return {{"schema_version", 1}, {"capture_phase", "owner_start"},
            {"captured_at", utc_now()}, {"facts", facts}};
}

bool starts_with(const std::string& s, const char* prefix) {
    return s.rfind(prefix, 0) == 0;
}

// Variables that carry bigcherry configuration or choose devices: a child never inherits them.
bool stripped(const std::string& name) {
    for (const char* p : {"R3_", "RAD_", "BC_", "BIGCHERRY_", "RADIANCE_"})
        if (starts_with(name, p))
            return true;
    return name == "ROCR_VISIBLE_DEVICES" || name == "HIP_VISIBLE_DEVICES" || name == "CUDA_VISIBLE_DEVICES" ||
           name == "GPU_DEVICE_ORDINAL";
}

// The control socket's address. sun_path holds at most 107 bytes; a longer run directory is reached through a
// descriptor open on it (/proc/self/fd/N/session.sock), which bind and connect resolve like the real path.
struct SocketAddress {
    sockaddr_un addr{};
    std::string path; // the real path, for messages and chmod
    int dir = -1;
    explicit SocketAddress(const fs::path& run_dir) : path((run_dir / "session.sock").string()) {
        addr.sun_family = AF_UNIX;
        std::string use = path;
        if (use.size() >= sizeof addr.sun_path) {
            dir = ::open(run_dir.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC);
            if (dir < 0)
                throw std::runtime_error("control socket " + path + ": " + errno_text());
            use = "/proc/self/fd/" + std::to_string(dir) + "/session.sock";
        }
        std::memcpy(addr.sun_path, use.c_str(), use.size() + 1);
    }
    ~SocketAddress() {
        if (dir >= 0)
            ::close(dir);
    }
    SocketAddress(const SocketAddress&) = delete;
    SocketAddress& operator=(const SocketAddress&) = delete;
    const sockaddr* get() const {
        return reinterpret_cast<const sockaddr*>(&addr);
    }
};

// Read until EOF, a newline (when `line`), or the deadline.
std::string read_until(int fd, Clock::time_point deadline, bool line) {
    std::string data;
    char buf[4096];
    while (true) {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0)
            break;
        pollfd p{fd, POLLIN, 0};
        const int r = ::poll(&p, 1, int(std::min<long long>(left, 1000)));
        if (r < 0 && errno == EINTR)
            continue;
        if (r <= 0)
            continue;
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n < 0 && (errno == EINTR || errno == EAGAIN))
            continue;
        if (n <= 0)
            break;
        data.append(buf, size_t(n));
        if (line && data.find('\n') != std::string::npos)
            break;
    }
    return data;
}

bool write_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        off += size_t(n);
    }
    return true;
}

std::string dechunk(const std::string& body) {
    std::string out;
    size_t at = 0;
    while (at < body.size()) {
        const size_t eol = body.find("\r\n", at);
        if (eol == std::string::npos)
            break;
        const size_t len = std::stoul(body.substr(at, eol - at), nullptr, 16);
        if (len == 0)
            break;
        out += body.substr(eol + 2, len);
        at = eol + 2 + len + 2;
    }
    return out;
}

// In a forked child before exec: every descriptor above stderr closes at exec (an inherited socket, pipe or
// lock of the owner never reaches an engine). Marks rather than closes, so the exec-failure report pipe still
// works until exec.
void cloexec_above_stderr() {
#ifndef CLOSE_RANGE_CLOEXEC
#define CLOSE_RANGE_CLOEXEC (1U << 2)
#endif
    if (::syscall(SYS_close_range, 3U, ~0U, CLOSE_RANGE_CLOEXEC) == 0)
        return;
    struct rlimit lim{};
    const long top =
        ::getrlimit(RLIMIT_NOFILE, &lim) == 0 && lim.rlim_cur != RLIM_INFINITY ? long(lim.rlim_cur) : 65536;
    for (int fd = 3; fd < top; ++fd) {
        const int flags = ::fcntl(fd, F_GETFD);
        if (flags >= 0) {
            const auto enabled = static_cast<unsigned int>(flags) | static_cast<unsigned int>(FD_CLOEXEC);
            ::fcntl(fd, F_SETFD, static_cast<int>(enabled));
        }
    }
}

// /proc/PID/stat: state (field 3), process group (5), start time (22).
struct ProcStat {
    char state = 0;
    pid_t pgid = 0;
    uint64_t start = 0;
};
std::optional<ProcStat> proc_stat(pid_t pid) {
    std::ifstream in("/proc/" + std::to_string(pid) + "/stat");
    std::string stat;
    if (!std::getline(in, stat))
        return std::nullopt;
    const size_t close = stat.rfind(')');
    if (close == std::string::npos)
        return std::nullopt;
    std::istringstream rest(stat.substr(close + 2));
    std::string field;
    ProcStat p;
    int reached = 2; // a stat cut short is no stat: every field up to the start time must be there
    try {
        for (int i = 3; i <= 22 && rest >> field; ++i) {
            if (i == 3)
                p.state = field[0];
            else if (i == 5)
                p.pgid = pid_t(std::stol(field));
            else if (i == 22)
                p.start = std::stoull(field);
            reached = i;
        }
    } catch (...) {
        return std::nullopt;
    }
    if (reached != 22)
        return std::nullopt;
    return p;
}

// A process of the group that still runs (a zombie holds nothing and only waits for its parent to reap it).
// Fails closed: a /proc that cannot be listed, or a process whose stat exists but cannot be read, counts as a
// live member, so an incomplete scan never verifies an exit.
bool group_has_live_member(pid_t pgid) {
    std::error_code ec;
    fs::directory_iterator it("/proc", ec), end;
    if (ec)
        return true;
    for (; it != end; it.increment(ec)) {
        if (ec)
            return true;
        const std::string name = it->path().filename().string();
        if (name.empty() || name.find_first_not_of("0123456789") != std::string::npos)
            continue;
        const pid_t pid = pid_t(std::stol(name));
        const auto p = proc_stat(pid);
        if (!p) {
            // gone since the listing (no such process) is the only reason not to count it
            if (::kill(pid, 0) != 0 && errno == ESRCH)
                continue;
            return true;
        }
        if (p->pgid == pgid && p->state != 'Z')
            return true;
    }
    return !!ec;
}

// The start gate: a child forked behind it waits, before exec, until the parent has recorded it (release) and
// exits without running anything when the parent closes the gate or dies first, so no process ever runs
// unrecorded.
struct Gate {
    int fd[2] = {-1, -1};
    Gate() {
        if (::pipe2(fd, O_CLOEXEC) != 0)
            throw std::runtime_error("pipe: " + errno_text());
    }
    ~Gate() {
        close_write();
        if (fd[0] >= 0)
            ::close(fd[0]);
    }
    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;
    // in the child: true once released
    bool wait_in_child() {
        ::close(fd[1]);
        char go = 0;
        ssize_t n;
        do
            n = ::read(fd[0], &go, 1);
        while (n < 0 && errno == EINTR);
        return n == 1;
    }
    // in the parent, after fork
    void parent_side() {
        ::close(fd[0]);
        fd[0] = -1;
    }
    void release() {
        const char go = 1;
        ssize_t n;
        do
            n = ::write(fd[1], &go, 1);
        while (n < 0 && errno == EINTR);
        close_write();
    }
    void close_write() {
        if (fd[1] >= 0)
            ::close(fd[1]);
        fd[1] = -1;
    }
};

// Every injected callback returns a typed result. The plan step throws PlanFailed
// only after the guarded invocation (never at a raw call).
void require_callback(v2::Status status, std::string_view origin) {
    if (status)
        throw PlanFailed(std::string(origin) + ": " + status->message);
}

template <class T> T require_callback(v2::Result<T> result, std::string_view origin) {
    if (!result)
        throw PlanFailed(std::string(origin) + ": callback failed: " + result.error().message);
    return std::move(result.value());
}

void require_callback(v2::Result<v2::Status> result, std::string_view origin) {
    if (!result)
        throw PlanFailed(std::string(origin) + ": callback failed: " + result.error().message);
    require_callback(std::move(result.value()), origin);
}

// Record a just-forked child through `recorded`, then let it run; when recording fails, close the gate (the
// child exits without exec), reap it and rethrow.
void record_then_release(Gate& gate, pid_t pid, const Callback<void(pid_t)>& recorded) {
    gate.parent_side();
    try {
        if (recorded)
            recorded.require("session.spawn.recorded", pid);
    } catch (...) {
        gate.close_write();
        int st = 0;
        while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {
        }
        throw;
    }
    gate.release();
}

bool group_gone(pid_t pgid) {
    if (::kill(-pgid, 0) != 0 && errno == ESRCH)
        return true;
    return !group_has_live_member(pgid);
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

// Only the session owner can mint a fresh launch identity. It is supplied to
// the engine in the explicitly constructed child environment, not inherited.
std::string heat_launch_nonce() {
    std::array<unsigned char, 16> random{};
    size_t filled = 0;
    while (filled < random.size()) {
        const ssize_t n = ::getrandom(random.data() + filled, random.size() - filled, 0);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("could not create the engine heat launch nonce");
        filled += static_cast<size_t>(n);
    }
    constexpr char digits[] = "0123456789abcdef";
    std::string token;
    token.reserve(random.size() * 2);
    for (const unsigned char byte : random) {
        const auto code = static_cast<unsigned int>(byte);
        token.push_back(digits[code >> 4U]);
        token.push_back(digits[code & 15U]);
    }
    return token;
}

} // namespace

/* --- children
 * -------------------------------------------------------------------------------------------------- */

Env child_environment(char** inherited, const Env& runtime) {
    Env env;
    for (char** e = inherited; e && *e; ++e) {
        const std::string kv(*e);
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0)
            continue;
        const std::string name = kv.substr(0, eq);
        if (!stripped(name))
            env[name] = kv.substr(eq + 1);
    }
    for (const auto& [k, v] : runtime)
        env[k] = v;
    return env;
}

Env current_child_environment(const Env& runtime) { return child_environment(environ, runtime); }

pid_t spawn(const std::vector<std::string>& argv, const Env& env, const fs::path& log,
            const Callback<void(pid_t)>& recorded, int inherited_manifest_fd, int working_directory_fd,
            const std::vector<int>& more_inherited_fds) {
    if (argv.empty() || argv[0].empty())
        throw std::runtime_error("spawn: an empty command");
    if ((inherited_manifest_fd >= 0 && inherited_manifest_fd < 3) ||
        (working_directory_fd >= 0 && working_directory_fd < 3) ||
        std::any_of(more_inherited_fds.begin(), more_inherited_fds.end(), [](int fd) { return fd < 3; }))
        throw std::runtime_error("spawn: inherited descriptors must be greater than 2");
    std::vector<std::string> envs;
    for (const auto& [k, v] : env) {
        std::string setting;
        setting.reserve(k.size() + 1U + v.size());
        setting.append(k).append("=").append(v);
        envs.push_back(std::move(setting));
    }
    std::vector<char*> cargv, cenv;
    for (const auto& a : argv)
        cargv.push_back(const_cast<char*>(a.c_str()));
    cargv.push_back(nullptr);
    for (const auto& e : envs)
        cenv.push_back(const_cast<char*>(e.c_str()));
    cenv.push_back(nullptr);
    const int out = ::open(log.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (out < 0)
        throw std::runtime_error("cannot open " + log.string() + ": " + errno_text());
    int report[2];
    if (::pipe2(report, O_CLOEXEC) != 0) {
        ::close(out);
        throw std::runtime_error("pipe: " + errno_text());
    }
    std::optional<Gate> gate;
    try {
        gate.emplace();
    } catch (...) {
        ::close(out);
        ::close(report[0]);
        ::close(report[1]);
        throw;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out);
        ::close(report[0]);
        ::close(report[1]);
        throw std::runtime_error("fork: " + errno_text());
    }
    if (pid == 0) {
        // the child: its own session and process group, default signal dispositions, nothing inherited but the
        // log
        ::setsid();
        for (int s : {SIGINT, SIGTERM, SIGHUP, SIGPIPE, SIGCHLD})
            ::signal(s, SIG_DFL);
        sigset_t none;
        sigemptyset(&none);
        ::sigprocmask(SIG_SETMASK, &none, nullptr);
        const int in = ::open("/dev/null", O_RDONLY);
        if (in < 0 || ::dup2(in, 0) < 0 || ::dup2(out, 1) < 0 || ::dup2(out, 2) < 0) {
            const int e = errno;
            (void)!::write(report[1], &e, sizeof e);
            ::_exit(127);
        }
        cloexec_above_stderr();
        // The owner keeps every other descriptor close-on-exec. Only the sealed documents named here (the manifest
        // or settings, and for an engine its raw YAML and admission) are readable by the child at /proc/self/fd/N.
        std::vector<int> inherit = more_inherited_fds;
        if (inherited_manifest_fd >= 0) inherit.push_back(inherited_manifest_fd);
        for (const int inherited : inherit) {
            const int flags = ::fcntl(inherited, F_GETFD);
            const auto inherited_flags =
                static_cast<int>(static_cast<unsigned int>(flags) & ~static_cast<unsigned int>(FD_CLOEXEC));
            if (flags < 0 || ::fcntl(inherited, F_SETFD, inherited_flags) != 0) {
                const int e = errno;
                (void)!::write(report[1], &e, sizeof e);
                ::_exit(127);
            }
        }
        if (!gate->wait_in_child())
            ::_exit(126); // never recorded: run nothing
        if (working_directory_fd >= 0 && ::fchdir(working_directory_fd) != 0) {
            const int e = errno;
            (void)!::write(report[1], &e, sizeof e);
            ::_exit(127);
        }
        ::execve(cargv[0], cargv.data(), cenv.data());
        const int e = errno;
        (void)!::write(report[1], &e, sizeof e);
        ::_exit(127);
    }
    ::close(out);
    ::close(report[1]);
    try {
        record_then_release(*gate, pid, recorded);
    } catch (...) {
        ::close(report[0]);
        throw;
    }
    int child_errno = 0;
    ssize_t n;
    do
        n = ::read(report[0], &child_errno, sizeof child_errno);
    while (n < 0 && errno == EINTR);
    ::close(report[0]);
    if (n > 0) {
        int st = 0;
        ::waitpid(pid, &st, 0);
        throw std::runtime_error("cannot start " + argv[0] + ": " + std::strerror(child_errno));
    }
    return pid;
}

bool running(pid_t pid, int* status) {
    int st = 0;
    pid_t r;
    do
        r = ::waitpid(pid, &st, WNOHANG);
    while (r < 0 && errno == EINTR);
    if (r == 0)
        return true;
    if (r == pid && status)
        *status = st;
    return false; // exited (reaped now) or not a child of ours any more (reaped before)
}

// The finite engine and its helpers are already registered with the caller's owner.
template<class CheckHelpers, class WaitOwner>
std::optional<int> wait_for_finite_engine(pid_t pid, Clock::time_point deadline,
                                          const CheckHelpers& check_helpers, const WaitOwner& wait_owner) {
    int status = 0;
    while (running(pid, &status)) {
        check_helpers();
        if (Clock::now() >= deadline || !wait_owner())
            return std::nullopt;
    }
    return status;
}

struct SaveWatch {
    fs::path status, ram, disk;
    uintmax_t progress = 0;
    bool advanced() {
        uintmax_t bytes = 0;
        for (const auto& file : {status, ram, disk}) {
            if (file.empty()) continue;
            std::error_code error;
            const auto size = fs::file_size(file == status ? file : fs::path(file.string() + ".tmp"), error);
            if (!error) bytes += size;
        }
        const bool grew = bytes > progress;
        progress = bytes;
        return grew;
    }
};

static bool stop_group(pid_t pid, int first, std::chrono::milliseconds grace, SaveWatch* watch) {
    // gone means the child reaped AND no process left in its group (a descendant that outlived it included)
    auto gone = [&] { return !running(pid) && group_gone(pid); };
    auto settle = [&](std::chrono::milliseconds limit) {
        auto deadline = Clock::now() + limit;
        do {
            if (watch && watch->advanced()) deadline = Clock::now() + limit;
            if (gone())
                return true;
            std::this_thread::sleep_for(20ms);
        } while (Clock::now() < deadline);
        return gone();
    };
    if (gone())
        return true;
    ::kill(-pid, first);
    if (settle(grace))
        return true;
    ::kill(-pid, SIGKILL);
    watch = nullptr;
    return settle(grace);
}

bool stop_child(pid_t pid, int first, std::chrono::milliseconds grace) {
    return stop_group(pid, first, grace, nullptr);
}

std::optional<uint64_t> start_time(pid_t pid) {
    const auto p = proc_stat(pid);
    if (!p || p->state == 'Z')
        return std::nullopt;
    return p->start;
}

bool saving_cache(const Json& record) {
    const auto state = record.value("state", std::string());
    const pid_t owner = record.value("owner_pid", 0);
    if (state == "stopped" || state == "failed" || owner <= 0 || ::kill(owner, 0) != 0) return false;
    for (const auto& event : record.value("events", Json::array()))
        if (event.value("kind", std::string()) == "saving_cache") return true;
    return false;
}

std::vector<Json> alive_recorded(const Json& record) {
    std::vector<Json> alive;
    for (const auto& p : record.value("processes", Json::array())) {
        if (!p.contains("pid") || !p.contains("start_time"))
            continue;
        const pid_t pid = p.at("pid").get<pid_t>();
        const auto t = start_time(pid);
        // the process itself, or (its leader gone) a process left in its group: every child runs in a group of
        // its own whose id is its PID, and that id is not reused while any member lives
        if ((t && *t == p.at("start_time").get<uint64_t>()) || group_has_live_member(p.value("pgid", pid)))
            alive.push_back(p);
    }
    return alive;
}

/* --- HTTP
 * ---------------------------------------------------------------------------------------------------------- */

std::optional<HttpReply> http(int port, const std::string& method, const std::string& path,
                              const std::string& body, std::chrono::milliseconds timeout) {
    const auto deadline = Clock::now() + timeout;
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0)
        return std::nullopt;
    struct Closer {
        int fd;
        ~Closer() {
            ::close(fd);
        }
    } closer{fd};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
        if (errno != EINPROGRESS)
            return std::nullopt;
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        pollfd p{fd, POLLOUT, 0};
        if (left <= 0 || ::poll(&p, 1, int(left)) != 1)
            return std::nullopt;
        int err = 0;
        socklen_t len = sizeof err;
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0 || err != 0)
            return std::nullopt;
    }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                      "\r\nConnection: close\r\n";
    if (!body.empty())
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n" + body;
    size_t off = 0;
    while (off < req.size()) {
        const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        if (n > 0) {
            off += size_t(n);
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EINTR)) {
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            pollfd p{fd, POLLOUT, 0};
            if (left <= 0 || ::poll(&p, 1, int(left)) != 1)
                return std::nullopt;
            continue;
        }
        return std::nullopt;
    }
    const std::string raw = read_until(fd, deadline, false);
    const size_t head_end = raw.find("\r\n\r\n");
    if (!starts_with(raw, "HTTP/1.") || head_end == std::string::npos)
        return std::nullopt;
    HttpReply reply;
    try {
        reply.status = std::stoi(raw.substr(raw.find(' ') + 1, 3));
    } catch (...) {
        return std::nullopt;
    }
    const std::string head = lower(raw.substr(0, head_end));
    reply.body = raw.substr(head_end + 4);
    if (head.find("transfer-encoding: chunked") != std::string::npos)
        reply.body = dechunk(reply.body);
    return reply;
}

std::optional<std::string> canary(int port, const std::string& prompt, const std::string& expect,
                                  std::chrono::milliseconds timeout) {
    // The model the server answers to is the one it lists (the YAML's name; there is no implicit alias).
    const auto listing = http(port, "GET", "/v1/models", "", timeout);
    if (!listing)
        return "the request failed (no HTTP reply to /v1/models)";
    const Json models = Json::parse(listing->body, nullptr, false);
    if (listing->status < 200 || listing->status > 299 || models.is_discarded() || !models.is_object() ||
        !models.contains("data") || !models.at("data").is_array() || models.at("data").empty() ||
        !models.at("data")[0].is_object() || !models.at("data")[0].contains("id") ||
        !models.at("data")[0].at("id").is_string())
        return "the server lists no model (HTTP " + std::to_string(listing->status) + ": " + listing->body.substr(0, 80) + ")";
    const Json request = {{"model", models.at("data")[0].at("id")}, {"prompt", prompt}, {"max_tokens", 24}, {"temperature", 0}};
    const auto reply = http(port, "POST", "/v1/completions", request.dump(), timeout);
    if (!reply)
        return "the request failed (no HTTP reply)";
    if (reply->status < 200 || reply->status > 299)
        return "the request failed (HTTP " + std::to_string(reply->status) + ": " + reply->body.substr(0, 80) +
               ")";
    const Json parsed = Json::parse(reply->body, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object() || !parsed.contains("choices") ||
        !parsed.at("choices").is_array() || parsed.at("choices").empty() ||
        !parsed.at("choices")[0].is_object() || !parsed.at("choices")[0].contains("text") ||
        !parsed.at("choices")[0].at("text").is_string())
        return "the reply is not a completion: " + reply->body.substr(0, 80);
    const std::string text = parsed.at("choices")[0].at("text");
    if (lower(text).find(lower(expect)) == std::string::npos)
        return "answered '" + text.substr(0, 80) + "' to '" + prompt + "' (expected it to contain '" + expect +
               "')";
    return std::nullopt;
}

PowerHook hooks_for_power_transaction(power::SessionPower& transaction) {
    PowerHook hook;
    hook.apply = [&transaction]() -> v2::Status { return transaction.begin(); };
    hook.restore = [&transaction]() -> v2::Status { return transaction.finish(); };
    return hook;
}

/* --- the owner
 * ------------------------------------------------------------------------------------------------------ */

namespace {

void require_segment(const std::string& name); // measuring/serving readiness check

v2::Result<v2::P1LiveRoom> measure_session_live_room(const v2::Manifest& manifest, const Json& facts,
                                                    const fs::path& sys_root) {
    auto ordered = manifest.spec.processes.engine.device.gpus;
    for (const auto& helper : manifest.spec.processes.helpers)
        ordered.push_back(helper.gpu);
    const auto room = v2::measure_live_room(facts, sys_root, ordered);
    if (!room)
        return room;
    const auto& gpus = facts.at("gpus");
    for (const auto& gpu : manifest.spec.facts.gpus) {
        if (std::find(ordered.begin(), ordered.end(), gpu.bdf) == ordered.end())
            continue;
        const auto current = std::find_if(gpus.begin(), gpus.end(),
            [&](const Json& fact) { return fact.at("bdf") == gpu.bdf; });
        if (current == gpus.end() || current->at("arch") != gpu.arch ||
            current->at("hip_ordinal") != gpu.hip_ordinal || current->at("vram_total_mib") != gpu.vram.total_mib)
            return v2::make_error(v2::ConfigErrorCode::ownership_mismatch, "spec.facts.gpus",
                                  "selected GPU identity changed: " + gpu.bdf);
    }
    return room;
}

// Each launch has a fresh log. Keep one cursor per child rather than rescanning its
// growing log at every readiness poll. A partial last line is not a ready receipt.
class HelperReadinessReader {
  public:
    explicit HelperReadinessReader(const fs::path& log) : input_(log, std::ios::binary) {
        if (!input_) throw std::runtime_error("cannot read helper readiness log " + log.string());
    }

    bool ready() {
        if (ready_) return true;
        std::array<char, 4096> chunk{};
        std::streamsize count = 0;
        do {
            input_.read(chunk.data(), chunk.size());
            count = input_.gcount();
            for (std::streamsize i = 0; i < count; ++i) {
                if (chunk[static_cast<size_t>(i)] == '\n') {
                    if (line_.starts_with("r3_moe_worker: ready ") ||
                        line_.starts_with("r3_moe_worker: waiting for engine runtime expert maps")) {
                        ready_ = true;
                        return true;
                    }
                    line_.clear();
                } else if (line_.size() < 8192) {
                    line_.push_back(chunk[static_cast<size_t>(i)]);
                }
            }
            if (!input_) input_.clear(); // new appended data is readable on the next poll
        } while (count == static_cast<std::streamsize>(chunk.size()));
        return false;
    }

  private:
    std::ifstream input_;
    std::string line_;
    bool ready_ = false;
};

// The engine refused its memory plan before loading weights: its structured room refusal exits with the typed
// admission-refused code (v2::exit_code_of) after printing needed/available/shortfall to its log. Memory moved since the
// owner admitted the plan (a build, the page cache); that is a resource refusal, not a launch failure.
constexpr int kEngineRoomRefusalExit = 4;

class Owner {
  public:
    explicit Owner(const Session& s) : s_(s) {}
    ~Owner() {
        for (int fd : stop_clients_)
            ::close(fd);
        if (listen_ >= 0) {
            ::close(listen_);
            std::error_code ec;
            fs::remove(s_.run_dir / "session.sock", ec);
        }
        if (handoff_lock_ >= 0)
            ::close(handoff_lock_);
        if (lock_ >= 0)
            ::close(lock_);
    }

    int run() {
        fs::create_directories(s_.run_dir);
        const bool took_over = s_.held_control && s_.held_control->lock >= 0;
        if (took_over) {
            lock_ = std::exchange(s_.held_control->lock, -1);
            listen_ = std::exchange(s_.held_control->listen, -1);
        } else {
            lock_ = ::open((s_.run_dir / "session.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        }
        if (lock_ < 0)
            throw std::runtime_error("cannot open the session lock: " + errno_text());
        if (!took_over && ::flock(lock_, LOCK_EX | LOCK_NB) != 0) {
            std::string who;
            if (const auto r = read_record(s_.run_dir))
                who = " (owner pid " + r->value("owner_pid", Json()).dump() + ")";
            std::cerr << "bc-serve: a session already runs in " << s_.run_dir.string() << who
                      << "; `bc-serve stop` it first\n";
            return 98;
        }
        // The lock is ours. An earlier owner that died without stopping its processes left them in its record:
        // while any of them is still the same process, this run directory's cards are taken.
        if (const auto r = read_record(s_.run_dir)) {
            const auto alive = alive_recorded(*r);
            if (!alive.empty()) {
                std::cerr << "bc-serve: the last session in " << s_.run_dir.string() << " (owner pid "
                          << r->value("owner_pid", Json()).dump() << ", " << r->value("state", std::string("?"))
                          << ") left processes running:\n";
                for (const auto& p : alive)
                    std::cerr << "  " << p.value("role", std::string("?")) << " pid " << p.at("pid") << ", log "
                              << p.value("log", std::string()) << '\n';
                std::cerr << "  they hold the cards; stop them (by their PIDs above) before a new session\n";
                return 98;
            }
        }
        // An earlier record is history, and a socket file left by a crashed owner is stale.
        std::error_code ec;
        if (fs::exists(s_.run_dir / "session.json"))
            fs::rename(s_.run_dir / "session.json", s_.run_dir / "session.previous.json", ec);
        if (s_.publish_feature_states) {
            if (fs::exists(s_.run_dir / "effective.v1.json", ec)) {
                fs::rename(s_.run_dir / "effective.v1.json", s_.run_dir / "effective.previous.json", ec);
                if (ec) std::cerr << "bc-serve: cannot archive previous settings\n";
            }
            const fs::path prior = s_.run_dir / feature_state::kFileName;
            if (fs::exists(prior)) {
                ec.clear();
                fs::rename(prior, s_.run_dir / "feature-states.previous.json", ec);
                if (ec)
                    throw PlanFailed("cannot archive previous feature-state snapshot: " + ec.message());
            }
        }
        if (!took_over)
            fs::remove(s_.run_dir / "session.sock", ec);
        record_ = {{"schema_version", 1},    {"owner_pid", ::getpid()}, {"started_at", utc_now()},
                   {"state", "created"},     {"events", Json::array()}, {"processes", Json::array()},
                   {"errors", Json::array()}, {"recorder", recorder_capture::unavailable("not_ready")}};
        event("created");
        if (save_failed_) {
            std::cerr << "bc-serve: no session starts without its record ("
                      << (s_.run_dir / "session.json").string() << ")\n";
            return 1;
        }
        // Owner-start host readings are sealed before planner/power admission
        // and before any measured GPU child. Never sample at ingest time.
        try {
            const std::string start = native_start_host_facts().dump(2) + "\n";
            write_atomic(s_.run_dir / "host-facts.start.v1.json", start);
            record_["host_facts_start_sha256"] = sha256_hex(start);
            if (!save())
                return 1;
        } catch (const std::exception& e) {
            std::cerr << "bc-serve: cannot persist native host-facts start receipt: " << e.what() << '\n';
            return 1;
        }
        if (!took_over)
            listen_socket();

        struct sigaction sa{};
        sa.sa_handler = on_signal;
        sigemptyset(&sa.sa_mask);
        for (int sig : {SIGINT, SIGTERM, SIGHUP})
            ::sigaction(sig, &sa, nullptr);
        ::signal(SIGPIPE, SIG_IGN);
        if (!took_over)
            g_signal = 0;

        int code = 0;
        std::vector<std::string> failures;
        try {
            if (took_over) {
                // A stop sent between the two attempts is queued on the socket: it is answered before any work.
                for (pollfd queued{listen_, POLLIN, 0}; ::poll(&queued, 1, 0) > 0;)
                    accept_one();
                if (stop_requested())
                    throw Stop{};
            }
            if (s_.quality)
                validate_quality_paths(*s_.quality);
            if (s_.power_hook.apply && s_.power_hook.begin_manifest)
                throw PlanFailed("power_hook: choose pre-plan or manifest admission, not both");
            if (bool(s_.power_hook.apply || s_.power_hook.begin_manifest) != bool(s_.power_hook.restore))
                throw PlanFailed("power_hook: begin/apply and restore must both be provided");
            if (s_.power_hook.begin_manifest && (!s_.power_hook.verify_serving || !s_.power_hook.verified_exit))
                throw PlanFailed(
                    "power_hook: manifest admission needs final verification and verified-exit proof");
            // `apply` is the pre-plan admission seam the owner tests drive; production sets `begin_manifest`, the
            // manifest-authenticated admission during the planner, before measurement.
            if (s_.power_hook.apply) {
                power_attempted_ = true; // restore even if apply partially writes before throwing
                require_callback(s_.power_hook.apply.invoke("session.power.apply"), "power_hook.apply");
                event("power_applied");
            }
            event("planning");
            Hooks hooks;
            hooks.helper_stop_timeout = timing_.helper_stop();
            publish_waits(false);
            hooks.limits = [this](const Json& section) {
                apply_limits(section, timing_);
                publish_waits(false);
            };
            hooks.phase = [this](bool measuring, size_t helpers) { begin_phase(measuring, helpers); };
            hooks.wait = [this](std::chrono::milliseconds d) { return service(d); };
            hooks.started = [this](ChildKind kind, const std::string& role, pid_t pid, const fs::path& log) {
                // Register first, even on forbidden starts; cleanup must
                // reap a child that never passed its pre-exec gate.
                track(role, pid, log);
                if (kind != ChildKind::native_config_inspector &&
                    s_.power_hook.begin_manifest && !power_admitted_)
                    throw PlanFailed("planner started a measuring child before durable power admission");
            };
            hooks.ended = [this](pid_t pid) { untrack(pid); };
            hooks.engine_cards = [this](const std::vector<std::string>& bdfs) { note_engine_cards(bdfs); };
            hooks.await_measurement_release = [this] {
                std::vector<std::string> failures;
                await_engine_cards(failures);
                if (!failures.empty()) throw PlanFailed(failures.front());
            };
            if (s_.power_hook.begin_manifest) {
                hooks.admit_power = [this](const fs::path& manifest, const v2::Manifest& typed, v2::PlanUse use) -> v2::Status {
                    if (power_attempted_)
                        return v2::make_error(v2::ConfigErrorCode::invalid_state, "session.power",
                                              "duplicate manifest power admission");
                    power_attempted_ = true; // restore even after a failed/partial begin
                    const auto result =
                        s_.power_hook.begin_manifest.invoke("session.power.begin_manifest", manifest, typed, use);
                    if (!result)
                        return result.error();
                    if (result.value())
                        return result.value();
                    record_["power_admission"] = {
                        {"manifest", manifest.string()},
                        {"phase", use == v2::PlanUse::measuring ? "measuring" : "serving"}};
                    if (!event("power_applied"))
                        return v2::make_error(v2::ConfigErrorCode::io_failure, "session.record",
                                              "cannot persist manifest-bound power admission before measuring");
                    power_admitted_ = true;
                    return std::nullopt;
                };
            }
            hooks.selected_segment = [this](const std::string& name) {
                if (name.rfind("/r3-serve-", 0) != 0 || name.size() > 220U)
                    throw PlanFailed("refusing an unqualified shared-memory transport name");
                if (handoff_lock_ >= 0)
                    throw PlanFailed("a session cannot select shared-memory transport twice");
                // The lock resides on the same kernel-backed shared-memory mount
                // as POSIX shm, not under a per-run-dir session root. It stays
                // locked until all children are verified dead and the owner has
                // unlinked its segment. No stored manifest bytes are changed.
                const std::string lock_path = "/dev/shm/.bigcherry-transport-" + sha256_hex(name) + ".lock";
                const int descriptor =
                    ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
                if (descriptor < 0)
                    throw PlanFailed("cannot lock shared-memory transport " + name + ": " + errno_text());
                if (::flock(descriptor, LOCK_EX | LOCK_NB) != 0) {
                    ::close(descriptor);
                    throw PlanFailed("shared-memory transport " + name + " already owned by another session");
                }
                // A crashed prior owner can leave the transport allocated even
                // after its flock is released. Do not reuse or unlink its
                // unknown contents until an operator has verified cleanup.
                const int existing = ::shm_open(name.c_str(), O_RDONLY | O_CLOEXEC, 0);
                if (existing >= 0) {
                    ::close(existing);
                    ::close(descriptor);
                    throw PlanFailed("shared-memory transport " + name +
                                     " still exists after an unverified stop");
                }
                if (errno != ENOENT) {
                    const std::string problem = errno_text();
                    ::close(descriptor);
                    throw PlanFailed("cannot inspect shared-memory transport " + name + ": " + problem);
                }
                handoff_lock_ = descriptor;
                handoff_shm_ = name;
                record_["handoff_shm"] = name; // journal name even if the planner fails after helpers start
                event("segment_selected");
            };
            // RSC38: size the start as if the kept files were free memory; the ones in its way go before an engine.
            hooks.make_room = [this](const v2::Manifest& draft, const fs::path& sys_root) { room_for_measuring(draft, sys_root); };
            kept_credit_.emplace(keep::total(kept_files()));
            plan_ = s_.plan.require("session.plan", s_.run_dir, hooks);
            kept_credit_.reset();
            if (s_.power_hook.begin_manifest && !power_admitted_)
                throw PlanFailed("planner returned without DURABLE authenticated pre-measure power admission");
            if (s_.power_hook.verify_serving)
                require_callback(s_.power_hook.verify_serving.invoke(
                                     "session.power.verify_serving",
                                     plan_.execution_manifest()),
                                 "power final manifest");
            record_["manifest"] = plan_.manifest.string();
            if (plan_.pinned_manifest) {
                record_["power_admission"]["origin_manifest"] = plan_.manifest.string();
                record_["power_admission"]["original_sha256"] = plan_.stored_sha256;
            }
            record_["port"] = plan_.port;
            record_["selection"] = plan_.summary;
            // Why the stored plan was or was not reused, and what each start phase cost: written once here and
            // as the later phases finish, never from a hot path.
            record_["plan_reuse"] = plan_.plan_reuse;
            record_["phases_ms"] = plan_.phase_ms.is_object() ? plan_.phase_ms : Json::object();
            if (s_.publish_feature_states) {
                // The pinned descriptor is the exact authenticated replay; never
                // reopen a replaceable stored-manifest pathname for this snapshot.
                const fs::path admitted = plan_.pinned_manifest ? plan_.pinned_manifest->path() : plan_.manifest;
                const Json document = Json::parse(read_file(admitted));
                try {
                    effective_ = effective::launcher(document, plan_.summary, utc_now());
                } catch (const std::exception&) {
                    effective_ = effective::launcher(Json::object(), Json::object(), utc_now());
                    effective_["launcher_unavailable"] = true;
                }
                const auto observed = feature_state::from_manifest(document, utc_now());
                write_atomic(s_.run_dir / feature_state::kFileName, observed.entries.dump(2) + "\n");
                record_["feature_states"] = observed.entries;
                const auto& spec = document.at("spec");
                try {
                    record_["expert_placement"] = expert_placement(spec);
                } catch (const std::exception& error) {
                    record_["expert_placement_error"] = error.what();
                }
                const auto& helpers = spec.at("processes").at("helpers");
                if (helpers.empty()) {
                    record_["calibration_record"] = Json{
                        {"status", "none"}, {"reason_code", "no_helpers"},
                        {"reason_detail", "engine-only session has no live policy calibration"}};
                } else {
                    const auto& selected = spec.at("handoff").at("placement").at("live_policy_state");
                    if (selected.at("configured").get<bool>()) {
                        const Json identity = policy_identity(spec);
                        record_["calibration_record"] = Json{
                            {"status", "selected"}, {"kind", "radiance.live_policy"},
                            {"identity", identity}};
                    } else {
                        record_["calibration_record"] = Json{
                            {"status", "none"},
                            {"reason_code", selected.at("reason_code")},
                            {"reason_detail", selected.at("reason_detail")}};
                    }
                }
                for (const auto& warning : observed.warnings)
                    std::cerr << "bc-serve: " << warning << '\n';
                if (s_.strict_production_features && !observed.warnings.empty())
                    throw PlanFailed("strict production feature refusal: " + observed.warnings.front());
            }
            if (!event("planned") && s_.publish_feature_states)
                throw PlanFailed("cannot persist the feature-state snapshot in the owner record");
            if (s_.lab_run) {
                if (plan_.forced_transactions == 0 && plan_.epoch_cycle_s == 0 && plan_.trace_level == 0)
                    throw PlanFailed("serve: the lab run's plan carries no forced placement schedule and no lane trace");
                event("lab_run", {{"forced_transactions", plan_.forced_transactions}, {"epoch_cycle_s", plan_.epoch_cycle_s},
                                  {"trace_level", plan_.trace_level}});
                if (plan_.trace_level)
                    std::cerr << "bc-serve: LAB RUN: helper request trace, every " << plan_.trace_level
                              << " requests; the plan was measured afresh and is not stored; the helper log carries the "
                                 "TRACE lines, and the timings include the instrumentation\n";
                else if (plan_.epoch_cycle_s)
                    std::cerr << "bc-serve: LAB RUN: same-placement epoch cycle every " << plan_.epoch_cycle_s
                              << " s of burst; the plan was measured afresh and is not stored; the helper log carries "
                                 "the completed cycle count\n";
                else
                    std::cerr << "bc-serve: LAB RUN: forced placement schedule of " << plan_.forced_transactions
                              << " transactions; the plan was measured afresh and is not stored; stop checks that all "
                                 "committed\n";
            }
            if (stop_requested())
                throw Stop{};
            // No-process PWR06 floor, before any serving helper OR engine is
            // launched. The measuring children have already been reaped.
            if (s_.power_hook.gfxoff_window)
                require_callback(s_.power_hook.gfxoff_window.invoke("session.gfxoff.floor", false),
                                 "gfxoff floor receipt");
            if (!plan_.stored_sha256.empty() &&
                sha256_hex(read_file(plan_.execution_manifest())) !=
                    plan_.stored_sha256)
                throw PlanFailed("replay: stored manifest bytes changed after authentication");
            if (s_.before_gpu_start)
                require_callback(s_.before_gpu_start.invoke("session.before_gpu_start", plan_),
                                 "pre-exec process boundary");
            recheck_native_host_room(plan_.native_helper_resident_mib);
            {
                const auto helpers_began = std::chrono::steady_clock::now();
                begin_phase(false, plan_.helpers.size());
                start_helpers();
                record_phase("helper_start", helpers_began);
            }
            // Ready helpers are already charged against live host room.
            if (!plan_.helpers.empty())
                recheck_native_host_room(0);
            if (s_.quality) {
                score_quality(*s_.quality);
            } else {
                try {
                    const auto engine_began = std::chrono::steady_clock::now();
                    start_engine();
                    if (!wait_health())
                        throw Stop{};
                    record_phase("engine_start_to_ready", engine_began);
                } catch (const Stop&) {
                    throw;
                } catch (...) {
                    // The engine did not come up on a plan this start took from the store: the engine's own
                    // admission is the safety net, so the entry goes and the next start measures afresh.
                    // A room refusal says the host had less memory just now, and a port that could not be bound says
                    // someone else holds it: neither says the stored plan is wrong, so the entry stays.
                    const std::string unbound = plan_.reused_store.empty() ? std::string() : bind_refusal_in(engine_log_);
                    if (!unbound.empty())
                        std::cerr << "bc-serve: the engine could not bind its port (" << unbound << "); the stored plan is kept\n";
                    if (!plan_.reused_store.empty() && !engine_refused_room_ && unbound.empty()) {
                        std::error_code ignored;
                        fs::remove(plan_.reused_store, ignored);
                        if (engine_config_refused_)
                            refused_stored_plan_ = plan_mismatch_in(engine_log_);
                        if (refused_stored_plan_.empty() || !s_.may_measure_again)
                            std::cerr << "bc-serve: the engine did not start on the stored plan; the stored entry is "
                                         "removed, the next start measures again\n";
                    }
                    throw;
                }
                event("healthy");
                const double start_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - created_).count();
                plan_.canary_timeout = timing_.canary_timeout;
                if (s_.power_hook.gfxoff_window)
                    require_callback(s_.power_hook.gfxoff_window.invoke("session.gfxoff.loaded_idle", true),
                                     "gfxoff loaded idle receipt");
                if (const auto why =
                        canary(plan_.port, s_.canary.prompt, s_.canary.expect, timing_.canary_timeout)) {
                    failures.push_back("start canary failed: the engine is up but " + *why);
                    code = 96;
                    throw Failed{};
                }
                event("canary_passed");
                report_start_rates(start_s);
                if (s_.runtime_guard) {
                    require_callback(s_.runtime_guard.invoke("session.runtime_guard", plan_, engine_log_),
                                     "runtime replay/heat/policy guard");
                    event("runtime_guard_ready");
                }
                {
                    const auto engine_start = report_kv_capacity();
                    if (s_.publish_feature_states) report_effective(engine_start);
                }
                // A speed test or release check must not pass on a value that was lowered or raised.
                if (s_.publish_feature_states && s_.strict_production_features) {
                    const Json warnings = record_.at("effective").value("warnings", Json::array());
                    if (!warnings.empty())
                        throw PlanFailed("strict production feature refusal: " + warnings.front().get<std::string>());
                }
                recorder_ready_ = true;
                record_["recorder"] = recorder_capture::unavailable("capture_incomplete");
                served_ = true;
                if (event("running")) remember_start();
                // The engine takes the file when it loads it. One still here did not match and must not come back.
                if (!keep_file_.empty()) {
                    std::error_code error;
                    if (fs::remove(keep_file_, error))
                        std::cerr << "bc-serve: the kept cache did not match this engine and was removed\n";
                }
                start_calibration_watch();
                while (service(timing_.poll)) {
                    poll_calibration_watch();
                    if (s_.runtime_watch)
                        require_callback(s_.runtime_watch.invoke("session.runtime_watch"),
                                         "live heat/policy guard");
                    if (const auto gone = served_child_gone()) {
                        failures.push_back(*gone + " exited while serving");
                        code = 1;
                        throw Failed{};
                    }
                }
                event("stop_requested", {{"by", stop_reason()}});
                // Before the children are stopped: the helper only answers while it runs.
                if (s_.lab_run && plan_.forced_transactions != 0)   // an epoch-cycle run has no schedule to verify
                    verify_forced_placement();
            }
        } catch (const Stop&) {
            if (s_.quality || s_.lab_run) code = 1;
            if (s_.lab_run)
                failures.push_back("lab run stopped before it was serving; the forced schedule did not run");
            event("stop_requested", {{"by", stop_reason()}});
        } catch (const Failed&) {
            if (code == 0)
                code = 1; // an explicit failure never looks successful
        } catch (const PlanStopped& e) {
            if (stop_requested()) {
                if (s_.quality || s_.lab_run) code = 1;
                if (s_.lab_run)
                    failures.push_back("lab run stopped before it was serving; the forced schedule did not run");
                event("stop_requested", {{"by", stop_reason()}});
            } else {
                failures.push_back(e.what());
                code = 97;
            }
        } catch (const PlanFailed& e) {
            failures.push_back(e.what());
            code = 97;
        } catch (const callback::Failure& failure) {
            bool plan_refusal = false;
            bool plan_stopped = false;
            if (failure.cause()) {
                try {
                    std::rethrow_exception(failure.cause());
                } catch (const PlanStopped&) {
                    plan_stopped = true;
                } catch (const PlanFailed&) {
                    plan_refusal = true;
                } catch (...) {
                }
            }
            if (plan_stopped && stop_requested()) {
                if (s_.quality || s_.lab_run) code = 1;
                if (s_.lab_run)
                    failures.push_back("lab run stopped before it was serving; the forced schedule did not run");
                event("stop_requested", {{"by", stop_reason()}});
            } else {
                failures.push_back("callback failed: " + std::string(failure.what()));
                code = (plan_refusal || plan_stopped) ? 97 : 1;
            }
        } catch (const std::exception& e) {
            failures.push_back(e.what());
            if (code == 0)
                code = 1;
        } catch (...) {
            failures.push_back("owner: unexpected non-standard exception");
            if (code == 0)
                code = 1;
        }
        // Read the model-directed, uncached recorder before the engine gets SIGINT.
        // Missing end totals are evidence of absence, never a zero-filled snapshot.
        if (recorder_ready_)
            capture_final_recorder();
        const bool keeping = served_ && code == 0 && failures.empty() && !keep_file_.empty();
        SaveWatch watch{save_status_, s_.keep_cache_file, s_.keep_cache_disk_file};
        if (keeping) event("saving_cache");
        // Stop every child, the engine first, each bounded; a survivor is never reported stopped.
        bool exited = true;
        if (!children_.empty()) {
            event("stopping");
            for (auto it = children_.rbegin(); it != children_.rend(); ++it) {
                const bool saving = keeping && it->role == "engine";
                const auto grace = it->role.rfind("helper", 0) == 0 ? timing_.helper_stop() : timing_.stop_grace;
                const bool gone = stop_group(it->pid, SIGINT, grace, saving ? &watch : nullptr);
                if (saving) {
                    std::ifstream input(save_status_);
                    std::string line, result;
                    while (std::getline(input, line)) result = line;
                    if (!gone || (!result.starts_with("saved ") && !result.starts_with("empty ") &&
                                  !result.starts_with("failed "))) result = "failed (shutdown interrupted or no result)";
                    std::cerr << "bc-serve: cache " << result << '\n';
                    if (gone && result.starts_with("failed")) {
                        // A killed writer can leave a large unrenamed file in either private folder.
                        for (const auto& path : {watch.ram, watch.disk}) {
                            if (path.empty()) continue;
                            const auto tmp = path.string() + ".tmp";
                            struct stat st{};
                            if (!::lstat(tmp.c_str(), &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
                                st.st_nlink == 1 && ::unlink(tmp.c_str()))
                                std::cerr << "bc-serve: cannot remove incomplete cache " << tmp << '\n';
                        }
                    }
                    record_["cache_save"] = result;
                    event(result.starts_with("failed") ? "cache_save_failed" :
                          result.starts_with("empty") ? "cache_empty" : "cache_saved", {{"result", result}});
                }
                if (!gone) {
                    exited = false;
                    failures.push_back(
                        it->role + " (pid " + std::to_string(it->pid) +
                        ") or a process of its group is still alive after SIGKILL; not reporting stopped "
                        "while it holds the cards");
                } else {
                    for (auto& p : record_["processes"])
                        if (p.value("pid", 0) == it->pid)
                            p["exited"] = true;
                }
            }
        }
        // Helpers use a cryptographically generated, per-run POSIX segment identity. On verified
        // exit (including a killed creator) the owner can retire it; it must never unlink a shared
        // name while any child or descendant may still map it.
        if (exited)
            await_engine_cards(failures);
        if (exited && !handoff_shm_.empty()) {
            if (::shm_unlink(handoff_shm_.c_str()) != 0 && errno != ENOENT)
                failures.push_back("cannot retire this session's shared segment " + handoff_shm_ + ": " +
                                   errno_text());
            else
                event("segment_retired");
        }
        // Never restore power if a process or descendant of any tracked group may still hold a card.
        if (exited && power_attempted_) {
            if (s_.power_hook.verified_exit) {
                const auto acknowledged = s_.power_hook.verified_exit.invoke("session.power.verified_exit");
                if (acknowledged)
                    failures.push_back("power exit proof failed: " + acknowledged->message);
            }
            const auto restored = s_.power_hook.restore.invoke("session.power.restore");
            if (!restored)
                failures.push_back("power_hook restore callback failed; keep journal: " +
                                   restored.error().message);
            else if (restored.value())
                failures.push_back("power_hook restore callback failed; keep journal: " +
                                   restored.value()->message);
            else
                event("power_restored");
        }
        // A failed intermediate record write is a session failure even if the hardware
        // and all children were safely stopped; the durable history cannot be trusted.
        if (save_failed_)
            failures.push_back("session record persistence failed; refusing to claim a clean stop");
        for (const auto& f : failures)
            record_["errors"].push_back(f);
        if (exited && !plan_.learned_store.empty()) {   // the engine wrote its last histogram as it left
            try {
                const uint64_t routes = learned::fold(plan_.learned_store, plan_.learned_histogram);
                std::cerr << "bc-serve: learned placement: " << routes << " routes of this session kept\n";
            } catch (const std::exception& e) {
                std::cerr << "bc-serve: learned placement: this session's routes were not kept: " << e.what() << '\n';
            }
        }
        // One more attempt of this same start, only for a refused stored measurement or for host memory that shrank
        // between the plan and the start (never a lab, quality or calibration run: those need the stated sizes; nor a
        // strict one, which would refuse the second start's warning after a whole load), and only after a clean teardown:
        // every child verified gone, power restored (any further failure, the restore's included, ends it), the
        // record durable, no stop asked for, and the cards still this process's to use.
        const bool room_changed = (!room_refusal_.empty() || engine_refused_room_) && !s_.lab_run && !s_.quality &&
                                  s_.calibration_ingest_store.empty() && !s_.strict_production_features;
        bool again = (!refused_stored_plan_.empty() || room_changed) && s_.may_measure_again && exited &&
                     failures.size() == 1 && !save_failed_ && !stop_requested();
        if (again) {
            const auto allowed = s_.may_measure_again.invoke("session.may_measure_again");
            again = allowed && allowed.value();
        }
        if (again && !refused_stored_plan_.empty())
            std::cerr << "bc-serve: WARNING the engine refused the stored measurement (" << refused_stored_plan_
                      << "); the entry is removed and this start measures again\n";
        else if (again) {
            const std::string warning = "memory: free memory changed while starting (" +
                                        (room_refusal_.empty() ? engine_room_refusal_in(engine_log_) : room_refusal_) +
                                        "); started again with sizes that fit";
            std::cerr << "bc-serve: WARNING " << warning << '\n';
            if (s_.held_control) s_.held_control->warnings.push_back(warning);
        }
        std::string final_state;
        if (again)
            final_state = "restarting";   // not a terminal state: launchers keep waiting
        else if (!exited)
            final_state = "exit_unverified";
        else if (failures.empty())
            final_state = "stopped";
        else
            final_state = "failed";
        const bool terminal_durable = event(final_state);
        if (!terminal_durable) {
            // The on-disk record may still say "running". Do not present the in-memory
            // stopped state as a successful durable terminal record to any client.
            final_state = "failed";
            record_["state"] = final_state;
            record_["errors"].push_back("terminal session state could not be persisted");
            std::cerr << "bc-serve: terminal session state could not be persisted\n";
        }
        if (!exited)
            code = 3;
        else if ((!terminal_durable || !failures.empty()) && code == 0)
            code = 1;
        for (const auto& f : failures)
            std::cerr << "bc-serve: " << f << '\n';
        reply_stop_clients(final_state, terminal_durable);
        if (again && terminal_durable) {
            if (s_.held_control) {
                s_.held_control->lock = std::exchange(lock_, -1);
                s_.held_control->listen = std::exchange(listen_, -1);
                s_.held_control->socket = s_.run_dir / "session.sock";
            }
            return kMeasureAgain;
        }
        return code;
    }

  private:
    struct Stop : std::exception {};
    struct Failed : std::exception {};
    struct Child {
        std::string role;
        pid_t pid;
        fs::path log;
    };

    const Session& s_;
    Timing timing_ = s_.timing;   // with the config's x-bigcherry.limits once it has been inspected
    std::chrono::milliseconds phases_{0};
    size_t helpers_ = 0;
    int lock_ = -1, listen_ = -1, handoff_lock_ = -1;
    bool stop_ = false;
    bool power_attempted_ = false;
    bool power_admitted_ = false;
    bool recorder_ready_ = false;
    std::string handoff_shm_;
    fs::path engine_log_;
    const std::chrono::steady_clock::time_point created_ = std::chrono::steady_clock::now();
    std::vector<fs::path> helper_logs_;
    std::optional<CalibrationWatch> calibration_watch_;
    std::vector<int> stop_clients_;
    std::vector<Child> children_;
    EngineStart plan_;
    vram::Baseline cards_baseline_;   // see note_engine_cards()
    // The quality engine verifies the parent's retained sealed admission after exec.
    // Keep it alive through the finite run and child cleanup, just like plan_.admission.
    std::optional<EngineInputs> quality_inputs_;
    std::vector<keep::Kept> kept_;                      // RSC38: the folder's files, oldest first, this config's last
    std::optional<ReclaimableHostMemory> kept_credit_;  // their bytes count as free while a plan is made
    bool kept_read_ = false, keeping_ = false;
    fs::path keep_file_;                                // what this serving start hands the engine; empty = nothing
    bool served_ = false;                               // the engine reached running
    uint64_t mailbox_bytes_ = 0;
    fs::path save_status_;
    std::shared_ptr<PinnedManifest> kept_admission_;    // held until the engine child is gone
    Json record_;
    Json effective_;
    fs::path history_path_;
    Json baseline_;

    void compare_start(Json& report) {
        if (s_.effective_store_root.empty() || !effective::complete_start(report)) return;
        try {
            const auto name = report.at("config").get<std::string>();
            if (name.empty()) return;
            const auto index = named_store_index(s_.effective_store_root, name);
            const auto path = index.parent_path() / "effective" / index.filename();
            baseline_ = effective::snapshot(report);
            const auto previous = Json::parse(read_file(path), nullptr, false);
            report["changes"] = effective::changes(previous, baseline_);
            history_path_ = path;
        } catch (const std::exception&) {
            std::cerr << "bc-serve: cannot compare previous settings\n";
        }
    }

    void remember_start() const {
        if (history_path_.empty()) return;
        try {
            fs::create_directories(history_path_.parent_path());
            const auto unique = history_path_.string() + "." + std::to_string(::getpid());
            write_atomic(unique, baseline_.dump() + "\n");
            fs::rename(unique, history_path_);
        } catch (const std::exception&) {
            std::cerr << "bc-serve: cannot save settings for the next start\n";
        }
    }

    // Require the PID/start-tick pair this owner registered, not merely any
    // process that happens to answer on its port after an unclean exit.
    bool owns_live_engine() const {
        for (const auto& entry : record_["processes"]) {
            if (!entry.is_object() || entry.value("role", "") != "engine" ||
                !entry.contains("pid") || !entry.contains("start_time"))
                continue;
            const auto now = start_time(entry.at("pid").get<pid_t>());
            return now && *now == entry.at("start_time").get<uint64_t>();
        }
        return false;
    }

    // End-only capture: one pull of the engine's registered providers, no polling.
    void capture_final_recorder() {
        const auto mark = [this](const char* reason) {
            record_["recorder"] = recorder_capture::unavailable(reason);
        };
        try {
            if (!owns_live_engine()) {
                mark("process_exited");
                save();
                return;
            }
            const auto timeout = std::min(timing_.health_interval, timing_.stop_grace);
            const auto models = http(plan_.port, "GET", "/v1/models", "", timeout);
            if (!models) {
                mark("timeout");
                save();
                return;
            }
            if (models->status != 200) throw std::invalid_argument("model listing unavailable");
            const Json listing = Json::parse(models->body);
            if (!listing.is_object() || !listing.contains("data") ||
                !listing["data"].is_array() || listing["data"].size() != 1 ||
                !listing["data"][0].is_object() || !listing["data"][0].contains("id") ||
                !listing["data"][0]["id"].is_string())
                throw std::invalid_argument("recorder cannot select a unique owned model");
            const std::string model = listing["data"][0]["id"].get<std::string>();
            std::string query;
            static constexpr char hex[] = "0123456789ABCDEF";
            for (const unsigned char c : model) {
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') {
                    query.push_back(static_cast<char>(c));
                } else {
                    query.push_back('%');
                    query.push_back(hex[c >> 4]);
                    query.push_back(hex[c & 15]);
                }
            }
            if (query.empty()) throw std::invalid_argument("empty recorder model");
            const auto response = http(plan_.port, "GET",
                                       "/admin/recorder/snapshot?model=" + query, "", timeout);
            if (!response) mark("timeout");
            else if (response->status == 404) mark("not_registered");
            else if (response->status != 200) mark("snapshot_error");
            else if (!owns_live_engine()) mark("process_exited");
            else {
                const auto prepared = recorder_capture::prepare(response->body);
                try {
                    write_atomic(s_.run_dir / prepared.receipt.at("file").get<std::string>(),
                                 response->body);
                    record_["recorder"] = prepared.receipt;
                } catch (const std::exception&) {
                    mark("snapshot_error");
                }
            }
        } catch (const std::exception&) {
            mark("invalid_payload");
        } catch (...) {
            mark("snapshot_error");
        }
        save(); // Durable reference before child teardown, including failures.
    }

    // The engine's start-up report of what its KV cache really holds (rad0074), repeated where the owner starts the
    // session and kept in the record for `start` and `status`.
    void report_effective(const std::string& engine_start) {
        try {
            const auto reply = http(plan_.port, "GET", "/diagnostics", "", 5s);
            if (!reply) effective_["unavailable"] = "no response within five seconds";
            else if (reply->status != 200) effective_["unavailable"] = "HTTP " + std::to_string(reply->status);
            else effective_ = effective::collect(effective_, Json::parse(reply->body));
        } catch (const std::exception&) {
            effective_["unavailable"] = "invalid diagnostics response";
        }
        try {
            effective::report_features(effective_, engine_start, helper_texts());
        } catch (const std::exception&) {
            std::cerr << "bc-serve: feature state unavailable\n";
        }
        // The owner's own warnings go first: a restart or a raised limit explains what follows.
        {
            Json own = Json::array();
            if (s_.held_control)
                for (const auto& warning : s_.held_control->warnings) own.push_back(warning);
            for (const auto& warning : limit_warnings_) own.push_back(warning);
            if (!own.empty()) {
                for (const auto& warning : effective_.value("warnings", Json::array())) own.push_back(warning);
                effective_["warnings"] = std::move(own);
            }
        }
        record_["effective"] = effective_;
        if (record_.contains("expert_placement")) {
            try {
                apply_held_experts(record_["expert_placement"], effective_);
            } catch (const std::exception& error) {
                std::cerr << "bc-serve: cannot update expert placement: " << error.what() << '\n';
            }
        }
        auto& report = record_.at("effective");
        compare_start(report);
        std::cout << effective::summary(report);
        if (record_.contains("expert_placement"))
            std::cout << expert_placement_table(record_.at("expert_placement"));
        std::cout << std::flush;
        try {
            write_atomic(s_.run_dir / "effective.v1.json", report.dump(2) + "\n");
        } catch (const std::exception&) {
            std::cerr << "bc-serve: cannot save effective settings\n";
        }
    }

    std::string report_kv_capacity() {
        Json lines = Json::array();
        std::istringstream log(read_file(engine_log_));
        for (std::string line; std::getline(log, line);)
            if (const auto at = line.find("kv capacity: "); at != std::string::npos) {
                lines.push_back(line.substr(at));
                std::cout << line.substr(at) << std::endl;
            }
        if (!lines.empty())
            record_["kv_capacity"] = std::move(lines);
        return std::move(log).str();
    }

    // A record that cannot be written is reported, never a reason to skip stopping a child (but no process is
    // started that the record cannot name: see track).
    bool save() {
        try {
            write_atomic(s_.run_dir / "session.json", record_.dump(2) + "\n");
            return true;
        } catch (const std::exception& e) {
            if (!save_failed_)
                std::cerr << "bc-serve: the session record cannot be written: " << e.what() << '\n';
            save_failed_ = true;
            return false;
        } catch (...) {
            if (!save_failed_)
                std::cerr << "bc-serve: the session record write threw an unknown exception\n";
            save_failed_ = true;
            return false;
        }
    }
    bool save_failed_ = false;

    // What each helper logged: its own log, or its lines in the engine's when the engine runs the helpers.
    std::vector<std::string> helper_texts() const {
        std::vector<std::string> out;
        for (const auto& path : helper_logs_) out.push_back(read_file(path));
        if (plan_.runner_cards.empty()) return out;
        const std::string engine = read_file(engine_log_);
        for (size_t i = 0; i < plan_.runner_cards.size(); ++i) out.push_back(effective::helper_lines(engine, i));
        return out;
    }

    // RSC63: one line with each stage's rate. A report only: nothing here may fail a start.
    void report_start_rates(double total_s) const {
        try {
            const auto helpers = helper_texts();
            const auto seconds = [&](const char* key) { return record_.at("phases_ms").value(key, 0.0) / 1000.0; };
            const std::string line = bc::serving::start_rates(read_file(engine_log_), helpers, total_s,
                seconds("measure"), seconds("runtime_identity"), seconds("helper_start"));
            if (!line.empty()) std::cerr << "bc-serve: " << line << '\n';
        } catch (const std::exception& e) {
            std::cerr << "bc-serve: start rates not reported: " << e.what() << '\n';
        }
    }

    void track(const std::string& role, pid_t pid, const fs::path& log,
               const std::vector<std::string>* exact_argv = nullptr) {
        children_.push_back({role, pid, log});
        Json p = {{"role", role}, {"pid", pid}, {"pgid", pid}, {"log", log.string()}};
        if (exact_argv) {
            // Native measurement facts: capture the exact argv that fork/exec
            // received, including its ephemeral heat nonce. Only the owner
            // writes this receipt; no Python is loaded into the engine.
            p["argv"] = *exact_argv;
            p["env"] = plan_.runtime; // curated child overrides, never ambient secrets
        }
        // the child waits behind its start gate until this returns, so it cannot have exited yet; its start
        // time is read whatever its state, so the record names it either way
        if (const auto st = proc_stat(pid))
            p["start_time"] = st->start;
        record_["processes"].push_back(p);
        event("started", {{"role", role}, {"pid", pid}});
        // durable before anything else happens: an owner that dies must leave a record naming this process
        if (!p.contains("start_time") || !save())
            throw std::runtime_error("the session record cannot name " + role + " (pid " + std::to_string(pid) +
                                     "); stopping it: no process runs that a later stop could not find");
    }
    void untrack(pid_t pid) {
        children_.erase(
            std::remove_if(children_.begin(), children_.end(), [&](const Child& c) { return c.pid == pid; }),
            children_.end());
        for (auto& p : record_["processes"])
            if (p.value("pid", 0) == pid)
                p["exited"] = true;
        save();
    }

    // Elapsed monotonic milliseconds of one owner phase, kept in the record's phases_ms (saved by the next event).
    void record_phase(const char* phase, std::chrono::steady_clock::time_point began) {
        record_["phases_ms"][phase] = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - began).count();
    }

    // Off unless the session names a store. Any failure to watch or store is reported, never a serving failure.
    void start_calibration_watch() {
        if (s_.calibration_ingest_store.empty() || (helper_logs_.empty() && plan_.runner_cards.empty())) return;
        const fs::path& log = helper_logs_.empty() ? engine_log_ : helper_logs_.front();   // only helper 0 writes the record
        try {
            const fs::path admitted = plan_.pinned_manifest ? plan_.pinned_manifest->path() : plan_.manifest;
            calibration_watch_.emplace(log, s_.calibration_ingest_store,
                                       live_policy_target_from_manifest(admitted));
            event("calibration_watch", {{"status", "watching"}, {"log", log.string()},
                                        {"identity", calibration_watch_->identity()}});
        } catch (const std::exception& e) {
            std::cerr << "bc-serve: calibration ingest not watching: " << e.what() << '\n';
            calibration_watch_.reset();
        }
    }
    void poll_calibration_watch() {
        if (!calibration_watch_) return;
        try {
            const bool decided = calibration_watch_->poll();
            if (const std::string line = calibration_watch_->take_status_line(); !line.empty()) std::cerr << "bc-serve: " << line << '\n';
            if (!decided) return;
            const bool stored = calibration_watch_->state() == CalibrationWatch::State::stored;
            if (!stored) std::cerr << "bc-serve: " << calibration_watch_->detail() << '\n';
            event("calibration_ingest", {{"status", stored ? "stored" : calibration_watch_->state() == CalibrationWatch::State::unqualified ? "unqualified" : "not_stored"},
                                         {"detail", calibration_watch_->detail()}});
        } catch (const std::exception& e) {
            std::cerr << "bc-serve: calibration ingest: " << e.what() << '\n';
        }
        if (calibration_watch_->state() != CalibrationWatch::State::waiting) calibration_watch_.reset();
    }

    // What `start` and `stop` wait for, in the session record: the sum of the phases entered so far (a second
    // measuring pass adds its own), or the stated total.
    void publish_waits(bool announce) {
        using std::chrono::duration_cast;
        using std::chrono::seconds;
        const auto stated = timing_.detached_start_timeout;
        record_["start_wait_s"] = duration_cast<seconds>(stated.count() ? stated : phases_ + timing_.health_timeout).count();
        const auto stop = timing_.stop_wait_timeout.count() ? timing_.stop_wait_timeout : timing_.stop_total(helpers_);
        record_["stop_wait_s"] = duration_cast<seconds>(stop).count();
        if (announce)
            save();
    }

    void begin_phase(bool measuring, size_t helpers) {
        helpers_ = std::max(helpers_, helpers);
        const auto allowed = measuring ? timing_.measuring_total(helpers) : timing_.serving_total(helpers);
        const auto raise = [this](const char* key, std::chrono::milliseconds& stated, std::chrono::milliseconds least) {
            if (!stated.count() || stated >= least) return;
            const std::string name = std::string("x-bigcherry.limits.") + key;
            const std::string warning = name + " is " + std::to_string(stated.count() / 1000) + " s, below the " +
                                        std::to_string(least.count() / 1000) +
                                        " s its phases are allowed one after another; the sum is used";
            stated = {};   // not stated: the waits then follow the running sum of the phases entered
            if (std::none_of(limit_warnings_.begin(), limit_warnings_.end(),
                             [&](const std::string& seen) { return seen.rfind(name, 0) == 0; })) {
                limit_warnings_.push_back(warning);
                std::cerr << "bc-serve: WARNING " << warning << '\n';
            }
        };
        raise("detached-start-s", timing_.detached_start_timeout, allowed);
        raise("stop-wait-s", timing_.stop_wait_timeout, timing_.stop_total(helpers));
        phases_ += allowed;
        publish_waits(true);
    }

    bool event(const std::string& kind, const Json& detail = Json::object()) {
        Json e = {{"at", utc_now()}, {"kind", kind}};
        for (auto it = detail.begin(); it != detail.end(); ++it)
            e[it.key()] = it.value();
        record_["events"].push_back(e);
        record_["state"] = kind;
        return save();
    }

    bool stop_requested() const {
        return stop_ || g_signal != 0;
    }
    std::string stop_reason() const {
        if (g_signal != 0)
            return std::string("signal ") + std::to_string(int(g_signal));
        return stop_ ? "control socket" : "unknown";
    }

    void listen_socket() {
        const SocketAddress addr(s_.run_dir);
        listen_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (listen_ < 0)
            throw std::runtime_error("control socket: " + errno_text());
        if (::bind(listen_, addr.get(), sizeof addr.addr) != 0 || ::listen(listen_, 8) != 0)
            throw std::runtime_error("control socket " + addr.path + ": " + errno_text());
        ::chmod(addr.path.c_str(), 0600);
    }

    // Wait up to `d` while answering the control socket; false once a stop is requested.
    bool service(std::chrono::milliseconds d) {
        const auto deadline = Clock::now() + d;
        do {
            if (stop_requested())
                return false;
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            pollfd p{listen_, POLLIN, 0};
            const int r = ::poll(&p, 1, int(std::clamp<long long>(left, 0, 100)));
            if (r > 0)
                accept_one();
        } while (Clock::now() < deadline);
        return !stop_requested();
    }

    void accept_one() {
        const int fd = ::accept4(listen_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0)
            return;
        std::string cmd = read_until(fd, Clock::now() + 2s, true);
        cmd = cmd.substr(0, cmd.find('\n'));
        if (cmd == "status") {
            Json reply = record_;
            reply["ok"] = true;
            write_all(fd, reply.dump() + "\n");
            ::close(fd);
        } else if (cmd == "stop") {
            stop_ = true;
            stop_clients_.push_back(fd); // answered once every child has exited (or could not be stopped)
        } else {
            write_all(fd, Json({{"ok", false}, {"error", "unknown command (status, stop)"}}).dump() + "\n");
            ::close(fd);
        }
    }

    // The cards an engine child is about to take, read BEFORE it launches: their VRAM counters are what "released" means
    // for this session. A card is read once (the earliest reading stays), by the first engine that names it. A counter that
    // cannot be read refuses the launch, naming the card. A baseline taken while an earlier release was still in flight is
    // high, which weakens the guarantee (the wait ends at a level that still holds some of that release) as well as
    // shortening it; a measure-again restart is another owner and starts over.
    void note_engine_cards(const std::vector<std::string>& bdfs) {
        if (s_.card_sys_root.empty())
            return;
        std::vector<std::string> fresh;
        for (const auto& bdf : bdfs)
            if (!cards_baseline_.count(bdf) && std::find(fresh.begin(), fresh.end(), bdf) == fresh.end())
                fresh.push_back(bdf);
        if (fresh.empty())
            return;
        try {
            for (auto& entry : vram::snapshot(fresh, s_.card_sys_root, s_.card_release))
                cards_baseline_.insert(std::move(entry));
        } catch (const vram::Refused& e) {
            throw PlanFailed(e.what());
        }
    }

    // After every child is verified gone: `stop` is answered only once the engine's cards gave their VRAM back, so the next
    // start reads them free. A card that does not come back within stop_grace fails this stop with the numbers; power is
    // restored and the terminal record written all the same (the processes are gone).
    void await_engine_cards(std::vector<std::string>& failures) {
        if (s_.card_sys_root.empty() || cards_baseline_.empty())
            return;
        try {
            const auto unowned =
                vram::await_release(cards_baseline_, s_.card_sys_root, timing_.stop_grace, s_.card_release, "engine");
            Json detail = Json::object();
            if (!unowned.empty())
                detail["unowned_bytes"] = unowned;
            event("cards_released", detail);
        } catch (const vram::Refused& e) {
            failures.push_back(std::string("the engine's cards did not release their VRAM: ") + e.what());
        }
    }

    void reply_stop_clients(const std::string& state, bool terminal_durable) {
        for (int fd : stop_clients_) {
            Json reply = record_;
            reply["ok"] = terminal_durable && !save_failed_ && state == "stopped";
            if (!terminal_durable) {
                reply["state"] = "failed";
                reply["durable"] = false;
                reply["error"] = "terminal session state could not be persisted";
            }
            write_all(fd, reply.dump() + "\n");
            ::close(fd);
        }
        stop_clients_.clear();
    }

    // RSC38. The kept files of the folder, read once; a folder that cannot be trusted turns keeping off for this run.
    std::vector<keep::Kept>& kept_files() {
        if (!kept_read_ && (!s_.keep_cache_file.empty() || !s_.keep_cache_disk_file.empty())) {
            try {
                if (!s_.keep_cache_disk_file.empty())
                    keep::open_folder(s_.keep_cache_disk_file.parent_path(), s_.keep_cache_disk_file);
                // Only the RAM folder can give memory back to this start.
                if (!s_.keep_cache_file.empty())
                    kept_ = keep::open_folder(s_.keep_cache_file.parent_path(), s_.keep_cache_file);
                keeping_ = true;
            } catch (const std::exception& error) {
                std::cerr << "bc-serve: conversations are not kept: " << error.what() << "\n";
            }
            kept_read_ = true;
        }
        return kept_;
    }
    // Spill the oldest RAM file when permitted, otherwise discard it.
    void drop_kept(const keep::Kept& file) {
        if (!s_.keep_cache_disk_file.empty()) {
            keep::spill(file.path, s_.keep_cache_disk_file.parent_path());
            return;
        }
        std::error_code error;
        if (!fs::remove(file.path, error) || error)
            throw PlanFailed("cannot drop the kept cache " + file.path.string() + ": " + error.message());
        std::cerr << "bc-serve: kept cache " << file.path.filename().string() << " (" << file.bytes
                  << " bytes) dropped: this start needs the memory\n";
    }
    // The helpers touch the entire mailbox before the engine starts. MemAvailable
    // alone cannot tell us whether the POSIX shared-memory mount has room.
    void room_for_mailbox(const v2::Manifest& manifest) {
        const auto& spec = manifest.spec;
        if (!keeping_ || s_.keep_cache_file.empty() || spec.processes.helpers.empty()) return;
        struct stat folder{}, mount{};
        if (::stat("/dev/shm", &mount) || ::stat(s_.keep_cache_file.parent_path().c_str(), &folder) ||
            folder.st_dev != mount.st_dev) return;

        namespace shm = r3::moe_shm;
        bc::experts::Container model;
        MoeShape shape{};
        shm::v26::Layout layout{};
        if (!model.open(spec.intent.model.c_str()) || !bc::experts::container_shape(model, &shape))
            return; // A fixture or an unsupported container cannot justify dropping a file.
        const shm::LayoutShape dimensions{shape.hidden, shape.top_k, shape.experts, shm::kMaxRows,
                                         shm::kActGroup, shape.intermediate};
        const shm::v26::Topology ranks{uint32_t(spec.processes.helpers.size()),
                                       uint32_t(spec.processes.engine.scheduler.tp)};
        if (shm::v26::layout_for(dimensions, model.layers, ranks, &layout) != shm::v26::Refusal::None)
            throw PlanFailed("cannot size shared memory for the helper mailbox");
        mailbox_bytes_ = layout.bytes;
        const auto available = [] { return uint64_t(fs::space("/dev/shm").available); };
        if (available() >= layout.bytes) return;
        std::cerr << "bc-serve: making room for " << layout.bytes << " helper mailbox bytes in /dev/shm\n";
        const bool fits = keep::make_room(kept_, layout.bytes, available, [this](const keep::Kept& file) { drop_kept(file); });
        if (kept_credit_) kept_credit_.emplace(keep::total(kept_));
        if (!fits) throw PlanFailed("insufficient /dev/shm space for the helper mailbox");
    }
    // Drop for the measuring pass what it needs for real. Where the pool does not fit even without the files, the
    // planner refuses it and nothing is dropped.
    void room_for_measuring(const v2::Manifest& draft, const fs::path& sys_root) {
        room_for_mailbox(draft);
        if (!kept_credit_ || kept_.empty() || resources::preflight_host_pool(draft, detect(sys_root))) return;
        for (;;) {
            kept_credit_.reset();
            if (kept_.empty() || !resources::preflight_host_pool(draft, detect(sys_root))) break;
            drop_kept(kept_.front());
            kept_.erase(kept_.begin());
        }
        kept_credit_.emplace(keep::total(kept_));
    }
    // Load in place. Only the stopped engine knows how many complete conversations each folder can hold.
    void choose_keep_file(const v2::HostResources& host, bool shared_memory) {
        keep_file_.clear();
        if (!keeping_) return;
        std::error_code error;
        if (shared_memory || !host.kv_mib) {
            fs::remove(s_.keep_cache_file, error);
            fs::remove(s_.keep_cache_disk_file, error);
            std::cerr << "bc-serve: conversations of this config are not kept: "
                      << (shared_memory ? "a card shares memory with the CPU" : "the RAM cache is off") << '\n';
            return;
        }
        keep_file_ = keep::load_path(s_.keep_cache_file, s_.keep_cache_disk_file);
    }

    void recheck_native_host_room(uint64_t helper_resident_mib) {
        if (!plan_.native_launch || !plan_.pinned_manifest)
            throw PlanFailed("native serving pre-exec requires admitted launch inputs and a sealed manifest");
        const auto manifest = plan_.admitted_manifest();
        if (!manifest)
            throw PlanFailed(v2::render_human("native serving pre-exec", manifest.error()));
        const auto& admitted = manifest.value();
        const auto& spec = admitted.spec;
        const auto native = v2::native_config_view(admitted);
        if (!native || !spec.plan.resource_inputs || !spec.plan.engine_memory)
            throw PlanFailed("native serving pre-exec requires a measured native plan");
        plan_.native_launch->root.require_matches(native->identity.resolution_root);
        const auto& sys_root = plan_.native_launch->sys_root;
        const auto tp = spec.processes.engine.scheduler.tp;
        const auto slot_bytes = spec.plan.engine_memory->expected.checkpoints.slot_bytes;
        for (;;) {
            const Json facts = detect(sys_root);
            const auto live = measure_session_live_room(admitted, facts, sys_root);
            if (!live)
                throw PlanFailed(v2::render_human("native serving pre-exec room", live.error()));
            auto inputs = *spec.plan.resource_inputs;
            inputs.mem_available_bytes = live.value().mem_available_bytes;
            inputs.cgroup_headroom_bytes = live.value().cgroup_headroom_bytes;
            inputs.pin_available_bytes = live.value().pin_available_bytes;
            const auto refusal = v2::require_measured_host_room(spec.resources.host, tp, slot_bytes, inputs, helper_resident_mib);
            const auto room = static_cast<uint64_t>(std::min(inputs.mem_available_bytes, inputs.cgroup_headroom_bytes));
            const auto demand = v2::measured_host_demand(spec.resources.host, tp, slot_bytes, inputs, helper_resident_mib);
            if (!refusal) {
                const auto& cards = spec.processes.engine.device.gpus;
                bool shared_memory = false;
                for (const auto& card : facts.at("gpus"))
                    if (card.value("shares_host_memory", false) &&
                        std::find(cards.begin(), cards.end(), card.at("bdf").get<std::string>()) != cards.end())
                        shared_memory = true;
                kept_files();
                choose_keep_file(spec.resources.host, shared_memory);
                return;
            }
            // RSC38: kept conversations give way before a start is refused, oldest first and this config's own last. Only
            // when memory is what is short: a file holds none of what a pin limit counts.
            if (refusal->code == v2::ConfigErrorCode::admission_refused && demand &&
                room < static_cast<uint64_t>(*demand) && !kept_files().empty()) {
                drop_kept(kept_.front());
                kept_.erase(kept_.begin());
                continue;
            }
            const std::string why = v2::render_human("native serving pre-exec room", *refusal);
            if (refusal->code == v2::ConfigErrorCode::admission_refused) room_refusal_ = why;   // not bad facts
            throw PlanFailed(why);
        }
    }

    void start_helpers() {
        if ((!plan_.helpers.empty() || !plan_.runner_visibility.empty()) && keeping_ && plan_.pinned_manifest) {
            const auto manifest = plan_.admitted_manifest();
            if (!manifest) throw PlanFailed(v2::render_human("helper mailbox", manifest.error()));
            room_for_mailbox(manifest.value());
        }
        // Fresh readiness log per launch: measuring-start output must never be mistaken for current
        // readiness.
        for (const auto& h : plan_.helpers) {
            const fs::path log = s_.run_dir / (h.role + "-" + stamp() + ".log");
            {
                std::ofstream fresh(log, std::ios::trunc);
                if (!fresh)
                    throw std::runtime_error(h.role + ": cannot create readiness log " + log.string());
            }
            const pid_t pid = spawn(
                h.argv, child_environment(environ, h.runtime), log, [&](pid_t p) { track(h.role, p, log); },
                h.settings ? h.settings->descriptor() : -1);
            HelperReadinessReader readiness(log);
            const auto deadline = Clock::now() + timing_.helper_timeout;
            bool ready = false;
            while (Clock::now() < deadline) {
                if (const auto gone = exited_child())
                    throw std::runtime_error(h.role + ": helper set lost a child before readiness: " + *gone);
                ready = readiness.ready();
                if (ready)
                    break;
                if (!service(timing_.helper_interval))
                    throw Stop{};
            }
            if (!ready)
                throw std::runtime_error(h.role + " not ready within " +
                                         std::to_string(timing_.helper_timeout.count() / 1000) + "s; see " +
                                         log.string());
            // A ready line from a process that just exited does not satisfy the gate.
            if (const auto gone = exited_child())
                throw std::runtime_error(h.role + ": child exited after reporting ready: " + *gone);
            helper_logs_.push_back(log);
            event("ready", {{"role", h.role}, {"pid", pid}});
        }
        if (!plan_.helpers.empty())
            require_segment(plan_.handoff_shm);
    }

    static void validate_quality_paths(const QualityScore& score) {
        if (score.record()) {
            std::error_code error;
            if (!score.reference.is_absolute() || !fs::is_directory(score.reference) ||
                !fs::is_empty(score.reference, error) || error || !score.output.empty())
                throw PlanFailed("quality: recording needs an absolute, existing, empty reference directory and no output");
            if (!score.corpus.is_absolute() || !fs::is_regular_file(score.corpus))
                throw PlanFailed("quality: recording needs an absolute corpus file");
            return;
        }
        if (!score.reference.is_absolute() || !fs::is_regular_file(score.reference / "kld.json"))
            throw PlanFailed("quality: the reference needs an absolute, recorded KL directory");
        if (!score.output.is_absolute() || !fs::is_directory(score.output.parent_path()) ||
            fs::symlink_status(score.output).type() != fs::file_type::not_found ||
            fs::symlink_status(score.output.string() + ".rows").type() != fs::file_type::not_found)
            throw PlanFailed("quality: output and row sidecar need unused absolute paths in an existing directory");
    }

    // The initial owner map of the manifest this score runs on, resolved to helpers: what to read to choose a legal
    // swap (both experts on different helpers, each helper able to hold the other's expert format).
    void write_owner_map() {
        const fs::path manifest_path = plan_.execution_manifest();
        const Json doc = Json::parse(read_file(manifest_path), nullptr, false);
        if (!doc.is_object() || !doc.contains("spec"))
            throw PlanFailed("quality: cannot read the manifest for its owner map");
        const Json& spec = doc.at("spec");
        const Json& owners = spec.at("plan").at("owner_map");
        const Json& helpers = spec.at("processes").at("helpers");
        if (!owners.at("helpers").is_array() || owners.at("helpers").size() != helpers.size())
            throw PlanFailed("quality: the owner map and the helpers of the manifest differ");
        Json out = {{"manifest", plan_.manifest.string()},
                    {"owner_map_sha256", owners.at("owner_map_sha256")},
                    {"helpers", Json::array()}};
        for (size_t i = 0; i < helpers.size(); ++i) {
            const Json& h = helpers.at(i);
            const Json& set = owners.at("helpers").at(i);
            std::string arch;
            for (const Json& gpu : spec.at("facts").at("gpus"))
                if (gpu.at("bdf") == h.at("gpu"))
                    arch = gpu.at("arch").get<std::string>();
            out["helpers"].push_back({{"index", i}, {"role", h.at("role")}, {"gpu", h.at("gpu")}, {"arch", arch},
                                      {"tier", h.at("tier")}, {"formats", h.at("formats")},
                                      {"count", set.at("count")}, {"bytes", set.at("bytes")},
                                      {"experts", set.at("experts")}});
        }
        write_atomic(s_.run_dir / "owner-map.json", out.dump() + "\n");
        event("owner_map_written", {{"file", (s_.run_dir / "owner-map.json").string()},
                                    {"owner_map_sha256", owners.at("owner_map_sha256")}});
    }

    // The forced placement schedule runs inside helper 0 once the engine is serving, so it lands during the pass.
    // When the score is over, or a lab serve is asked to stop, helper 0 is asked for its report (SIGUSR1) and every
    // transaction must have committed: a run whose swaps were aborted or are still in flight measured a placement
    // nobody asked for.
    void verify_forced_placement() {
        const std::string who = s_.quality ? "quality" : "serve";
        const auto helper = std::find_if(children_.begin(), children_.end(),
                                         [](const Child& c) { return c.role == "helper0"; });
        if (helper == children_.end())
            throw PlanFailed(who + ": a forced placement schedule has no helper0 to run it");
        static const std::regex report_line(
            R"(forced placement helper=0 attempted=([0-9]+) committed=([0-9]+) aborted=([0-9]+) inflight=([0-9]+))");
        static const std::regex swap_line(
            R"(forced resolved transaction=([0-9]+) epoch=([0-9]+) swap=([0-9]+):([0-9]+):([0-9]+):([0-9]+) helpers=([0-9]+):([0-9]+))");
        const uint64_t expected = plan_.forced_transactions;
        const auto deadline = Clock::now() + timing_.stop_grace;
        size_t seen = 0;
        {
            const std::string text = read_file(helper->log);
            seen = std::distance(std::sregex_iterator(text.begin(), text.end(), report_line), std::sregex_iterator());
        }
        std::array<uint64_t, 4> last{};
        Json last_swaps = Json::array();
        bool received = false;
        const auto record_report = [&] {
            event("forced_placement", {{"expected", expected}, {"attempted", last[0]}, {"committed", last[1]},
                                       {"aborted", last[2]}, {"inflight", last[3]}, {"swaps", last_swaps},
                                       {"log", helper->log.string()}});
            if (s_.lab_run)
                std::cerr << "bc-serve: LAB RUN: forced placement committed " << last[1] << " of " << expected
                          << " (attempted " << last[0] << ", aborted " << last[2] << ", in flight " << last[3] << ")\n";
        };
        for (;;) {
            ::kill(helper->pid, SIGUSR1);
            const std::string text = read_file(helper->log);
            const size_t reports =
                std::distance(std::sregex_iterator(text.begin(), text.end(), report_line), std::sregex_iterator());
            if (reports > seen) {
                std::smatch m;
                auto it = std::sregex_iterator(text.begin(), text.end(), report_line);
                for (size_t i = 0; i + 1 < reports; ++i) ++it;
                m = *it;
                for (size_t i = 0; i < 4; ++i) last[i] = std::stoull(m[i + 1].str());
                seen = reports;
                received = true;
                last_swaps = Json::array();
                for (auto w = std::sregex_iterator(text.begin(), text.end(), swap_line); w != std::sregex_iterator(); ++w)
                    last_swaps.push_back({{"transaction", std::stoull((*w)[1].str())},
                                          {"a", {std::stoull((*w)[3].str()), std::stoull((*w)[4].str())}},
                                          {"b", {std::stoull((*w)[5].str()), std::stoull((*w)[6].str())}},
                                          {"a_to_helper", std::stoull((*w)[7].str())},
                                          {"b_to_helper", std::stoull((*w)[8].str())}});
                if (last[0] == expected && last[1] == expected && last[2] == 0 && last[3] == 0) {
                    record_report();
                    return;
                }
            }
            if (Clock::now() >= deadline) {
                if (!received)
                    throw PlanFailed(who + ": helper0 did not report its forced placement; see " + helper->log.string());
                // A report received earlier remains valid even if the last poll precedes
                // the helper's next SIGUSR1 response. Never relabel it as missing.
                record_report();
                throw PlanFailed(who + ": forced placement incomplete: committed " + std::to_string(last[1]) +
                                 " of " + std::to_string(expected) + " (attempted " + std::to_string(last[0]) +
                                 ", aborted " + std::to_string(last[2]) + ", in flight " +
                                 std::to_string(last[3]) + "); see " + helper->log.string());
            }
            if (!s_.quality)
                std::this_thread::sleep_for(timing_.poll); // the stop is already requested: service() would not wait
            else if (!service(timing_.poll))
                throw Stop{};
        }
    }

    void score_quality(const QualityScore& score) {
        validate_quality_paths(score);
        write_owner_map();
        event(score.record() ? "recording" : "scoring",
              {{"reference", score.reference.string()}, {"output", score.output.string()}});
        const pid_t engine = start_engine(&score);
        const auto check_helpers = [&] {
            for (const auto& child : children_) {
                if (child.pid != engine && !running(child.pid))
                    throw PlanFailed("quality: " + child.role + " died during KL scoring");
            }
        };
        const auto status = wait_for_finite_engine(engine, Clock::now() + timing_.quality_timeout,
                                                   check_helpers, [&] { return service(timing_.poll); });
        if (!status) {
            if (stop_requested()) throw Stop{};
            throw PlanFailed("quality: KL scoring timed out");
        }
        check_helpers();
        if (!WIFEXITED(*status) || WEXITSTATUS(*status) != 0)
            throw PlanFailed(std::string("quality: KL ") + (score.record() ? "recording" : "scoring") +
                             " engine failed; see " + engine_log_.string());
        if (score.record()) {
            if (!fs::is_regular_file(score.reference / "kld.json"))
                throw PlanFailed("quality: KL recording did not produce the reference");
            event("quality_recorded", {{"reference", score.reference.string()}});
            return;
        }
        const fs::path rows = score.output.string() + ".rows";
        if (!fs::is_regular_file(score.output) || fs::file_size(score.output) > v2::kMaxDocumentBytes ||
            !fs::is_regular_file(rows))
            throw PlanFailed("quality: KL scoring did not produce the report and row sidecar");
        const Json report = Json::parse(read_file(score.output), nullptr, false);
        const auto positions = report.is_object() && report.contains("all") && report["all"].is_object()
            ? report["all"].value("positions", int64_t{0}) : 0;
        if (positions <= 0 || uint64_t(positions) > UINT64_MAX / 16 ||
            fs::file_size(rows) != uint64_t(positions) * 16)
            throw PlanFailed("quality: KL scoring row sidecar differs from reported positions");
        if (plan_.forced_transactions != 0)
            verify_forced_placement();
        event("quality_completed", {{"positions", positions}, {"output", score.output.string()}});
    }

    pid_t start_engine(const QualityScore* quality = nullptr) {
        const fs::path log = s_.run_dir / ("engine-" + stamp() + ".log");
        engine_log_ = log;
        // The strict reader accepts this ephemeral flag only for a serving
        // engine with manifest-declared heat. Measuring engines, standalone
        // engines and helpers never receive it; no ambient environment read.
        std::vector<std::string> argv = plan_.argv;
        const auto manifest = plan_.admitted_manifest();
        const auto& native_launch = plan_.native_launch;
        if (!native_launch || !plan_.pinned_manifest || !plan_.config || !plan_.admission || !manifest)
            throw PlanFailed("native serving: missing admitted launch inputs, sealed manifest or sealed YAML");
        const auto native = v2::native_config_view(manifest.value());
        if (!native || argv.empty() || !fs::path(argv.front()).is_absolute() ||
            argv != std::vector<std::string>{argv.front(), "--config", plan_.config->path().string(),
                                             "--bc-admission-fd", std::to_string(plan_.admission->descriptor())})
            throw PlanFailed("native serving: launch does not match the admitted native YAML and admission");
        native_launch->root.require_matches(native->identity.resolution_root);
        note_engine_cards(manifest.value().spec.processes.engine.device.gpus);
        EngineInputs inputs{plan_.config, plan_.admission};
        if (!quality && !keep_file_.empty()) {
            auto admission = engine_admission_from_manifest(manifest.value(), false);
            if (!admission) throw PlanFailed(v2::render_human("native engine admission", admission.error()));
            admission.value().prefix_cache_save = keep_file_.string();
            if (!s_.keep_cache_file.empty()) {
                struct stat dir{}, mount{};
                const auto folder = s_.keep_cache_file.parent_path();
                if (!::stat("/dev/shm", &mount) && !::stat(folder.c_str(), &dir) && dir.st_dev == mount.st_dev)
                    admission.value().save_shm_reserve = keep::mailbox_reserve(folder, mailbox_bytes_);
            }
            admission.value().save_ram = s_.keep_cache_file.string();
            admission.value().save_disk = s_.keep_cache_disk_file.string();
            save_status_ = fs::absolute(s_.run_dir / "cache-save.status");
            std::error_code error;
            fs::remove(save_status_, error);
            const int fd = ::open(save_status_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (fd < 0) throw PlanFailed("cannot create cache save status file");
            ::close(fd);
            admission.value().save_progress = save_status_.string();
            kept_admission_ = std::make_shared<PinnedManifest>(engine_admission_to_json(admission.value()).dump());
            inputs.admission = kept_admission_;
            argv = engine_argv(argv.front(), inputs);
        }
        if (quality) {
            // A KL run: the same engine and YAML, its own admission naming the run's files.
            EngineAdmission::Quality run;
            run.record = quality->record();
            run.reference = quality->reference.string();
            run.corpus = quality->corpus.string();
            run.output = quality->output.string();
            quality_inputs_.emplace(engine_inputs(manifest.value(), false, std::move(run)));
            inputs = *quality_inputs_;
            argv = engine_argv(argv.front(), inputs);
        } else if (manifest && manifest.value().spec.handoff &&
                   manifest.value().spec.handoff->telemetry.histogram_file) {
            plan_.heat_session_nonce = heat_launch_nonce();
            argv.push_back("--bc-heat-launch-nonce");
            argv.push_back(plan_.heat_session_nonce);
        }
        if (s_.step_phase_trace && !quality) {
            const fs::path trace_dir = s_.run_dir / "step-phases";
            std::error_code error;
            if (!fs::create_directory(trace_dir, error) &&
                (error || !fs::is_directory(trace_dir) || fs::is_symlink(fs::symlink_status(trace_dir))))
                throw PlanFailed("step-phase trace: cannot create safe run-directory output");
            argv.insert(argv.end(), {"--bc-step-phase-dir", trace_dir.string()});
        }
        // The typed env bindings of the admission (RADIANCE_TUNE, RADIANCE_LOG, RADIANCE_DUMP_BUF...) are in the engine's
        // environment at exec: radiance reads some of them in static initialisers, before the engine applies the
        // admission itself. They come from the admitted manifest's typed fields only; the inherited RADIANCE_* stay stripped.
        Env engine_env = native_launch->environment;
        const auto typed = engine_admission_from_manifest(manifest.value(), false);
        if (!typed) throw PlanFailed(v2::render_human("native engine admission", typed.error()));
        for (const auto& [name, value] : typed.value().env) engine_env[name] = value;
        for (const auto& [name, value] : plan_.runner_visibility) engine_env[name] = value;
        if (s_.dispatch_stamps && !quality) {
            engine_env["RADIANCE_AQL_STAMP"] = std::to_string(s_.dispatch_stamps);
            engine_env["RADIANCE_AQL_STAMP_OUT"] = (s_.run_dir / "dispatch-stamps.csv").string();
        }
        plan_.engine_launched_at = std::chrono::system_clock::now();
        return spawn(
            argv, engine_env, log,
            [&](pid_t pid) { track("engine", pid, log, &argv); },
            inputs.config->descriptor(), native_launch->root.descriptor(), {inputs.admission->descriptor()});
    }

    bool engine_refused_room_ = false;
    // A configuration refusal exits 2; only the plan check's own plan_mismatch means the stored measurement is wrong.
    static constexpr int kEngineConfigRefusalExit = 2;
    bool engine_config_refused_ = false;
    std::string refused_stored_plan_; // what the engine's plan check named; "" = no such refusal
    std::string room_refusal_;        // the owner's own host-memory check before exec; "" = it passed
    std::vector<std::string> limit_warnings_;   // stated time limits that were raised, once per key

    // The line after the engine's plan-mismatch refusal in the engine log (the field and what differed), else "". The
    // engine prints the typed code ("radiance: config: BC_CFG_PLAN_MISMATCH (RAD_E_SCHEMA, -9)"); the older lower-case
    // name is still accepted.
    static std::string plan_mismatch_in(const fs::path& log) {
        std::ifstream in(log);
        for (std::string line; std::getline(in, line);)
            if (line.rfind("radiance: config: BC_CFG_PLAN_MISMATCH", 0) == 0 ||
                line.rfind("radiance: config: plan_mismatch", 0) == 0) {
                std::string what;
                std::getline(in, what);
                const size_t at = what.find_first_not_of(' ');
                return at == std::string::npos ? line : what.substr(at);
            }
        return {};
    }

    // What the engine's room refusal named (BC_SERVING_ADMISSION_REFUSAL={...} in its log): host RAM, pinned memory or
    // a card. Without that line only the log can say.
    static std::string engine_room_refusal_in(const fs::path& log) {
        constexpr std::string_view mark = "BC_SERVING_ADMISSION_REFUSAL=";
        std::ifstream in(log);
        for (std::string line; std::getline(in, line);) {
            if (line.rfind(mark, 0) != 0) continue;
            const Json r = Json::parse(line.substr(mark.size()), nullptr, false);
            if (!r.is_object()) break;
            try {
                std::string what = "the engine found too little " + r.at("resource").get<std::string>();
                if (r.contains("device_bdf") && r.at("device_bdf").is_string())
                    what += " on " + r.at("device_bdf").get<std::string>();
                return what + ": needed " + std::to_string(r.at("required_bytes").get<int64_t>()) + " bytes, available " +
                       std::to_string(r.at("available_bytes").get<int64_t>()) + " bytes";
            } catch (const Json::exception&) {
                break;
            }
        }
        return "the engine refused its memory plan; see " + log.string();
    }

    // The engine's own line for a port it could not listen on ("server: cannot bind HOST:PORT"), else "".
    static std::string bind_refusal_in(const fs::path& log) {
        std::ifstream in(log);
        for (std::string line; std::getline(in, line);)
            if (const size_t at = line.find("server: cannot bind "); at != std::string::npos) return line.substr(at);
        return {};
    }

    static std::string child_line(const Child& c, int st) {
        const std::string how = WIFEXITED(st)     ? "exit " + std::to_string(WEXITSTATUS(st))
                                : WIFSIGNALED(st) ? "signal " + std::to_string(WTERMSIG(st))
                                                  : "gone";
        return c.role + " (pid " + std::to_string(c.pid) + ", " + how + ", log " + c.log.string() + ")";
    }

    // What the mailbox says about a stopped engine (RUM31): the helper helper_fault names (-1: none) and a refused
    // request. Nothing when it cannot be read. The helpers live until the teardown, and so does the segment.
    struct Mailbox {
        int named = -1;
        std::optional<Refused> refused;
    };
    Mailbox read_mailbox() const {
        namespace shm = r3::moe_shm;
        Mailbox said;
        if (handoff_shm_.empty()) return said;
        const int fd = ::shm_open(handoff_shm_.c_str(), O_RDONLY | O_CLOEXEC, 0);
        if (fd < 0) return said;
        struct stat info{};
        const size_t bytes = ::fstat(fd, &info) == 0 && info.st_size >= off_t(sizeof(shm::Header)) ? size_t(info.st_size) : 0;
        void* map = bytes ? ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        ::close(fd);
        if (map == MAP_FAILED) return said;
        auto* h = static_cast<shm::Header*>(map);
        if (h->magic == shm::kMagic && h->version == shm::kVersion) {
            const uint32_t cause = __atomic_load_n(&h->helper_fault, __ATOMIC_ACQUIRE);
            if (cause >= shm::fault_by_helper(0)) said.named = int(cause - shm::fault_by_helper(0));
            // Requests are read through the header's own offsets, so the whole layout must validate first.
            if (!shm::valid_self(h, bytes))
                std::cerr << "bc-serve: mailbox diagnostics unavailable: its layout does not validate\n";
            else if (shm::RefusedRequest refused{}; shm::refused_request(map, &refused))
                said.refused = Refused{refused.helper, refused.status};
        }
        ::munmap(map, bytes);
        return said;
    }

    // The helper inside the engine that the mailbox names, with its card.
    std::optional<std::string> failed_runner(const Mailbox& said) const {
        if (said.named < 0 || size_t(said.named) >= plan_.runner_cards.size()) return std::nullopt;
        return runner_text(said.named, plan_.runner_cards[size_t(said.named)]);
    }

    // While serving: once a child has exited, give the others a second to follow, then say which one is the cause. The
    // front reads it from the record as soon as the engine's connection drops, so it is written before the teardown.
    std::optional<std::string> served_child_gone() {
        std::vector<ChildExit> exits;
        std::vector<std::string> lines;
        std::vector<pid_t> seen;
        const auto collect = [&] {
            for (const auto& c : children_) {
                int st = 0;
                if (std::find(seen.begin(), seen.end(), c.pid) != seen.end() || running(c.pid, &st)) continue;
                seen.push_back(c.pid);
                exits.push_back({c.role, st});
                lines.push_back(child_line(c, st));
            }
        };
        collect();
        if (exits.empty()) return std::nullopt;
        for (const auto until = Clock::now() + 1s; exits.size() < children_.size() && Clock::now() < until; collect())
            std::this_thread::sleep_for(10ms);
        const Mailbox said = read_mailbox();
        const Refused* refused = said.refused ? &*said.refused : nullptr;
        const size_t at = exit_cause(exits, said.named);
        const auto runner = failed_runner(said);
        const std::string cause = runner ? *runner : cause_text(exits, said.named, refused);
        if (runner || (refused && blamed_helper(exits, said.named) == exits.size()))
            std::cerr << "bc-serve: " << cause << '\n';
        // An event without a state of its own: the session is still "running" until the teardown says otherwise.
        record_["events"].push_back({{"at", utc_now()}, {"kind", "child_gone"}, {"cause", cause}});
        save();
        return lines[at];
    }

    std::optional<std::string> exited_child() {
        for (const auto& c : children_) {
            int st = 0;
            if (!running(c.pid, &st)) {
                if (c.role == "engine" && WIFEXITED(st) && WEXITSTATUS(st) == kEngineRoomRefusalExit)
                    engine_refused_room_ = true;
                if (c.role == "engine" && WIFEXITED(st) && WEXITSTATUS(st) == kEngineConfigRefusalExit)
                    engine_config_refused_ = true;
                return child_line(c, st);
            }
        }
        return std::nullopt;
    }

    [[noreturn]] void child_gone_in_health_gate(const std::string& gone) {
        if (engine_refused_room_)
            throw PlanFailed("the engine refused its host memory plan before loading weights (a resource refusal: memory "
                             "changed since the owner admitted the plan; the engine log names needed, available and "
                             "shortfall; the stored measurement is kept): a child exited during health gate: " + gone);
        const auto runner = failed_runner(read_mailbox());
        throw std::runtime_error("a child exited during health gate: " + (runner ? *runner + "; " : std::string()) + gone);
    }

    bool wait_health() {
        const auto deadline = Clock::now() + timing_.health_timeout;
        while (Clock::now() < deadline) {
            if (const auto gone = exited_child())
                child_gone_in_health_gate(*gone);
            if (const auto reply =
                    http(plan_.port, "GET", "/health", "", std::min(timing_.health_interval, 5000ms)))
                if (reply->status >= 200 && reply->status <= 299) {
                    if (const auto gone = exited_child())
                        child_gone_in_health_gate(*gone);
                    return true;
                }
            if (!service(timing_.health_interval))
                return false;
        }
        throw std::runtime_error("the engine did not answer /health within " +
                                 std::to_string(timing_.health_timeout.count() / 1000) + " s; log " +
                                 children_.back().log.string());
    }
};

} // namespace

int serve(const Session& session) {
    Owner owner(session);
    return owner.run();
}

HeldControl::~HeldControl() {
    if (listen >= 0) {
        ::close(listen);
        std::error_code ignored;
        fs::remove(socket, ignored);
    }
    if (lock >= 0)
        ::close(lock);
}

int serve_measuring_again(const Callback<Session()>& make) {
    HeldControl held;   // the run directory's lock and control socket, kept from the first attempt to the second
    {
        Session first = make.require("session.make");
        first.held_control = &held;
        const int code = serve(first);
        if (code != kMeasureAgain) return code;
    }   // its power transaction and lock are gone before the next ones are made
    Session second = make.require("session.make");
    second.may_measure_again = {};
    second.held_control = &held;
    return serve(second);
}

std::optional<Json> read_record(const fs::path& run_dir) {
    const fs::path path = run_dir / "session.json";
    if (!fs::exists(path))
        return std::nullopt;
    const Json j = Json::parse(read_file(path), nullptr, false);
    if (j.is_discarded())
        return std::nullopt;
    return j;
}

std::optional<Json> control(const fs::path& run_dir, const std::string& command,
                            std::chrono::milliseconds timeout) {
    std::optional<SocketAddress> addr;
    try {
        addr.emplace(run_dir);
    } catch (const std::exception&) {
        return std::nullopt;
    }
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0)
        return std::nullopt;
    struct Closer {
        int fd;
        ~Closer() {
            ::close(fd);
        }
    } closer{fd};
    if (::connect(fd, addr->get(), sizeof addr->addr) != 0)
        return std::nullopt;
    if (!write_all(fd, command + "\n"))
        return std::nullopt;
    const std::string reply = read_until(fd, Clock::now() + timeout, true);
    const Json j = Json::parse(reply.substr(0, reply.find('\n')), nullptr, false);
    if (j.is_discarded())
        return std::nullopt;
    return j;
}

int start_detached(const std::vector<std::string>& self_argv, const fs::path& run_dir,
                   std::chrono::milliseconds timeout) {
    fs::create_directories(run_dir);
    Env env;
    for (char** e = environ; e && *e; ++e) {
        const std::string kv(*e);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos)
            env[kv.substr(0, eq)] = kv.substr(eq + 1);
    }
    const pid_t pid = spawn(self_argv, env, run_dir / "owner.log");
    // `timeout` holds until the owner states its own wait: the sum of the phases it has entered, or the stated total.
    const auto began = Clock::now();
    auto deadline = began + timeout;
    while (Clock::now() < deadline) {
        int st = 0;
        const bool alive = running(pid, &st);
        if (const auto r = read_record(run_dir); r && r->value("owner_pid", 0) == pid) {
            if (r->contains("start_wait_s")) {
                timeout = std::chrono::seconds(r->at("start_wait_s").get<int64_t>());
                deadline = began + timeout;
            }
            const std::string state = r->value("state", "");
            if (state == "running" && alive && [&] {
                    const auto answer = control(run_dir, "status", 2s);
                    return answer && answer->value("owner_pid", 0) == pid &&
                           answer->value("state", "") == "running";
                }()) {
                if (r->contains("effective")) std::cout << effective::summary(r->at("effective"));
                std::cout << "running: owner pid " << pid << ", port " << r->value("port", 0) << ", manifest "
                          << r->value("manifest", "") << "\n";
                for (const auto& line : r->value("kv_capacity", Json::array()))
                    std::cout << line.get<std::string>() << '\n';
                return 0;
            }
            if (state == "failed" || state == "stopped" || state == "exit_unverified") {
                std::cerr << "bc-serve start: the session " << state << ":\n";
                for (const auto& e : r->value("errors", Json::array()))
                    std::cerr << "  " << e.get<std::string>() << '\n';
                std::cerr << "owner log " << (run_dir / "owner.log").string() << '\n';
                return 1;
            }
        }
        if (!alive) {
            std::cerr << "bc-serve start: the session owner exited ("
                      << (WIFEXITED(st) ? "exit " + std::to_string(WEXITSTATUS(st)) : std::string("signal"))
                      << "); see " << (run_dir / "owner.log").string() << '\n';
            return WIFEXITED(st) && WEXITSTATUS(st) == 98 ? 98 : 1;
        }
        std::this_thread::sleep_for(200ms);
    }
    std::cerr << "bc-serve start: the session is not running after " << timeout.count() / 1000
              << " s; it goes on in the background (owner pid " << pid
              << "): `bc-serve status` or `bc-serve stop`\n";
    return 1;
}

/* --- the engine-only plan step
 * --------------------------------------------------------------------------------------- */

namespace {

ManifestRun run_planning_child(const std::vector<std::string>& argv, const Env& env, const Hooks& hooks,
                               ChildKind kind, const std::string& role, int inherited_input_fd = -1,
                               int working_directory_fd = -1,
                               size_t max_output_bytes = v2::kMaxDocumentBytes,
                               const std::vector<int>& extra_inherited_fds = {}) {
    if (argv.empty() || argv.front().empty())
        throw std::runtime_error("planning child: empty command");
    if ((inherited_input_fd >= 0 && inherited_input_fd < 3) || std::any_of(extra_inherited_fds.begin(), extra_inherited_fds.end(), [](int fd) { return fd >= 0 && fd < 3; }) ||
        (working_directory_fd >= 0 && working_directory_fd < 3))
        throw std::runtime_error("planning child: inherited descriptors must be greater than 2");
    const Wait& wait = hooks.wait;
    const fs::path dir = fs::temp_directory_path();
    const std::string tag = stamp() + "-" + std::to_string(Clock::now().time_since_epoch().count());
    const fs::path out = dir / ("bc-serve-" + tag + ".out"), err = dir / ("bc-serve-" + tag + ".err");
    // stdout and stderr apart: spawn sends both to one log, so run through a shell-free split with two logs
    const pid_t pid = [&] {
        int o = ::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        int e = ::open(err.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (o < 0 || e < 0)
            throw std::runtime_error("cannot create bc-serve output files in " + dir.string());
        std::vector<std::string> envs;
        for (const auto& [k, v] : env) {
            std::string value = k;
            value += '=';
            value += v;
            envs.push_back(std::move(value));
        }
        std::vector<char*> cargv, cenv;
        for (const auto& a : argv)
            cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        for (const auto& s : envs)
            cenv.push_back(const_cast<char*>(s.c_str()));
        cenv.push_back(nullptr);
        Gate gate;
        const pid_t p = ::fork();
        if (p == 0) {
            ::setpgid(0, 0); // its own group: stop_child signals the group
            for (int s : {SIGINT, SIGTERM, SIGHUP, SIGPIPE})
                if (::signal(s, SIG_DFL) == SIG_ERR)
                    ::_exit(126);
            const int in = ::open("/dev/null", O_RDONLY);
            if (in >= 0 && ::dup2(in, STDIN_FILENO) < 0)
                ::_exit(126);
            if (::dup2(o, STDOUT_FILENO) < 0 || ::dup2(e, STDERR_FILENO) < 0)
                ::_exit(126);
            cloexec_above_stderr();
            if (!gate.wait_in_child())
                ::_exit(126); // never recorded: run nothing
            if (working_directory_fd >= 0 && ::fchdir(working_directory_fd) != 0)
                ::_exit(126);
            std::vector<int> inherit = extra_inherited_fds;
            inherit.push_back(inherited_input_fd);
            for (const int inherited : inherit) {
                if (inherited < 0) continue;
                const int flags = ::fcntl(inherited, F_GETFD);
                if (flags < 0 || ::fcntl(inherited, F_SETFD, flags & ~FD_CLOEXEC) != 0)
                    ::_exit(126);
            }
            ::execve(cargv[0], cargv.data(), cenv.data());
            ::_exit(127);
        }
        ::close(o);
        ::close(e);
        if (p < 0)
            throw std::runtime_error("fork: " + errno_text());
        ::setpgid(p, p); // in both, so the group exists before any stop signals it
        // registered with the owner before it runs (waited for through the owner, whose control socket stays
        // answered): a writer whose exit is not verified here stays the owner's to stop, and the session is
        // never reported stopped while it lives
        record_then_release(gate, p, [&](pid_t q) {
            if (hooks.started)
                hooks.started.require("session.hooks.started", kind, role, q, out);
        });
        return p;
    }();
    bool end_notified = false;
    auto notify_ended = [&] {
        if (hooks.ended && !end_notified) {
            end_notified = true; // an exception must not trigger a duplicate notification
            hooks.ended.require("session.hooks.ended", pid);
        }
    };
    auto finish = [&](bool exited) {
        std::error_code ec;
        fs::remove(out, ec);
        fs::remove(err, ec);
        if (!exited)
            throw std::runtime_error(role == "manifest writer"
                                         ? "plan: the manifest writer (pid " + std::to_string(pid) +
                                               ") is still alive after SIGKILL"
                                         : "plan: " + role + " (pid " + std::to_string(pid) +
                                               ") is still alive after SIGKILL");
        notify_ended();
    };
    int st = 0;
    try {
        while (running(pid, &st)) {
            if (wait && !wait.require("session.hooks.wait", 100ms)) {
                finish(stop_child(pid, SIGTERM, 10s));
                throw PlanStopped(role == "manifest writer" ? "plan: stopped while bc-serve wrote a manifest"
                                                             : "plan: stopped while " + role + " was running");
            }
            if (!wait)
                std::this_thread::sleep_for(20ms);
        }
    } catch (...) {
        // Includes the typed failure of an injected wait or exit notification.
        // Reap first; never let notification errors prevent child cleanup.
        const auto original = std::current_exception();
        if (stop_child(pid, SIGTERM, 10s)) {
            try {
                notify_ended();
            } catch (const std::exception& secondary) {
                std::cerr << role << ": secondary exit notification failed after reap: "
                          << secondary.what() << '\n';
            }
        }
        std::rethrow_exception(original);
    }
    if (!stop_child(pid, SIGKILL, 10s))
        finish(false); // all descendants verified gone
    notify_ended();
    ManifestRun r;
    r.exit = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
    std::error_code output_error, stderr_error;
    const uintmax_t output_size = fs::file_size(out, output_error);
    const uintmax_t error_size = fs::file_size(err, stderr_error);
    if (output_error || stderr_error || output_size > max_output_bytes || error_size > max_output_bytes) {
        std::error_code ignored;
        fs::remove(out, ignored);
        fs::remove(err, ignored);
        throw PlanFailed("plan: " + role + " output exceeds the bounded capture limit");
    }
    r.out = read_file(out);
    r.err = read_file(err);
    std::error_code ec;
    fs::remove(out, ec);
    fs::remove(err, ec);
    return r;
}

} // namespace

ManifestRun run_to_completion(const std::vector<std::string>& argv, const Env& env, const Hooks& hooks) {
    return run_planning_child(argv, env, hooks, ChildKind::native_config_inspector, "native config inspector");
}

v2::S10PowerProfile selected_power_rules(const v2::PowerProfiles& loaded, const std::string& name) {
    const auto found = loaded.find(name);
    if (found == loaded.end()) {
        std::string known;
        for (const auto& [other, ignored] : loaded)
            known += (known.empty() ? "" : ", ") + other;
        throw PlanFailed("native config admission: power profile " + name +
                         " (x-bigcherry.power.profile, \"default\" when absent) is not in the power profile file; it has: " +
                         known);
    }
    return found->second;
}

static void log_power_profile(const NativeConfigInspection& inspected) {
    std::cerr << "bc-serve: power profile "
              << describe_power_profile(selected_power_rules(inspected.power_profiles, inspected.x_bigcherry.power_profile()))
              << '\n';
}

static void announce_limits(const NativeConfigInspection& inspected, const Hooks& hooks) {
    std::cerr << describe_limits(inspected.x_bigcherry.limits);
    if (hooks.limits)
        require_callback(hooks.limits.invoke("session.hooks.limits", inspected.x_bigcherry.limits), "hooks.limits");
}

// What of the selected profile a stored manifest's bytes reflect: a change re-seals the stored measurement.
static std::string power_selection_inputs(const NativeConfigInspection& inspected) {
    const std::string name = inspected.x_bigcherry.power_profile();
    const auto profile = selected_power_rules(inspected.power_profiles, name);
    const auto settings = [](const v2::PowerSettings& s) {
        Json out = Json::object();
        for (const auto& [key, value] : {std::pair<const char*, std::optional<int64_t>>{"sclk_max_mhz", s.sclk_max_mhz},
                                         {"sclk_offset_mhz", s.sclk_offset_mhz}, {"vddgfx_offset_mv", s.vddgfx_offset_mv},
                                         {"mclk_max_mhz", s.mclk_max_mhz}, {"power_cap_w", s.power_cap_w}})
            if (value) out[key] = *value;
        return out;
    };
    Json rules = Json::array(), site = Json::object();
    for (const auto& rule : profile.rules)
        rules.push_back({{"role", rule.role}, {"arch", rule.arch}, {"settings", settings(rule.settings)}});
    for (const auto& [bdf, patch] : inspected.power_site)
        site[bdf] = settings({patch.vddgfx_offset_mv, patch.sclk_max_mhz, patch.mclk_max_mhz, patch.sclk_offset_mhz,
                              patch.power_cap_w});
    return Json{{"profile", name}, {"apply", profile.apply_by_default}, {"rules", rules}, {"site", site}}.dump();
}

namespace {
std::string tail_text(const std::string& s, size_t n = 2000);
}

static NativeConfigInspection parse_native_config_report(const Json& doc,
                                                          const NativeConfigSnapshot& snapshot);

NativeConfigInspection inspect_native_config(const fs::path& engine, const NativeConfigSnapshot& snapshot,
                                             const Env& complete_environment, const Hooks& hooks,
                                             int resolution_root_fd) {
    const fs::path absolute_engine = fs::absolute(engine).lexically_normal();
    if (::access(absolute_engine.c_str(), X_OK) != 0)
        throw PlanFailed("native config inspector: matched engine is not executable: " + absolute_engine.string());

    // The child gets the authored YAML bytes themselves; the root travels as its working directory.
    auto input = std::make_shared<PinnedManifest>(snapshot.yaml_utf8());
    std::optional<NativeExecutionRoot> owned_root;
    if (resolution_root_fd < 0) {
        owned_root.emplace(snapshot.resolution_root());
        resolution_root_fd = owned_root->descriptor();
    }
    NativeExecutionRoot::require_descriptor_matches(resolution_root_fd, snapshot.resolution_root());

    // The power profile file (profiles and per-card devices) goes to the same engine call on a second sealed descriptor:
    // the engine's YAML parser converts it and its JSON comes back inside the report.
    const auto inspect = [&](const std::string& profiles_yaml) -> Json {
        auto profiles = std::make_shared<PinnedManifest>(profiles_yaml);
        std::vector<std::string> argv = {absolute_engine.string(), "--bc-inspect-native-config",
                                         std::to_string(input->descriptor()), "--bc-profile-fd",
                                         std::to_string(profiles->descriptor())};
        std::vector<int> extra = {profiles->descriptor()};
        if (::lseek(input->descriptor(), 0, SEEK_SET) < 0)
            throw PlanFailed("native config inspector: cannot rewind the admitted YAML: " + errno_text());
        const ManifestRun result = run_planning_child(argv, complete_environment, hooks,
                                                      ChildKind::native_config_inspector, "native config inspector",
                                                      input->descriptor(), resolution_root_fd, v2::kMaxDocumentBytes, extra);
        NativeExecutionRoot::require_descriptor_matches(resolution_root_fd, snapshot.resolution_root());
        if (result.exit != 0)
            throw PlanFailed("native config inspector: matched Radiance rejected the admitted YAML snapshot: " +
                             tail_text(result.err));
        const auto report = v2::parse_native_inspector_json(result.out, "native config inspector report");
        if (!report || !report.value().is_object())
            throw PlanFailed("native config inspector: report failed strict protocol or snapshot identity validation");
        return report.value();
    };
    const std::string profiles_yaml =
        load_power_profiles(hooks.power_profiles_file, hooks.power_profiles_writable);
    Json report = inspect(profiles_yaml);
    if (report.contains("engine") && report.at("engine").is_object() && report.at("engine").contains("power_profiles"))
        report["engine"]["power_profiles"] = with_default_power_profile(
            hooks.power_profiles_file, hooks.power_profiles_writable, profiles_yaml,
            report.at("engine").at("power_profiles"),
            [&](const std::string& edited) { return inspect(edited).at("engine").at("power_profiles"); });
    return parse_native_config_report(report, snapshot);
}

static NativeConfigInspection parse_native_config_report(const Json& doc,
                                                         const NativeConfigSnapshot& snapshot) {
    const auto exact_keys = [](const Json& object, std::initializer_list<const char*> keys, const char* optional = nullptr,
                               const char* second = nullptr) {
        if (!object.is_object() || object.size() != keys.size() + (optional && object.contains(optional) ? 1 : 0) +
                                                   (second && object.contains(second) ? 1 : 0))
            return false;
        return std::all_of(keys.begin(), keys.end(), [&](const char* key) { return object.contains(key); });
    };
    const auto string_field = [](const Json& object, const char* key) {
        return object.contains(key) && object.at(key).is_string();
    };
    const auto nullable_string_field = [&](const Json& object, const char* key) {
        return object.contains(key) && (object.at(key).is_null() || object.at(key).is_string());
    };
    const auto integer_field = [](const Json& object, const char* key) {
        return object.contains(key) && object.at(key).is_number_integer();
    };
    if (exact_keys(doc, {"protocol", "snapshot", "engine"}) && string_field(doc, "protocol") &&
        doc.at("protocol") != "bigcherry.native-fleet-inspect/v4")
        throw PlanFailed("native config inspector: the engine reports protocol " + doc.at("protocol").get<std::string>() +
                         ", this bc-serve reads bigcherry.native-fleet-inspect/v4; use the engine of the matched build");
    if (!exact_keys(doc, {"protocol", "snapshot", "engine"}) || !string_field(doc, "protocol") ||
        !exact_keys(doc.value("snapshot", Json::object()), {"sha256", "resolution_root"}) ||
        !string_field(doc.at("snapshot"), "sha256") || doc.at("snapshot").at("sha256") != snapshot.sha256() ||
        !string_field(doc.at("snapshot"), "resolution_root") ||
        doc.at("snapshot").at("resolution_root") != snapshot.resolution_root() ||
        !doc.at("engine").is_object())
        throw PlanFailed("native config inspector: report failed strict protocol or snapshot identity validation");
    const Json& engine_report = doc.at("engine");
    const Json& listener = engine_report.value("listener", Json::object());
    if (!exact_keys(engine_report, {"abi_version", "model", "radiance_home", "kernels",
                                    "listener", "tp", "tp_wire", "cards", "rank_devices",
                                    "max_context", "max_sequences", "options", "tuning", "x_bigcherry", "power_profiles", "scheduler", "settings"}, "step_phase_trace") ||
        !integer_field(engine_report, "abi_version") || !string_field(engine_report, "model") ||
        !string_field(engine_report, "radiance_home") ||
        !engine_report.contains("kernels") || !engine_report.at("kernels").is_array() ||
        !integer_field(engine_report, "tp") ||
        !engine_report.contains("cards") || !engine_report.at("cards").is_array() ||
        !engine_report.contains("rank_devices") || !engine_report.at("rank_devices").is_array() ||
        !integer_field(engine_report, "max_context") || !integer_field(engine_report, "max_sequences") ||
        !exact_keys(listener, {"host", "port"}) || !string_field(listener, "host") ||
        !integer_field(listener, "port"))
        throw PlanFailed("native config inspector: report omitted typed engine admission fields");

    NativeConfigInspection out;
    if (engine_report.contains("step_phase_trace")) {
        if (!engine_report.at("step_phase_trace").is_boolean())
            throw PlanFailed("native config inspector: invalid step_phase_trace capability");
        out.step_phase_trace = engine_report.at("step_phase_trace").get<bool>();
    }
    const int64_t abi = engine_report.at("abi_version").get<int64_t>();
    const int64_t tp = engine_report.at("tp").get<int64_t>();
    const int64_t port = listener.at("port").get<int64_t>();
    const int64_t context = engine_report.at("max_context").get<int64_t>();
    const int64_t sequences = engine_report.at("max_sequences").get<int64_t>();
    if (abi != static_cast<int64_t>(RAD_ABI_VERSION))
        throw PlanFailed("native config inspector: report ABI differs from the matched engine");
    if (tp <= 0 || tp > std::numeric_limits<int>::max() || port <= 0 ||
        port > std::numeric_limits<uint16_t>::max() || context < 0 || context > UINT32_MAX ||
        sequences <= 0 || sequences > UINT32_MAX)
        throw PlanFailed("native config inspector: report contains out-of-range admission values");
    if (engine_report.at("model").get_ref<const std::string&>().empty() ||
        listener.at("host").get_ref<const std::string&>().empty())
        throw PlanFailed("native config inspector: report contains empty model or listener host");
    out.snapshot_sha256 = snapshot.sha256();
    out.resolution_root = snapshot.resolution_root();
    out.abi_version = static_cast<std::uint32_t>(abi);
    out.model = engine_report.at("model").get<std::string>();
    out.radiance_home = engine_report.at("radiance_home").get<std::string>();
    for (const Json& kernel : engine_report.at("kernels"))
        if (!kernel.is_string() || kernel.get_ref<const std::string&>().empty() ||
            kernel.get_ref<const std::string&>().find(',') != std::string::npos)
            throw PlanFailed("native config inspector: kernels must be individual nonempty names");
    out.settings.kernels = engine_report.at("kernels").get<std::vector<std::string>>();
    for (const Json& card : engine_report.at("cards")) {
        if (!card.is_number_integer())
            throw PlanFailed("native config inspector: cards must contain nonnegative integer ordinals");
        const int64_t ordinal = card.get<int64_t>();
        if (ordinal < 0 || ordinal > std::numeric_limits<int>::max())
            throw PlanFailed("native config inspector: card ordinal is out of range");
        out.cards.push_back(static_cast<int>(ordinal));
    }
    for (const Json& device : engine_report.at("rank_devices"))
        if (!device.is_string() || device.get_ref<const std::string&>().empty())
            throw PlanFailed("native config inspector: rank devices must contain nonempty strings");
    out.rank_devices = engine_report.at("rank_devices").get<std::vector<std::string>>();
    out.listener_host = listener.at("host").get<std::string>();
    out.tp = static_cast<int>(tp);
    if (!nullable_string_field(engine_report, "tp_wire"))
        throw PlanFailed("native config inspector: ill-typed tp_wire");
    if (!engine_report.at("options").is_object())
        throw PlanFailed("native config inspector: ill-typed options");
    for (const auto& [flag, values] : engine_report.at("options").items()) {
        // a flag as the engine writes it: two dashes, then lower-case words; the reader's own list is the only allowlist
        const bool well_formed = flag.size() > 2 && flag.compare(0, 2, "--") == 0 &&
            std::all_of(flag.begin() + 2, flag.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-'; }) &&
            flag.back() != '-' && flag[2] != '-';
        if (!well_formed || !values.is_array() || values.empty() ||
            !std::all_of(values.begin(), values.end(), [](const Json& v) { return v.is_string(); }))
            throw PlanFailed("native config inspector: ill-typed option " + flag);
        out.settings.options.emplace(flag, values.get<std::vector<std::string>>());
    }
    if (!engine_report.at("tp_wire").is_null()) out.tp_wire = engine_report.at("tp_wire").get<std::string>();
    try {
        out.x_bigcherry = decode_x_bigcherry(engine_report.at("x_bigcherry"));
    } catch (const std::invalid_argument& error) {
        throw PlanFailed(std::string("native config admission: ") + error.what());
    }
    {
        auto loaded = v2::decode_power_profiles(engine_report.at("power_profiles"));
        if (!loaded)
            throw PlanFailed(v2::render_human("native config admission", loaded.error()));
        out.power_profiles = std::move(loaded.value());
        // the selection must name a profile of the file
        (void)selected_power_rules(out.power_profiles, out.x_bigcherry.power_profile());
        auto site = v2::decode_power_devices(engine_report.at("power_profiles"));
        if (!site)
            throw PlanFailed(v2::render_human("native config admission", site.error()));
        out.power_site = std::move(site.value());
    }
    if (out.x_bigcherry.rank_count() != tp)
        throw PlanFailed("native config admission: x-bigcherry.ranks name " +
                         std::to_string(out.x_bigcherry.rank_count()) + " ranks, but the YAML's tp is " +
                         std::to_string(tp));
    auto& settings = out.settings;
    settings.port = static_cast<uint32_t>(port);
    // 0: the YAML states no max-model-len, so the engine's measuring start decides it (RSC42).
    settings.max_context = static_cast<uint32_t>(context);
    settings.max_sequences = static_cast<uint32_t>(sequences);
    {
        const Json& tuning = engine_report.at("tuning");
        if (!tuning.is_object() || tuning.size() != std::size(kNativeTuningFields))
            throw PlanFailed("native config inspector: report omitted the tuning settings");
        for (const auto& field : kNativeTuningFields) {
            if (!tuning.contains(field.name))
                throw PlanFailed(std::string("native config inspector: missing tuning ") + field.name);
            const auto& value = tuning.at(field.name);
            if (value.is_null()) continue;
            if (field.integer ? (!value.is_number_integer() || value < 0)
                              : (!value.is_string() || value.get_ref<const std::string&>().empty()))
                throw PlanFailed(std::string("native config inspector: ill-typed tuning ") + field.name);
            out.settings.tuning.emplace(field.name, value);
        }
    }
    const Json& runtime = engine_report.at("settings");
    if (!exact_keys(runtime, {"max_batched_tokens", "checkpoint_interval", "placement",
                              "ngram_placement", "kv_dtype", "speculative_tokens", "rope_scaling",
                              "prefix_resume", "prefix_cache", "profile_ops", "prefill_interleave"}, "kv_cache_method", "overlap_size"))
        throw PlanFailed("native config inspector: report omitted typed runtime settings");
    const auto bounded = [&](const char* field, uint32_t min, uint32_t max = UINT32_MAX) {
        const Json& value = runtime.at(field);
        if (!value.is_number_integer() || value < Json(min) || value > Json(max))
            throw PlanFailed(std::string("native config inspector: unrepresentable ") + field);
        return value.get<uint32_t>();
    };
    const auto text = [&](const char* field) {
        const auto& value = runtime.at(field);
        if (!value.is_string() || value.get_ref<const std::string&>().empty())
            throw PlanFailed(std::string("native config inspector: unrepresentable ") + field);
        return value.get<std::string>();
    };
    settings.max_batched_tokens = bounded("max_batched_tokens", 1);
    settings.checkpoint_interval = bounded("checkpoint_interval", 0);
    settings.placement = text("placement");
    settings.ngram_placement = text("ngram_placement");
    // Native "auto" is an authored *intent*: the engine's measuring start
    // resolves its real host/cgroup/pin budgets and publishes the chosen tier.
    // A final manifest must seal that measured tier, not this undecided intent.
    settings.kv_dtype = text("kv_dtype");
    // Native "auto" depth (-1) and model-defined RoPE ("") are valid native settings: the inspection reports them as
    // unset (no depth, empty scaling) and the native engine decides. Only the executed-manifest path, which has to
    // write a number and a scaling name, cannot carry them (serving.cpp); that refusal ends with the manifest.
    if (runtime.at("speculative_tokens") != -1) settings.speculative_tokens = bounded("speculative_tokens", 0, 64);
    if (runtime.at("rope_scaling") != "") settings.rope_scaling = text("rope_scaling");
    settings.prefix_resume = text("prefix_resume");
    if (runtime.contains("overlap_size")) settings.overlap_size = text("overlap_size");
    if (runtime.contains("kv_cache_method")) settings.kv_cache_method = text("kv_cache_method");
    if (!runtime.at("prefix_cache").is_boolean())
        throw PlanFailed("native config inspector: invalid prefix cache setting");
    settings.prefix_cache = runtime.at("prefix_cache").get<bool>();
    if (!runtime.at("profile_ops").is_boolean())
        throw PlanFailed("native config inspector: unrepresentable profile_ops");
    settings.profile_ops = runtime.at("profile_ops").get<bool>();
    if (!runtime.at("prefill_interleave").is_null())
        settings.prefill_interleave = bounded("prefill_interleave", 0);
    const Json& scheduler = engine_report.at("scheduler");
    if (!exact_keys(scheduler, {"interleave_authored", "interleave_steps", "interleave_share",
                                "preempt_wait_ms", "preempt_wait_authored"}))
        throw PlanFailed("native config inspector: incomplete scheduler projection");
    for (const char* key : {"interleave_authored", "preempt_wait_authored"})
        if (!scheduler.at(key).is_boolean())
            throw PlanFailed(std::string("native config inspector: invalid scheduler ") + key);
    const auto& wait_ms = scheduler.at("preempt_wait_ms");
    if (!wait_ms.is_number_integer() || wait_ms < 0 || wait_ms > std::numeric_limits<int64_t>::max())
        throw PlanFailed("native config inspector: invalid scheduler preempt_wait_ms");
    const auto& steps = scheduler.at("interleave_steps");
    const auto& share = scheduler.at("interleave_share");
    bool valid_share = share.is_null();
    if (steps == -1 && share.is_string()) {
        const auto& decimal = share.get_ref<const std::string&>();
        double value = 0;
        const auto parsed = std::from_chars(decimal.data(), decimal.data() + decimal.size(), value);
        valid_share = parsed.ec == std::errc{} && parsed.ptr == decimal.data() + decimal.size() &&
                      value > 0 && value <= 4;
    } else if (steps == -1) {
        valid_share = false;
    }
    if (!steps.is_number_integer() || steps < -1 || steps > 64 || !valid_share)
        throw PlanFailed("native config inspector: invalid scheduler interleave");
    const Json fixed = scheduler.at("interleave_authored") == true && steps >= 0 ? steps : Json(nullptr);
    if (fixed != runtime.at("prefill_interleave"))
        throw PlanFailed("native config inspector: inconsistent scheduler interleave projection");
    out.receipt = doc;
    return out;
}

static void reconcile_native_config(
    const NativeConfigInspection& report, const NativeConfigSnapshot& snapshot,
    const fs::path& selected_radiance_home, const fs::path& selected_model,
    const std::vector<std::string>& selected_engine_bdfs, int selected_tp) {
    fs::path reported_home(report.radiance_home);
    if (reported_home.is_relative())
        reported_home = snapshot.resolution_root() / reported_home;
    std::error_code home_error, selected_home_error;
    const fs::path resolved_home = fs::weakly_canonical(reported_home, home_error);
    const fs::path verified_home = fs::weakly_canonical(selected_radiance_home, selected_home_error);
    if (home_error || selected_home_error || resolved_home != verified_home)
        throw PlanFailed("native config admission: YAML runtime home differs from the verified matched build home");
    fs::path reported_model(report.model);
    if (reported_model.is_relative())
        reported_model = snapshot.resolution_root() / reported_model;
    std::error_code model_error, selected_model_error;
    const fs::path resolved_model = fs::weakly_canonical(reported_model, model_error);
    const fs::path verified_model = fs::weakly_canonical(selected_model, selected_model_error);
    if (model_error || selected_model_error || resolved_model != verified_model)
        throw PlanFailed("native config admission: YAML model differs from the selected local model");
    if (selected_tp <= 0 || report.tp != selected_tp)
        throw PlanFailed("native config admission: tensor parallelism differs from the selected local profile");
    if (!report.rank_devices.empty() && report.rank_devices != selected_engine_bdfs)
        throw PlanFailed("native config admission: explicit native rank-device order differs from the selected local BDF order");
    if (selected_engine_bdfs.size() != static_cast<size_t>(report.tp))
        throw PlanFailed("native config admission: selected TP and local BDF count differ");
    std::vector<int> expected_cards;
    expected_cards.reserve(selected_engine_bdfs.size());
    for (size_t i = 0; i < selected_engine_bdfs.size(); ++i)
        expected_cards.push_back(static_cast<int>(i));
    if (report.cards != expected_cards)
        throw PlanFailed("native config admission: YAML card ordinals differ from the local rank visibility order");
    if (report.listener_host != "127.0.0.1")
        throw PlanFailed("native config admission: only the loopback listener is supported by the managed owner");
    // The inspector accepts native "auto" depth and model-defined RoPE; the executed manifest writes a number and a
    // scaling name, so a start through it cannot carry them. This refusal ends with the manifest (RSC02).
    if (!report.settings.speculative_tokens)
        throw PlanFailed("native config admission: automatic speculative depth is not representable in the executed manifest; set num-speculative-tokens");
    if (report.settings.rope_scaling.empty())
        throw PlanFailed("native config admission: model-defined RoPE is not representable in the executed manifest; set rope-scaling");
}

static std::shared_ptr<const NativeEngineLaunch> prepare_native_launch(
    const fs::path& resolution_root, const fs::path& runtime_home, const Env& selected, Env overrides,
    const fs::path& sys_root);

InspectedConfig inspect_config_file(const fs::path& engine, const fs::path& yaml, const fs::path& radiance_home,
                                    const fs::path& model_root, const fs::path& sys_root, const Hooks& hooks) {
    return inspect_config_snapshot(engine, NativeConfigSnapshot::read(yaml, model_root), yaml.stem().string(), yaml,
                                   radiance_home, sys_root, hooks);
}

InspectedConfig inspect_config_snapshot(const fs::path& engine, const NativeConfigSnapshot& snapshot,
                                        const std::string& name, const fs::path& yaml_path,
                                        const fs::path& radiance_home, const fs::path& sys_root, const Hooks& hooks,
                                        const Env& runtime_overrides, NativeConfigInspection* report_out) {
    const fs::path home = fs::canonical(radiance_home);
    // Before the engine reads the file: a layout for a newer release normally holds an option or key this one does not
    // know, and the engine's refusal would hide the reason. parse_yaml refuses some YAML (anchors, merge keys); such a
    // file is checked after the inspector instead, from what the engine read.
    nlohmann::json need;
    bool read_early = false;
    try {
        const auto document = parse_yaml(snapshot.yaml_utf8(), yaml_path.string());
        if (document.is_object() && document.contains("x-bigcherry") && document.at("x-bigcherry").is_object())
            need = document.at("x-bigcherry").value("min-release", nlohmann::json());
        read_early = true;
    } catch (const std::runtime_error&) {
    }
    const auto check_release = [&](const std::optional<std::string>& minimum) {
        try {
            if (const std::string note = check_min_release(name, minimum, home); !note.empty())
                std::cerr << "bc-serve: " << note << std::endl;
        } catch (const std::runtime_error& error) {
            throw PlanFailed(error.what());
        }
    };
    if (need.is_string()) check_release(need.get<std::string>());
    const auto launch = prepare_native_launch(snapshot.resolution_root(), home,
                                              {{"ROCR_VISIBLE_DEVICES", "-1"}, {"HIP_VISIBLE_DEVICES", "-1"}},
                                              runtime_overrides, sys_root);
    launch->root.require_matches(snapshot.resolution_root());
    const NativeConfigInspection report =
        inspect_native_config(engine, snapshot, launch->environment, hooks, launch->root.descriptor());
    InspectedConfig out;
    out.name = name;
    out.yaml_path = yaml_path;
    out.radiance_home = home;
    out.sha256 = report.snapshot_sha256;
    out.model = report.model;
    out.tp_wire = report.tp_wire;
    out.x = report.x_bigcherry;
    if (!read_early) check_release(out.x.min_release);
    if (report_out)
        *report_out = report;
    return out;
}

fs::path derive_build_runtime_home(const fs::path& self, const fs::path& engine_binary) {
    std::error_code error;
    const fs::path engine = fs::weakly_canonical(engine_binary, error);
    if (error || engine.filename() != "radiance" || engine.parent_path().filename() != "bin")
        throw PlanFailed("serve: --engine-binary " + engine_binary.string() + " is not <build>/bin/radiance");
    const fs::path home = engine.parent_path().parent_path() / "radiance_home";
    if (!fs::is_directory(home))
        throw PlanFailed("serve: the engine's build has no radiance_home (" + home.string() + ")");
    const fs::path owner = fs::weakly_canonical(self, error);
    if (error || owner != fs::weakly_canonical(home / "bin" / "bc-serve", error))
        throw PlanFailed("serve: this bc-serve is not " + (home / "bin" / "bc-serve").string() +
                         ": run the bc-serve of the build whose engine serves (--engine-binary)");
    return home;
}

void attach_inspected_config(Options& options, const std::string& name, const fs::path& yaml, const fs::path& self,
                             const fs::path& engine_binary, const Hooks& hooks, const fs::path& resolution_root,
                             const Env& runtime_overrides, const NativeConfigSnapshot* sealed,
                             NativeConfigInspection* report) {
    if (options.inspected) return;
    fs::path file = yaml;
    if (file.empty()) file = config_yaml_for(name, options.configs);
    if (file.empty())
        throw PlanFailed("config " + name + ": no " + name + ".yaml in the config sources (--configs DIR, "
                         "BIGCHERRY_CONFIGS) and no --native-config");
    fs::path home;
    if (const auto layered = session_string(options, "engine", "radiance_home")) home = *layered;
    if (home.empty() && !engine_binary.empty()) home = derive_build_runtime_home(self, engine_binary);
    if (home.empty() && self.parent_path().filename() == "bin" &&
        self.parent_path().parent_path().filename() == "radiance_home")
        home = self.parent_path().parent_path();
    if (home.empty())
        throw PlanFailed("config " + name + ": the runtime home is unknown (missing radiance_home in this build)");
    const fs::path engine = engine_binary.empty() ? home.parent_path() / "bin" / "radiance" : engine_binary;
    // The YAML's relative paths resolve under the admission's resolution root, else the model root.
    const fs::path root = resolution_root.empty() ? options.model_root : resolution_root;
    if (root.empty())
        throw PlanFailed("config " + name + ": reading its YAML needs --model-root (its model paths resolve there)");
    // One read of the bytes serves both inspections when the caller sealed them already.
    options.inspected = sealed ? inspect_config_snapshot(engine, *sealed, name, file, home,
                                                         options.sys_root, hooks, runtime_overrides, report)
                               : inspect_config_snapshot(engine, NativeConfigSnapshot::read(file, root),
                                                         name, file, home, options.sys_root, hooks,
                                                         runtime_overrides, report);
    // The runtime home is the machine's fact the inspection used: the resolver takes it as its own setting.
    if (!session_string(options, "engine", "radiance_home"))
        options.decisions.emplace_back("engine.radiance_home", options.inspected->radiance_home.string());
}

NativeConfigInspection inspect_and_reconcile_native_config(
    const fs::path& engine, const NativeConfigSnapshot& snapshot, const fs::path& selected_radiance_home,
    const fs::path& selected_model, const Env& complete_environment,
    const std::vector<std::string>& selected_engine_bdfs, int selected_tp, const Hooks& hooks,
    int resolution_root_fd) {
    auto report = inspect_native_config(engine, snapshot, complete_environment, hooks, resolution_root_fd);
    reconcile_native_config(report, snapshot, selected_radiance_home, selected_model, selected_engine_bdfs, selected_tp);
    return report;
}

namespace {


std::string tail_text(const std::string& s, size_t n) {
    return s.size() > n ? s.substr(s.size() - n) : s;
}

// One BDF-to-role assignment, as established by the existing C++ resolver. No implicit device selection.
// Roles are ordered; the first helper creates the shared segment and later helpers attach.
struct HelperSelection {
    const Json& processes;
    const Json& facts;
};

// The helpers' typed settings come from the manifest the owner holds in memory (helper_settings, HIP-free), one sealed
// descriptor per helper; the helper never opens a manifest.
std::vector<HelperStart> helper_starts(HelperSelection selected, const fs::path& home,
                                       const fs::path& helper_binary, const v2::Manifest& manifest,
                                       bool measuring) {
    const Json& processes = selected.processes;
    const Json& facts = selected.facts;
    std::vector<HelperStart> starts;
    if (helpers_in_engine(manifest)) return starts;   // the engine starts them (runner_visibility)
    for (size_t i = 0; i < processes.size(); ++i) {
        const Json& worker = processes.at(i);
        const std::string bdf = worker.at("bdf");
        const Json* detected = nullptr;
        for (const Json& gpu : facts.at("gpus"))
            if (gpu.at("bdf") == bdf)
                detected = &gpu;
        if (detected == nullptr || detected->at("hip_ordinal") != worker.at("hip_ordinal") ||
            detected->at("arch") != worker.at("arch"))
            throw PlanFailed("helper" + std::to_string(i) +
                             ": BDF/ordinal/architecture changed since the resolver selected it");
        HelperStart h;
        h.role = "helper" + std::to_string(i);
        auto settings = helper_settings(manifest, h.role);
        if (!settings)
            throw PlanFailed(v2::render_human("helper settings", settings.error()));
        settings.value().measuring = measuring;
        h.settings = std::make_shared<PinnedManifest>(helper_settings_to_json(settings.value()).dump());
        h.argv = {helper_binary.string(), "--settings-fd", std::to_string(h.settings->descriptor()), "--role", h.role};
        h.runtime = {{"RADIANCE_HOME", home.string()},
                     {"ROCR_VISIBLE_DEVICES", std::to_string(worker.at("hip_ordinal").get<int>())},
                     {"HIP_VISIBLE_DEVICES", "0"}};
        starts.push_back(std::move(h));
    }
    return starts;
}

// ENG29: with the helpers inside the engine process it sees their cards too, after its ranks. HIP reads GPU_MAX_HW_QUEUES at
// its first call, and it counts per card, so the largest runner decides it, by the helper process's own rule.
Env runner_visibility(const HelperSelection& selected, const fs::path& home, const v2::Manifest& manifest) {
    if (!helpers_in_engine(manifest)) return {};
    std::vector<std::string> cards = manifest.spec.processes.engine.device.gpus;
    size_t queues = 0;
    for (size_t i = 0; i < selected.processes.size(); ++i) {
        cards.push_back(selected.processes.at(i).at("bdf").get<std::string>());
        const auto settings = helper_settings(manifest, "helper" + std::to_string(i));
        if (!settings) throw PlanFailed(v2::render_human("helper settings", settings.error()));
        const HelperSettings& s = settings.value();
        const auto lanes = r3::worker_footprint::lanes_for(
            r3::worker_footprint::small_classes(s.small_lanes, s.handoff.small_rows, s.handoff.max_rows), s.handoff.max_rows,
            s.helper.count, s.helper.index, s.helper.engine_ranks, s.helper.power_save);
        queues = std::max(queues, size_t(std::count(lanes.open.begin(), lanes.open.end(), true)) + 3);
    }
    Env out = engine_visibility(home, cards, selected.facts);
    out["GPU_MAX_HW_QUEUES"] = std::to_string(queues);
    return out;
}

// A plan-cache miss must measure with the same helpers holding their memory as in the real start.
// Each process is recorded before exec; an unverified exit remains on the owner's list.
void require_segment(const std::string& name) {
    if (name.empty())
        return; // engine-only/fake session
    const int raw = ::shm_open(name.c_str(), O_RDONLY | O_CLOEXEC, 0);
    if (raw < 0)
        throw PlanFailed("helpers reported ready but the shared segment " + name +
                         " is absent: " + errno_text());
    struct SharedDescriptor {
        int fd;
        ~SharedDescriptor() {
            ::close(fd);
        }
    };
    const SharedDescriptor segment{raw};
    struct stat st{};
    const bool valid = ::fstat(segment.fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
    if (!valid)
        throw PlanFailed("helpers reported ready but " + name + " is not a sized shared segment");
}

void launch_measure_helpers(const std::vector<HelperStart>& helpers, const fs::path& run_dir,
                            const Hooks& hooks, std::vector<pid_t>* pids, std::vector<fs::path>* logs) {
    for (const HelperStart& h : helpers) {
        const fs::path log = run_dir / (h.role + "-measuring-" + stamp() + ".log");
        logs->push_back(log);
        {
            std::ofstream fresh(log, std::ios::trunc);
            if (!fresh)
                throw PlanFailed("cannot create fresh helper measurement log " + log.string());
        }
        const pid_t pid = spawn(h.argv, child_environment(environ, h.runtime), log, [&](pid_t p) {
            if (hooks.started)
                require_callback(hooks.started.invoke("session.hooks.started", ChildKind::measuring_helper,
                                                      h.role + " measuring", p, log),
                                 "hooks.started");
        }, h.settings ? h.settings->descriptor() : -1);
        pids->push_back(pid);
        HelperReadinessReader readiness(log);
        const auto deadline = Clock::now() + hooks.measuring_helper_timeout;
        bool ready = false;
        while (Clock::now() < deadline) {
            for (const pid_t p : *pids)
                if (!running(p))
                    throw PlanFailed(h.role + ": measuring helper exited before the whole set was ready; log " +
                                     log.string());
            ready = readiness.ready();
            if (ready)
                break;
            if (hooks.wait) {
                if (!require_callback(hooks.wait.invoke("session.hooks.wait", 200ms), "hooks.wait"))
                    throw PlanStopped(h.role + ": measurement stopped during helper readiness");
            } else {
                std::this_thread::sleep_for(200ms);
            }
        }
        if (!ready || !running(pid))
            throw PlanFailed(h.role + ": measuring helper not ready/alive; see " + log.string());
    }
}

uint64_t helper_resident_mib(const std::vector<pid_t>& helpers) {
    uint64_t anon = 0, shared = 0;
    for (const pid_t pid : helpers) {
        if (!running(pid))
            throw PlanFailed("measuring helper exited before resident-memory sample");
        std::ifstream status("/proc/" + std::to_string(pid) + "/status");
        uint64_t a = 0, b = 0;
        bool have_a = false, have_b = false;
        for (std::string line; std::getline(status, line);) {
            std::istringstream words(line);
            std::string label;
            uint64_t n;
            if (words >> label >> n) {
                if (label == "RssAnon:") {
                    a = n;
                    have_a = true;
                }
                if (label == "RssShmem:") {
                    b = n;
                    have_b = true;
                }
            }
        }
        if (!have_a || !have_b)
            throw PlanFailed("cannot measure RssAnon/RssShmem of helper pid " + std::to_string(pid));
        anon += a;
        shared = std::max(shared, b);
    }
    return (anon + shared + 1023) / 1024; // kB -> MiB; shared segment counted once
}

void stop_measure_helpers(std::vector<pid_t>* helpers, const Hooks& hooks) {
    bool all_exited = true;
    std::optional<std::string> callback_failure;
    for (auto it = helpers->rbegin(); it != helpers->rend(); ++it) {
        // Continue reaping every group even if a notification hook fails.
        if (stop_child(*it, SIGINT, hooks.helper_stop_timeout)) {
            if (hooks.ended) {
                const auto result = hooks.ended.invoke("session.hooks.ended", *it);
                if (result && !callback_failure)
                    callback_failure = "hooks.ended: " + result->message;
            }
        } else {
            all_exited = false; // the owner still tracks an unverified group
        }
    }
    helpers->clear();
    if (!all_exited)
        throw PlanFailed("a measuring helper or descendant survived SIGKILL; not reporting stopped");
    if (callback_failure)
        throw PlanFailed(*callback_failure);
}

// A measuring start never transfers these process groups to a serving session.
class MeasuringHelpers {
  public:
    explicit MeasuringHelpers(const Hooks& hooks) : hooks_(hooks) {}
    MeasuringHelpers(const MeasuringHelpers&) = delete;
    MeasuringHelpers& operator=(const MeasuringHelpers&) = delete;
    ~MeasuringHelpers() noexcept {
        try {
            stop_measure_helpers(&pids, hooks_);
        } catch (...) { // NOLINT(bugprone-empty-catch)
            // An unverified group stays registered with the session owner.
        }
    }
    void stop() {
        stop_measure_helpers(&pids, hooks_);
    }
    std::vector<pid_t> pids;

  private:
    const Hooks& hooks_;
};

vram::Baseline measure_helper_baseline(const Json& helpers, const EnginePlanInputs& in) {
    std::vector<std::string> bdfs;
    for (const auto& helper : helpers)
        bdfs.push_back(helper.at("bdf").get<std::string>());
    try {
        return vram::snapshot(bdfs, in.options.sys_root, in.helper_vram);
    } catch (const vram::Refused& error) {
        throw PlanFailed(error.what());
    }
}

void release_measuring_helpers(MeasuringHelpers& group, const vram::Baseline& baseline,
                               const EnginePlanInputs& in, const Hooks& hooks) {
    group.stop();
    // A reaped helper may still have pending VRAM accounting in the driver.
    vram::Hardware io = in.helper_vram;
    bool stopped = false;
    if (!io.wait && hooks.wait)
        io.wait = [&](std::chrono::milliseconds delay) {
            const bool continuing =
                require_callback(hooks.wait.invoke("session.hooks.wait", delay), "helper VRAM release wait");
            stopped |= !continuing;
            return continuing;
        };
    try {
        vram::await_release(baseline, in.options.sys_root, hooks.helper_stop_timeout, io);
    } catch (const vram::Refused& error) {
        if (stopped)
            throw PlanStopped(error.what());
        throw PlanFailed(error.what());
    }
}

// Why a measuring engine stopped, as it said it: the first error line of its log ("E ..." or "E[rank] ..."), for the
// refusal the user reads. Empty when the log names none.
std::string engine_reason(const fs::path& log) {
    std::ifstream in(log);
    std::string config;
    bool detail = false;
    for (std::string line; std::getline(in, line);) {
        if (detail) {
            config += " " + line.substr(0, 500);
            detail = false;
        }
        if (config.empty() && line.rfind("radiance: config:", 0) == 0) {
            config = ": " + line.substr(0, 500);
            detail = true;
        }
        if (line.size() < 3 || line[0] != 'E' || (line[1] != ' ' && line[1] != '[')) continue;
        const size_t at = line[1] == ' ' ? 2 : line.find(' ');
        const size_t text = at == std::string::npos ? std::string::npos : line.find_first_not_of(' ', at);
        if (text != std::string::npos) return ": " + line.substr(text, 500);
    }
    return config;
}

int wait_measuring_engine(pid_t pid, const MeasuringHelpers& helpers, const Hooks& hooks) {
    std::optional<int> status;
    std::string refusal;
    bool stopped = false;
    try {
        const auto check_helpers = [&] {
            for (size_t i = 0; i < helpers.pids.size(); ++i) {
                if (!running(helpers.pids[i]))
                    throw PlanFailed("plan: helper" + std::to_string(i) + " died during engine memory measurement");
            }
        };
        status = wait_for_finite_engine(pid, Clock::now() + hooks.measuring_engine_timeout, check_helpers, [&] {
            const bool continuing =
                require_callback(hooks.wait.invoke("session.hooks.wait", 200ms), "measuring wait");
            stopped |= !continuing;
            return continuing;
        });
        if (!status)
            refusal = "plan: the measuring start was stopped (a stop request or its measuring-engine-s limit)";
    } catch (...) {
        if (stop_child(pid, SIGINT, 60s) && hooks.ended)
            require_callback(hooks.ended.invoke("session.hooks.ended", pid), "hooks.ended");
        throw;
    }
    if (!stop_child(pid, refusal.empty() ? SIGKILL : SIGINT, refusal.empty() ? 10s : 60s))
        throw PlanFailed("plan: a process of the measuring engine's group survived SIGKILL");
    if (hooks.ended)
        require_callback(hooks.ended.invoke("session.hooks.ended", pid), "hooks.ended");
    if (!refusal.empty()) {
        if (stopped)
            throw PlanStopped(refusal);
        throw PlanFailed(refusal);
    }
    // A helper can exit between the last live-engine poll and the engine reap.
    for (size_t i = 0; i < helpers.pids.size(); ++i)
        if (!running(helpers.pids[i]))
            throw PlanFailed("plan: helper" + std::to_string(i) + " died during engine memory measurement");
    return *status;
}

void check_native_helper_roles(const v2::Manifest& manifest, const Json& workers,
                               const std::vector<std::string>& engine_bdfs, const std::string& handoff) {
    const auto& helpers = manifest.spec.processes.helpers;
    if (helpers.size() != workers.size() || bool(manifest.spec.handoff) != !handoff.empty() ||
        (manifest.spec.handoff && manifest.spec.handoff->transport.shm != handoff))
        throw PlanFailed("native v3 manifest changed the selected helpers or owner segment");
    std::set<std::string> occupied(engine_bdfs.begin(), engine_bdfs.end());
    for (size_t i = 0; i < helpers.size(); ++i)
        if (helpers[i].role != "helper" + std::to_string(i) ||
            helpers[i].gpu != workers.at(i).at("bdf").get<std::string>() ||
            !occupied.insert(helpers[i].gpu).second)
            throw PlanFailed("native v3 manifest changed helper BDF order or overlaps an engine/helper BDF");
}

// A protocol-level count, not a resource budget. The writer's derived host pool depends on the host memory the
// measured helpers and engine hold, which itself depends on the pool: measuring with the configured pool yields the
// pool that measurement needs (change 1), measuring with that pool confirms it or moves it once more for the memory
// the first change itself released or took (change 2). A third change means the pool does not settle. Repeat
// detection (the native path's set of pools already measured) stops a loop but not a pool that keeps moving to new
// values, and every further change is a full measuring run, so this bound stays and the refusal names the last pool.
constexpr int kMaxHostPoolChanges = 2;

// Names every leaf where two plan-key inputs differ, so a refusal says which input moved (a host fact, a derived
// budget, a device field) and not only that "something changed".
void collect_key_differences(const Json& was, const Json& now, const std::string& path, std::vector<std::string>& out) {
    if (was.is_object() && now.is_object()) {
        for (auto it = was.begin(); it != was.end(); ++it) {
            if (!now.contains(it.key())) out.push_back(path + "/" + it.key() + ": " + it.value().dump() + " -> absent");
            else collect_key_differences(it.value(), now.at(it.key()), path + "/" + it.key(), out);
        }
        for (auto it = now.begin(); it != now.end(); ++it)
            if (!was.contains(it.key())) out.push_back(path + "/" + it.key() + ": absent -> " + it.value().dump());
    } else if (was.is_array() && now.is_array() && was.size() == now.size()) {
        for (size_t i = 0; i < was.size(); ++i) collect_key_differences(was[i], now[i], path + "/" + std::to_string(i), out);
    } else if (was != now) {
        out.push_back(path + ": " + was.dump() + " -> " + now.dump());
    }
}

std::string key_differences(const Json& was, const Json& now) {
    std::vector<std::string> out;
    collect_key_differences(was, now, "", out);
    std::string text;
    for (const std::string& line : out) text += (text.empty() ? "" : "; ") + line;
    return text.empty() ? "no leaf differs" : text;
}

} // namespace

// A named RSC12 config may have a prior immutable manifest. Its key covers
// all static input bytes; live room is intentionally excluded and remeasured
// by replay_stored_manifest on EVERY start.
struct NamedCache {
    std::string key;
    fs::path index;          // the work root's named-config store entry; empty without a work root
    std::string model_digest; // container_identity()
    std::map<std::string, std::string> inputs; // static_input_digests(): lets a later miss name what moved
};

struct NativeReplayAdmission {
    const NativeConfigSnapshot& snapshot;
    const NativeConfigInspection& inspection;
    std::shared_ptr<const NativeEngineLaunch> launch;
};

static EngineStart replay_stored_manifest(const EnginePlanInputs& given, const fs::path& run_dir,
                                          const Hooks& hooks, const NativeReplayAdmission* expected_native);

static std::shared_ptr<const NativeEngineLaunch> prepare_native_launch(
    const fs::path& resolution_root, const fs::path& runtime_home, const Env& selected, Env overrides,
    const fs::path& sys_root) {
    for (const auto& [key, value] : overrides)
        if (stripped(key))
            throw PlanFailed("native config admission: runtime override cannot select " + key);
    for (const auto& [key, value] : selected)
        overrides[key] = value;
    overrides["RADIANCE_HOME"] = runtime_home.string();
    return std::make_shared<const NativeEngineLaunch>(resolution_root, current_child_environment(overrides),
                                                      fs::absolute(sys_root));
}

Env engine_visibility(const fs::path& home, const std::vector<std::string>& cards, const Json& facts) {
    std::string rocr, hip;
    for (size_t i = 0; i < cards.size(); ++i) {
        const auto& inventory = facts.at("gpus");
        const auto gpu = std::find_if(inventory.begin(), inventory.end(), [&](const auto& card) {
            return card.at("bdf") == cards[i];
        });
        if (gpu == inventory.end())
            throw PlanFailed("native config admission: engine BDF not found in current inventory: " + cards[i]);
        rocr += (i ? "," : "") + std::to_string(gpu->at("hip_ordinal").get<int64_t>());
        hip += (i ? "," : "") + std::to_string(i);
    }
    return {{"RADIANCE_HOME", home.string()}, {"ROCR_VISIBLE_DEVICES", rocr}, {"HIP_VISIBLE_DEVICES", hip}};
}

static bool native_settings_match(const NativeEngineSettings& native, const v2::Spec& spec) {
    const auto& engine = spec.processes.engine;
    const auto& execution = engine.execution;
    const auto& service = spec.intent.service;
    const auto prefill = engine.tuning ? engine.tuning->prefill_interleave : std::nullopt;
    const Json manifest_tuning = engine.tuning ? v2::encode(*engine.tuning) : Json::object();
    for (const auto& field : kNativeTuningFields) {
        const auto authored = native.tuning.find(field.name);
        if ((authored != native.tuning.end()) != manifest_tuning.contains(field.name) ||
            (authored != native.tuning.end() && authored->second != manifest_tuning.at(field.name)))
            return false;
    }
    return native.port == engine.server.port &&
           (native.max_context == 0 || native.max_context == service.max_context_tokens) && native.max_sequences == service.max_sessions &&
           (native.kernels.empty() || native.kernels == engine.runtime.kernels) &&
           native.max_batched_tokens == engine.scheduler.max_num_batched_tokens &&
           native.checkpoint_interval == engine.scheduler.checkpoint_interval &&
           native.placement == v2::kWeightPlacementNames[static_cast<size_t>(execution.placement)] &&
           (native.ngram_placement == "auto" ||
            native.ngram_placement == v2::kNgramPlacementNames[static_cast<size_t>(execution.ngram_placement)]) &&
           native.kv_dtype == v2::kKvCacheDtypeNames[static_cast<size_t>(execution.kv_cache_dtype)] &&
           native.speculative_tokens == std::optional<uint32_t>(execution.num_speculative_tokens) &&
           native.rope_scaling == execution.rope_scaling &&
           native.prefix_resume == v2::kPrefixResumeNames[static_cast<size_t>(execution.prefix_resume)] &&
           native.prefix_cache == !execution.no_prefix_cache.has_value() &&
           native.prefill_interleave == prefill;
}

std::optional<NamedCache> named_cache(const EnginePlanInputs& in, const NativeConfigInspection& inspected,
                                      const Resolved& resolved, const Json& facts,
                                      const fs::path& engine, const fs::path& helper, const fs::path& run_dir,
                                      const NativeConfigSnapshot* native = nullptr,
                                      bool before_rekey = false) {
    if (in.named_config.empty())
        return std::nullopt;
    const Json& values = resolved.values;
    const std::string name = values.at("layout").at("name").get<std::string>();
    if (name != in.named_config)
        throw PlanFailed("named CONFIG differs from the effective selected config: " + name);
    StaticResolutionInputs static_inputs;
    static_inputs.effective_values = values;
    static_inputs.defaults = schema_defaults();
    // The store sits in the work root (--work-root, passed explicitly: no environment is read here); without one
    // nothing is stored and every start measures.
    const std::string model_path = values.at("engine").at("model").get<std::string>();
    static_inputs.model_digest = before_rekey ? stat_model_identity_before_rekey(model_path) : container_identity(model_path);
    static_inputs.power_profile = power_selection_inputs(inspected);
    static_inputs.native_options = plan_native_options(inspected.settings.options);

    static_inputs.ordered_devices = Json::array();
    for (const char* group : {"engine_cards", "helper_cards"}) {
        for (const Json& selected : values.at("layout").at(group)) {
            const Json* detected = nullptr;
            for (const Json& device : facts.at("gpus"))
                if (device.at("bdf") == selected)
                    detected = &device;
            if (!detected)
                throw PlanFailed("static key: selected card absent: " + selected.get<std::string>());
            static_inputs.ordered_devices.push_back({{"role_group", group},
                                                     {"bdf", selected},
                                                     {"arch", detected->at("arch")},
                                                     {"hip_ordinal", detected->at("hip_ordinal")},
                                                     {"vram_total_mib", detected->at("vram_total_mib")}});
        }
    }
    // Each input file is named by its role and keyed by its content identity, never by where it sits: the
    // installed prefix and the run directory differ between starts and builds, the bytes are what decide the plan.
    auto file = [&](const std::string& role, const fs::path& path) {
        if (path.empty())
            return;
        const auto absolute = fs::absolute(path).lexically_normal();
        static_inputs.file_digests[role] = complete_file_identity(absolute);
    };
    for (size_t i = 0; i < in.options.configs.size(); ++i)
        file("config/" + std::to_string(i), in.options.configs[i]);
    file("calibration_cache", in.options.calibration_cache);
    file("calibration_records", in.calibration_records_file);
    if (native)   // the authored bytes: any edit re-seals the stored measurement (replay would run the old ones)
        static_inputs.file_digests["native_yaml"] = native->sha256();
    if (values.contains("handoff") && values.at("handoff").contains("heat") &&
        values.at("handoff").at("heat").is_string() &&
        !values.at("handoff").at("heat").get<std::string>().empty())
        file("handoff.heat", values.at("handoff").at("heat").get<std::string>());
    const std::string key = static_resolution_key(static_inputs);
    const fs::path index = in.work_root.empty() ? fs::path{} : named_store_index(in.work_root, key);
    NamedCache cache{key, index, static_inputs.model_digest};
    cache.inputs = static_input_digests(static_inputs);
    return cache;
}

// The measurement an earlier start stored (its plan, per-rank demand and resident host memory), read back so a
// start under another build can seal it again instead of measuring: the build that measured it is provenance.
struct CarriedMeasurement {
    Json plan_json, rank_demand;
    HostResident resident;
    int64_t host_pool_mib = 0;
    bool host_kv_staged = false;  // measured with a host KV tier, whose VRAM staging its budget reserved
    std::string attempt, engine_identity, manifest;
    fs::path histogram; // where the stored manifest records live heat ("" = it does not)
    fs::path runtime_home; // the runtime home the stored manifest embeds (where the measuring build lived)
    uint64_t engine_units = 0; // the routed experts the stored manifest reserves on the engine ranks (RUM36; 0 = none)
    Json provenance() const {
        return {{"attempt", attempt}, {"engine_identity", engine_identity}, {"manifest", manifest}};
    }
};

// The carried measurement, or why there is none (a fixed reason class; exception text is the caller's to name).
struct CarriedLoad {
    std::optional<CarriedMeasurement> carried;
    std::string reason;
};

static CarriedLoad load_carried_measurement(const fs::path& stored) {
    try {
        const std::string bytes = read_manifest_file(stored);
        const auto verified = v2::read_manifest(bytes, stored.string(), v2::PlanUse::serving);
        if (!verified || !verified.value().spec.plan.engine_memory)
            return {std::nullopt, "the stored manifest carries no engine measurement"};
        const auto& m = verified.value();
        const StoredManifestIndex bound = read_stored_index(stored.string() + ".replay-index.json");
        if (!bound.native_measurement || bound.manifest_filename != stored.filename().string())
            return {std::nullopt, "the stored manifest has no bound native measurement"};
        const fs::path owner_dir =
            stored.parent_path() / "measurement-attempts" / bound.native_measurement->attempt_id / "plan-cache";
        // One entry per measuring attempt: its own recorded key inputs name it.
        std::vector<fs::path> entries;
        for (const auto& entry : fs::directory_iterator(owner_dir))
            if (entry.is_regular_file() && entry.path().extension() == ".json")
                entries.push_back(entry.path());
        if (entries.size() != 1)
            return {std::nullopt, "the measuring attempt's plan cache does not hold exactly one entry"};
        const Json recorded = parse_plan_json(read_file(entries.front()), entries.front().string());
        const auto cached = plan_cache_lookup(owner_dir, recorded.at("key_inputs"));
        if (!cached || !cached->owner || cached->owner->attempt_id != bound.native_measurement->attempt_id ||
            cached->owner_sha256 != bound.native_measurement->sha256)
            return {std::nullopt, "the measuring attempt's plan cache entry is absent or not the bound owner's"};
        const fs::path histogram = m.spec.handoff && m.spec.handoff->telemetry.histogram_file
                                       ? fs::path(*m.spec.handoff->telemetry.histogram_file) : fs::path{};
        return {CarriedMeasurement{cached->plan_json, cached->rank_demand, cached->resident,
                                   m.spec.resources.host.pool_mib,
                                   recorded.at("key_inputs").at("host_kv_tier_staged").get<bool>(),
                                   bound.native_measurement->attempt_id,
                                   m.spec.plan.engine_memory->engine_identity, stored.string(), histogram,
                                   m.spec.processes.engine.runtime.radiance_home,
                                   m.spec.handoff ? static_cast<uint64_t>(
                                                        m.spec.handoff->placement.engine_resident_units.value_or(0))
                                                  : uint64_t{0}},
                {}};
    } catch (const std::exception&) {
        return {std::nullopt, "the stored measurement cannot be read back"};
    }
}

// The host pool could not be granted: the preflight, the writer or the measuring engine said so. A start whose first
// pool was predicted goes back to the configured one once (RSC51); any other start ends as for any PlanFailed.
struct HostPoolRefused : PlanFailed {
    using PlanFailed::PlanFailed;
};

// The remeasure with experts reserved cannot be used: a typed reason for the fallback to the single-pass plan.
struct EngineFirstFallback : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A measuring helper refused and its card-memory record changes the derived budgets: plan again with them.
struct HelperBudgetChanged : std::runtime_error {
    using std::runtime_error::runtime_error;
};

EngineStart plan_engine_only(const EnginePlanInputs& given, const fs::path& run_dir, const Hooks& hooks) {
    const Wait& wait = hooks.wait;
    // Monotonic phase durations, summed per phase: O(phases) work, none of it on a hot path.
    Json phases = Json::object();
    auto lap_start = std::chrono::steady_clock::now();
    auto lap = [&](const char* phase) {
        const auto now = std::chrono::steady_clock::now();
        phases[phase] = phases.value(phase, int64_t{0}) +
                        std::chrono::duration_cast<std::chrono::milliseconds>(now - lap_start).count();
        lap_start = now;
    };
    EnginePlanInputs in = given;
    in.options.run_dir = run_dir;
    if (!in.native_admission)
        throw PlanFailed("serve: a fresh start needs an admitted native config YAML (NAME.yaml in the bundle or "
                         "--configs, or --native-config)");
    const NativeAdmissionRequest& admission = *in.native_admission;
    // The YAML's bytes, read once for every inspection.
    const NativeConfigSnapshot sealed_snapshot =
        NativeConfigSnapshot::read(admission.authored_yaml, admission.resolution_root);
    if (!in.named_config.empty())   // the config is its native YAML, read before anything is resolved
        attach_inspected_config(in.options, in.named_config, admission.authored_yaml, in.self, in.engine_binary,
                                hooks, admission.resolution_root, admission.runtime_overrides, &sealed_snapshot);
    if (!in.options.inspected)
        throw PlanFailed("serve: no config was read: name a CONFIG (NAME.yaml from --configs or BIGCHERRY_CONFIGS)");
    in.options.configs.clear();   // the sealed YAML is the one source: no file is read again

    const Json facts = detect(in.options.sys_root);
    const Resolved r = resolve(in.options, facts);
    const Json& v = r.values;
    const std::string name = v.at("layout").at("name");
    const Json layouts = load_layouts(in.options);
    if (layouts.at("kind").value(name, "") != "config")
        throw PlanFailed(
            "serve: " + name + " is a layout (" + layouts.at("source").value(name, "") +
            "); bc-serve serves configs (NAME.yaml, --configs): convert it first (RSC12)");
    Json processes = r.manifest.at("process_helpers");
    if (in.lab_experiment) {
        // `quality` and foreground `serve` read a schedule (main.cpp); `start` has no such option.
        try {
            require_experiment_helpers(*in.lab_experiment, processes.size());
        } catch (const std::runtime_error& refusal) {
            throw PlanFailed(refusal.what());
        }
    }
    const fs::path home = v.at("engine").at("radiance_home").get<std::string>();
    const fs::path engine =
        in.engine_binary.empty() ? home.parent_path() / "bin" / "radiance" : in.engine_binary;
    if (::access(engine.c_str(), X_OK) != 0)
        throw PlanFailed("serve: the engine binary " + engine.string() +
                         " is not executable (--engine-binary)");
    const fs::path helper_binary =
        in.helper_binary.empty() ? home / "helpers" / "r3_moe_worker" : in.helper_binary;
    if (!processes.empty() && ::access(helper_binary.c_str(), X_OK) != 0)
        throw PlanFailed("serve: helper executable " + helper_binary.string() + " is absent");
    // bc-serve from a build (<build>/radiance_home/bin/bc-serve) writes manifests the engine of the same build
    // reads: the plan key and the manifest reader are compiled into both, so an engine or runtime home from
    // another build is refused.
    const fs::path own_home = in.self.parent_path().parent_path();
    const fs::path own_engine = own_home.parent_path() / "bin" / "radiance";
    if (in.self.parent_path().filename() == "bin" && own_home.filename() == "radiance_home" &&
        fs::exists(own_engine)) {
        if (fs::weakly_canonical(home) != fs::weakly_canonical(own_home))
            throw PlanFailed("serve: engine.radiance_home " + home.string() +
                             " is not this bc-serve's build (" + own_home.string() +
                             "); run the bc-serve of the build that serves");
        if (fs::weakly_canonical(engine) != fs::weakly_canonical(own_engine))
            throw PlanFailed("serve: the engine " + engine.string() + " is not this bc-serve's build (" +
                             own_engine.string() +
                             "); a manifest is read by the engine of the build that wrote it");
        if (!processes.empty() &&
            fs::weakly_canonical(helper_binary) != fs::weakly_canonical(own_home / "helpers" / "r3_moe_worker"))
            throw PlanFailed("serve: helper binary " + helper_binary.string() +
                             " must come from this bc-serve's build");
    }

    // Rank order is the resolver's card order; the process sees its cards as HIP devices 0..n-1.
    const Json& cards = v.at("layout").at("engine_cards");
    const Env visibility = engine_visibility(home, cards.get<std::vector<std::string>>(), facts);
    EngineStart out;
    out.port = int(v.at("engine").at("port").get<int64_t>());
    out.runtime = visibility;
    out.summary = {{"config", name},
                   {"source", layouts.at("source").value(name, "")},
                   {"model", v.at("engine").at("model")},
                   {"engine_cards", cards},
                   {"engine", engine.string()},
                   {"helper_cards", v.at("layout").at("helper_cards")}};

    const fs::path frozen_runtime_home = fs::canonical(home);
    if (in.options.inspected && in.options.inspected->radiance_home != frozen_runtime_home)
        throw PlanFailed("native config admission: the runtime home changed between the config parse and the "
                         "admission (" + in.options.inspected->radiance_home.string() + " then " +
                         frozen_runtime_home.string() + ")");
    if (in.quality_score) {
        const fs::path owner = frozen_runtime_home / "bin/bc-serve";
        if (in.self != owner || fs::canonical(owner) != owner)
            throw PlanFailed("quality requires the matched runtime home's bc-serve executable");
    }
    out.native_launch = prepare_native_launch(admission.resolution_root, frozen_runtime_home,
                                              out.runtime, admission.runtime_overrides,
                                              in.options.sys_root);
    const auto& launch = *out.native_launch;
    const NativeConfigSnapshot& snapshot = sealed_snapshot;
    launch.root.require_matches(snapshot.resolution_root());
    const auto selected_bdfs = v.at("layout").at("engine_cards").get<std::vector<std::string>>();
    lap("yaml_inspect");
    const std::string matched_engine_identity = engine_identity(engine, frozen_runtime_home);
    lap("runtime_identity");
    const NativeConfigInspection native_inspection = inspect_and_reconcile_native_config(
        engine, snapshot, frozen_runtime_home, v.at("engine").at("model").get<std::string>(),
        launch.environment, selected_bdfs, v.at("engine").at("tp").get<int>(), hooks, launch.root.descriptor());
    lap("yaml_inspect");
    if (in.step_phase_trace && !native_inspection.step_phase_trace)
        throw PlanFailed("step-phase trace requires the radiance-diag source (rad0055)");
    if (in.native_preflight) {
        // The inspector can project a matching receipt or plan a first estimate.
        // Neither path admits power, starts serving processes or measures a card.
        out.native_preflight_receipt = native_inspection.receipt;
        const Resolved resolved = resolve(in.options, facts, &native_inspection.settings);
        out.native_preflight_values = resolved.values;
        if (in.rekey_dry_run) {
            if (in.work_root.empty())
                throw PlanFailed("records-rekey: --work-root is required (the named-config store lives there)");
            const auto key = [&](bool before) {
                return *named_cache(in, native_inspection, resolved, facts, engine, helper_binary, run_dir, &snapshot, before);
            };
            const NamedCache now = key(false), old = key(true);
            out.rekey_old_key = old.key;
            out.rekey_new_key = now.key;
            out.rekey_outcome = rekey_outcome_name(rekey_stored_measurement(
                old.index, now.index, now.key, now.model_digest, now.inputs.at("model_artifact"), *in.rekey_dry_run));
        } else if (resolved.manifest.at("process_helpers").empty()) {
            out.summary["expert_placement"] = Json::array();
        } else {
            try {
                if (!in.work_root.empty()) {
                    const auto cache = named_cache(in, native_inspection, resolved, facts, engine, helper_binary, run_dir, &snapshot);
                    const auto reuse = lookup_stored_manifest(cache->index, cache->key, cache->inputs);
                    if (!reuse.manifest.empty() && load_carried_measurement(reuse.manifest).carried) {
                        const auto saved = Json::parse(read_manifest_file(reuse.manifest));
                        out.summary["expert_placement"] = expert_placement(saved.at("spec"));
                    }
                }
                if (!out.summary.contains("expert_placement")) {
                    ManifestInputs estimate;
                    estimate.resolved = resolved;
                    estimate.native_config = snapshot;
                    estimate.profile = "production";
                    estimate.instance_id = new_instance_id();
                    estimate.producer_sha256 = file_sha256(in.self);
                    estimate.calibration_cache = in.options.calibration_cache;
                    estimate.s10.power_profile = native_inspection.x_bigcherry.power_profile();
                    estimate.s10.power_rules = selected_power_rules(native_inspection.power_profiles, estimate.s10.power_profile);
                    out.summary["expert_placement"] = plan_owner_map(estimate, true).placement;
                }
            } catch (const std::exception& error) {
                out.summary["expert_placement_error"] = error.what();
            }
        }
        out.port = native_inspection.settings.port;
        return out;
    }
    if (engine_identity(engine, frozen_runtime_home) != matched_engine_identity)
        throw PlanFailed("native v3 engine or runtime changed during YAML inspection");
    lap("runtime_identity");
    for (auto key : {"host-pool-mib", "host-kv-mib", "checkpoint-slots", "host-reserve-mib"})
        if (native_inspection.x_bigcherry.memory.contains(key))
            out.summary["requested_memory"][key] = native_inspection.x_bigcherry.memory.at(key);
    out.summary["native_scheduler"] = {{"snapshot_sha256", native_inspection.snapshot_sha256},
                                       {"parsed", native_inspection.receipt.at("engine").at("scheduler")}};
    log_power_profile(native_inspection);
    announce_limits(native_inspection, hooks);
    const auto& settings = native_inspection.settings;
    out.native_profile_ops = settings.profile_ops;
    Resolved native_resolved = resolve(in.options, facts, &settings);
    // Learned placement: the counts an earlier session left are folded in (one that was killed never did), and the helpers
    // rank by the store. A lab or scoring run neither learns nor is placed by what was learned. Nothing here fails a start.
    if (learned_placement_on(native_resolved) && !in.lab_experiment && !in.quality_score && !in.auto_calibrate) {
        const Json& handoff_values = native_resolved.values.at("handoff");
        const std::string heat = handoff_values.value("heat", std::string());
        const std::string histogram = handoff_values.value("histogram", std::string());
        if (in.work_root.empty() || heat.empty() || histogram.empty() || histogram == "off") {
            std::cerr << "bc-serve: learned placement needs --work-root, helpers with a heat file and the histogram on; "
                         "not applied\n";
        } else {
            try {
                const fs::path store = learned::store_path(
                    in.work_root, learned::model_key(native_resolved.values.at("engine").at("model").get<std::string>()));
                out.learned_store = store;
                out.learned_histogram = fs::absolute(histogram);
                learned::fold(store, out.learned_histogram);
                const fs::path ranked = learned::rank_file(store, heat, handoff_values.value("heat_form", std::string()),
                                                           native_resolved.values.at("engine").at("model").get<std::string>());
                if (ranked.empty()) {
                    std::cerr << "bc-serve: learned placement: nothing learned for this model yet; placing by " << heat << '\n';
                } else {
                    in.options.decisions.emplace_back("handoff.heat", ranked.string());
                    in.options.decisions.emplace_back("handoff.heat_form", "hot-first");
                    native_resolved = resolve(in.options, facts, &settings);
                    std::cerr << "bc-serve: learned placement: placing by " << ranked.string() << '\n';
                }
            } catch (const std::exception& e) {
                std::cerr << "bc-serve: learned placement not applied: " << e.what() << '\n';
            }
        }
    }
    // A lab experiment measures afresh and leaves the named store alone: its manifest is a lab one, which neither
    // replays nor stands in for the production plan.
    auto cache = in.lab_experiment
        ? std::nullopt
        : named_cache(in, native_inspection, native_resolved, facts, engine, helper_binary, run_dir, &snapshot);
    std::optional<CarriedMeasurement> carried;
    PlanReuse reuse;
    reuse.outcome = PlanReuseOutcome::absent;
    if (cache && !cache->index.empty()) {
        reuse = lookup_stored_manifest(cache->index, cache->key, cache->inputs);
        lap("store_lookup");
        if (reuse.outcome == PlanReuseOutcome::carried) {
            // Something outside the measurement moved: the stored bytes would carry the old settings.
            auto loaded = load_carried_measurement(reuse.manifest);
            carried = std::move(loaded.carried);
            if (!carried) {
                reuse.outcome = PlanReuseOutcome::carried_plan_unusable;
                reuse.detail = loaded.reason;
            }
            std::cerr << plan_reuse_line(reuse) << '\n';
        } else if (reuse.outcome == PlanReuseOutcome::hit) {
            const fs::path saved = reuse.manifest;
            // A stored manifest embeds the runtime home that wrote it, and replay runs exactly those bytes. From
            // another home they cannot be replayed, and the one they name may be gone: that is decided here, not
            // found by a refusal. The measurement is path-free and is sealed again with this start's paths. The
            // same holds for a live-heat file this start would not write (another run directory's).
            auto loaded = load_carried_measurement(saved);
            const fs::path heat_now = native_resolved.values.contains("handoff")
                ? fs::path(native_resolved.values.at("handoff").value("histogram", std::string{})) : fs::path{};
            const bool elsewhere = loaded.carried &&
                (fs::weakly_canonical(loaded.carried->runtime_home) != frozen_runtime_home ||
                 (!loaded.carried->histogram.empty() &&
                  fs::weakly_canonical(loaded.carried->histogram) != fs::weakly_canonical(heat_now)));
            if (elsewhere) {
                carried = std::move(loaded.carried);
                reuse.outcome = PlanReuseOutcome::carried;
                std::cerr << plan_reuse_line(reuse) << '\n';
            } else {
            EnginePlanInputs replay = in;
            replay.stored_manifest = saved;
            const NativeReplayAdmission admission{snapshot, native_inspection, out.native_launch};
            try {
                EngineStart reused = replay_stored_manifest(replay, run_dir, hooks, &admission);
                reused.reused_store = cache->index;
                reused.learned_store = out.learned_store;
                reused.learned_histogram = out.learned_histogram;
                reused.native_profile_ops = settings.profile_ops;
                lap("replay");
                std::cerr << plan_reuse_line(reuse) << '\n';
                reused.plan_reuse = plan_reuse_json(reuse);
                reused.phase_ms = phases;
                return reused;
            } catch (const PlanFailed& refused) {
                // Nothing was admitted or started yet (power admission is replay's last step): seal the
                // stored measurement again, or measure when it cannot be carried.
                reuse.outcome = PlanReuseOutcome::live_admission_refused;
                reuse.detail = refused.what();
                carried = std::move(loaded.carried);
                if (carried) {
                    std::cerr << "bc-serve: stored plan not replayable (live admission refused: " << refused.what()
                              << "); sealing its measurement again\n";
                } else {
                    reuse.outcome = PlanReuseOutcome::carried_plan_unusable;
                    reuse.detail = loaded.reason + " (replay refused: " + refused.what() + ")";
                    std::cerr << plan_reuse_line(reuse) << '\n';
                }
            }
            }
        } else {
            std::cerr << plan_reuse_line(reuse) << '\n';
        }
    } else {
        lap("store_lookup");
    }
    out.port = settings.port;

    // The authored snapshot is sealed. An internally derived pool changes only the
    // typed manifest and attempt key. The engine still checks explicitly authored pools.
    if (!hooks.admit_power || !wait)
        throw PlanFailed("native v3 measurement requires durable power admission and the owner stop gate");
    Json initial_key = plan_key_inputs(
        native_resolved.values, facts, container_identity(v.at("engine").at("model").get<std::string>()),
        "budgets: default", snapshot);
    // What every manifest write of this start shares: the config as the inspector parsed it from the sealed YAML bytes, the
    // snapshot, the matched parser's settings and the frozen engine.
    NativeWriterRequest writer_base;
    writer_base.inspected.name = in.named_config;
    writer_base.inspected.yaml_path = in.options.inspected->yaml_path;
    writer_base.inspected.sha256 = native_inspection.snapshot_sha256;
    writer_base.inspected.model = native_inspection.model;
    writer_base.inspected.tp_wire = native_inspection.tp_wire;
    writer_base.inspected.x = native_inspection.x_bigcherry;
    writer_base.snapshot = snapshot;
    writer_base.auto_calibrate = in.auto_calibrate;
    writer_base.settings = settings;
    writer_base.engine_binary = engine;
    writer_base.plan_extra = "budgets: default";
    writer_base.power_profile = native_inspection.x_bigcherry.power_profile();
    writer_base.power_rules = selected_power_rules(native_inspection.power_profiles, writer_base.power_profile);
    writer_base.power_apply = in.power.apply;
    writer_base.power_evidence = in.power.evidence;
    writer_base.power_evidence.site_overrides = native_inspection.power_site;
    writer_base.producer_sha256 = file_sha256(in.self);
    const std::string handoff = processes.empty() ? std::string{} : "/r3-serve-" + new_instance_id();
    std::string helper_identity;
    if (!handoff.empty()) {
        if (!hooks.selected_segment)
            throw PlanFailed("native v3 helpers require an owner-held segment");
        const fs::path expected_helper = frozen_runtime_home / "helpers" / "r3_moe_worker";
        if (fs::canonical(helper_binary) != fs::canonical(expected_helper))
            throw PlanFailed("native v3 helpers must use the worker that the measured writer verifies");
        helper_identity = complete_file_identity(helper_binary);
        require_callback(hooks.selected_segment.invoke("session.hooks.selected_segment", handoff),
                         "native v3 measuring segment");
    }
    Options round_options = in.options;
    const auto initial_pool = v.at("engine").at("host_pool_mib").get<int64_t>();
    std::set<int64_t> measured_pools{initial_pool};
    std::optional<int64_t> host_pool_limit_mib;
    if (carried) {
        // The carried plan was measured with its own host pool; it must still fit this configuration and
        // these ranks, or there is nothing to carry and this start measures.
        try {
            if (carried->host_pool_mib != initial_pool)
                round_options.decisions.emplace_back("memory.host_pool_mib", carried->host_pool_mib);
            const Resolved carried_resolved = resolve(round_options, detect(round_options.sys_root), &settings);
            check_plan_for_configuration(carried_resolved.values,
                                         decode_engine_plan(carried->plan_json, "carried plan"));
            if (carried->host_kv_staged !=
                (carried_resolved.values.at("engine").at("prefix_cache_mib").get<uint64_t>() > 0))
                throw std::runtime_error("the carried plan was measured " +
                                         std::string(carried->host_kv_staged ? "with" : "without") +
                                         " a host KV tier");
            const EngineRankDemand carried_ranks =
                decode_engine_rank_demand(carried->rank_demand, selected_bdfs, "carried rank demand");
            if (carried->engine_units && derive_engine_first(carried_ranks).units < carried->engine_units)
                throw std::runtime_error("the carried plan reserves " + std::to_string(carried->engine_units) +
                                         " engine experts that its own rank receipt no longer holds");
            measured_pools.insert(carried->host_pool_mib);
        } catch (const std::exception& unusable) {
            reuse.outcome = PlanReuseOutcome::carried_plan_unusable;
            reuse.detail = unusable.what();
            std::cerr << plan_reuse_line(reuse) << '\n';
            carried.reset();
            round_options = in.options;
        }
    }
    // memory.host_kv_mib = auto sized the tier to nothing: every later round of this start measures without one.
    decltype(in.options.decisions) kv_off_sets;
    // Power is admitted once per start, whatever happens to a carried plan.
    bool power_asked = false, power_admitted = false;
    // RUM36 slice 2: the first measure of a fresh start is the ordinary one (no experts reserved on the engine ranks). When
    // its rank receipt says the engine ranks can hold N > 0 routed experts, the start measures once more with N reserved;
    // N = 0 seals the first measure exactly as a single pass always did. `engine_first_round` marks that second measure so a
    // failure in it falls back to the single-pass plan instead of refusing the start.
    // A round's helpers must have retired their transport before the same start measures again.
    const auto require_retired_transport = [&] {
        if (!handoff.empty()) {
            const int fd = ::shm_open(handoff.c_str(), O_RDONLY | O_CLOEXEC, 0);
            if (fd >= 0) {
                ::close(fd);
                throw PlanFailed("native v3 helpers did not retire the measuring transport before retry");
            }
            if (errno != ENOENT)
                throw PlanFailed("native v3 cannot verify measuring transport retirement: " + errno_text());
        }
    };
    uint64_t engine_units = carried ? carried->engine_units : 0;
    bool engine_first_done = bool(carried), engine_first_round = false, engine_first_refined = false;
    std::string engine_first_unplannable;   // the owner planner's reason, for the receipt (RSC51)
    // A measure with another reservation has its own inputs, so its host pool is its own convergence problem: its changes
    // are counted from the pool in effect, not against what the measures before it spent (a fresh Flash-Next start needs
    // a pool change for the first measure, the reserved one and the refined one).
    int64_t measuring_pool = initial_pool;
    // RSC51: a fresh start may begin with the pool the last measurement of this config needed. `predicted` stays set
    // while the pool being measured is that prediction.
    bool prediction_asked = bool(carried), predicted = false;
    // Every restart goes through this; a configured pool needs no retry decision.
    const auto restart_with_pool = [&](int64_t pool) {
        round_options.decisions = in.options.decisions;
        round_options.decisions.insert(round_options.decisions.end(), kv_off_sets.begin(), kv_off_sets.end());
        if (pool != initial_pool)
            round_options.decisions.emplace_back("memory.host_pool_mib", pool);
        measuring_pool = pool;
        measured_pools = {pool};
        host_pool_limit_mib.reset();
        predicted = false;
    };
    const auto new_reservation_budget = [&] {
        predicted = false;
        measured_pools = {measuring_pool};
        return -1;
    };
    bool budget_replanned = false;
    // NCK27: a zero pool this start chose itself and that did not hold is not chosen again; the round budget starts over.
    bool ordinary_pool = false;
    const auto drop_zero_pool = [&](const std::string& why) {
        ordinary_pool = true;
        std::cerr << "bc-serve: WARNING a zero host pool does not hold (" << why
                  << "); keeping the ordinary host pool for this start\n";
    };
    const auto chose_zero_pool = [&] { return !ordinary_pool && measuring_pool == 0 && initial_pool != 0; };
    // Ownership is settled once, before any derived pool changes. A replay already has a winner.
    std::string measured_split, measured_reason;
    bool ownership_settled = false;
    for (int round = 0; round <= kMaxHostPoolChanges; ++round) {
    try {
        const Json round_facts = detect(round_options.sys_root);
        const Resolved round_resolved = resolve(round_options, round_facts, &settings);
        const auto& round_values = round_resolved.values;
        if (in.lab_experiment && in.lab_experiment->transactions != 0 && round_values.at("helper").at("run") == "engine")
            throw PlanFailed("forced expert moves need helper processes, whose report is asked for at the end; "
                             "set x-bigcherry.helper.run to process for this run");
        if (round_resolved.manifest.at("process_helpers") != processes)
            throw PlanFailed("native v3 helper selection changed before measurement");
        const Json frozen_key = plan_key_inputs(
            round_values, round_facts, initial_key.at("model").get<std::string>(),
            "budgets: default", snapshot);
        Json static_key = frozen_key;
        static_key["engine"]["host_pool_mib"] = initial_pool;
        static_key["host_kv_tier_staged"] = initial_key.at("host_kv_tier_staged");  // an auto-off round drops it
        if (static_key != initial_key || engine_identity(engine, frozen_runtime_home) != matched_engine_identity)
            throw PlanFailed("native v3 static plan inputs changed before measurement: " + key_differences(initial_key, static_key));

        const std::string attempt_id = new_instance_id();
        const fs::path draft = run_dir / ("manifest-native-draft-" + attempt_id + ".json");
        NativeWriterRequest draft_request = writer_base;
        draft_request.options = round_options;
        draft_request.unmeasured = true;
        draft_request.engine_resident_units = engine_units;
        draft_request.expected_plan_key = plan_key(frozen_key);
        draft_request.manifest_name = draft.filename().string();
        if (!handoff.empty()) {
            draft_request.options.decisions.emplace_back("handoff.shm", handoff);
            const auto requested_histogram = round_values.at("handoff").value("histogram", std::string{});
            if (!requested_histogram.empty() && requested_histogram != "off") {
                const fs::path histogram = fs::absolute(run_dir) / ("histogram-measuring-" + attempt_id);
                draft_request.options.decisions.emplace_back("handoff.histogram", histogram.string());
            }
        }
        NativeWriterOutcome drafted;
        if (hooks.writer_request)
            require_callback(hooks.writer_request.invoke("session.hooks.writer_request", draft_request), "hooks.writer_request");
        try {
            drafted = write_native_manifest(draft_request);
        } catch (const HostPoolShortage& error) {
            const std::string why = std::string("native v3 draft writer failed: ") + error.what();
            if (predicted) throw HostPoolRefused(why);
            throw PlanFailed(why);
        } catch (const HostLedgerRefused& error) {
            const std::string why = std::string("native v3 draft writer failed: ") + error.what();
            if (predicted) throw HostPoolRefused(why);
            throw PlanFailed(why);
        } catch (const std::exception& error) {
            throw PlanFailed(std::string("native v3 draft writer failed: ") + error.what());
        }
        write_manifest_file(draft, drafted.built.text);
        const auto verified = pin_manifest_file(draft, v2::PlanUse::measuring);
        const auto emitted_devices = verified.parsed.spec.processes.engine.device.gpus;
        std::error_code remove_error;
        fs::remove(draft, remove_error);
        // The manifest embeds the very snapshot the writer was given, so it is not compared with it again; the devices
        // and the host pool come from a second detect() and resolve(), and are checked against this round's.
        if (remove_error || emitted_devices != selected_bdfs || verified.parsed.spec.plan.engine_memory)
            throw PlanFailed("native v3 draft did not preserve the rank order and the measuring role");
        if (verified.parsed.spec.resources.host.pool_mib !=
            round_values.at("engine").at("host_pool_mib").get<int64_t>())
            throw PlanFailed("native v3 draft host pool differs from the exact measurement attempt");
        if (!native_settings_match(settings, verified.parsed.spec))
            throw PlanFailed("native v3 draft differs from the matched parser's engine settings");

        // RSC51: the draft has planned the owners, which is all of the pool that is not stored from last time.
        if (!prediction_asked) {
            prediction_asked = true;
            const auto terms = cache && !cache->index.empty()
                ? read_pool_terms(pool_terms_path(in.work_root, in.named_config), cache->model_digest) : std::nullopt;
            const bool engine_only = round_resolved.manifest.at("process_helpers").empty();
            // An engine-only layout with experts holds none of them in the pool or all: only the measurement says.
            bool countable = drafted.built.unowned_expert_bytes.has_value();
            int64_t unowned = countable ? *drafted.built.unowned_expert_bytes : 0;
            if (engine_only) {
                bc::experts::Container model;
                countable = !(model.open(round_values.at("engine").at("model").get<std::string>().c_str()) &&
                              model.layers && model.experts);
                unowned = 0;
            }
            if (terms && countable && drafted.host_margin_mib) {
                v2::MeasuredResourceInputs measured;
                measured.host_embedding_bytes = terms->embedding_bytes;
                measured.staging_bytes = terms->staging_bytes;
                measured.unowned_expert_bytes = unowned;
                measured.host_pool_margin_calibration.mib = *drafted.host_margin_mib;
                const auto pool = v2::derived_host_pool_mib(measured, round_values.at("engine").at("tp").get<int64_t>());
                // The resolver refuses a pool above the host's memory: such a prediction is dropped before it can fail a start.
                bool resolves = false;
                if (pool && *pool > 0 && *pool != initial_pool) {
                    try {
                        Options trial = round_options;
                        trial.decisions.emplace_back("memory.host_pool_mib", *pool);
                        NativeEngineSettings unused = settings;
                        (void)resolve(trial, round_facts, &unused);
                        resolves = true;
                    } catch (const std::exception& refused) {
                        std::cerr << "plan: the host pool of the last measurement (" << *pool << " MiB) does not resolve here ("
                                  << refused.what() << "); measuring with the configured one\n";
                    }
                }
                if (resolves) {
                    std::cerr << "plan: starting with the " << *pool << " MiB host pool the last measurement of this "
                              << "configuration needed (configured " << initial_pool << " MiB)\n";
                    restart_with_pool(*pool);
                    predicted = true;
                    --round;  // not a host-pool change
                    continue;
                }
            }
        }

        const fs::path measuring_execution = verified.pinned->path();
        const Json current_facts = detect(in.options.sys_root);
        if (const auto refusal = resources::preflight_host_pool(verified.parsed, current_facts))
            throw HostPoolRefused("native resources: " + refusal->message);
        // A lab serve runs at stock: refused here, at the one power admission of a fresh plan, before any write.
        if (in.lab_experiment && !in.quality_score && verified.parsed.spec.plan.power.mode == v2::PowerMode::kApply)
            throw PlanFailed("serve --lab-experiment: this plan applies the power profile " +
                             verified.parsed.spec.plan.power.profile +
                             "; a lab run takes a plan that applies nothing (stock power)");
        if (!power_admitted) {
            power_asked = true;
            require_callback(hooks.admit_power.invoke("session.hooks.admit_power", measuring_execution,
                                                       verified.parsed, v2::PlanUse::measuring),
                             "native v3 pre-measure power admission");
            power_admitted = true;
        }

        const fs::path attempt_dir = fs::absolute(run_dir / "measurement-attempts" / attempt_id);
        fs::create_directories(attempt_dir);
        const fs::path plan_path = attempt_dir / "plan.json";
        const fs::path ranks_path = attempt_dir / "rank-demand.json";
        fs::path measurement_log = attempt_dir / "engine-measuring.log";
        const fs::path absolute_engine = fs::absolute(engine);
        const auto validate_measurement = [&](const Json& measured_plan, const Json& rank_demand,
                                              const fs::path& plan_path, const fs::path& ranks_path,
                                              const fs::path& measurement_log) {
            const auto decoded_plan = decode_engine_plan(measured_plan, plan_path.string());
            const EngineRankDemand decoded_ranks =
                decode_engine_rank_demand(rank_demand, selected_bdfs, ranks_path.string());
            constexpr uint64_t kMiB = uint64_t{1} << 20;
            const uint64_t engine_resident_mib =
                std::max<uint64_t>(1, (static_cast<uint64_t>(decoded_ranks.resident_other_bytes) + kMiB - 1) / kMiB);
            if (!carried) {
                static const std::regex resident_line(
                    R"(--plan-memory: wrote .*; engine start-up took ([0-9]+) MiB of MemAvailable;)" );
                std::vector<uint64_t> logged_resident_mib;
                const std::string log_text = read_file(measurement_log);
                for (auto match = std::sregex_iterator(log_text.begin(), log_text.end(), resident_line);
                     match != std::sregex_iterator(); ++match)
                    logged_resident_mib.push_back(std::stoull((*match)[1].str()));
                if (logged_resident_mib.size() != 1 || logged_resident_mib.front() != engine_resident_mib)
                    throw PlanFailed("native v3 rank sidecar and rad0011 engine resident-memory log disagree; see " +
                                     measurement_log.string());
            }
            check_plan_for_configuration(round_values, decoded_plan);
            if (decoded_plan.vram.cards.size() != selected_bdfs.size() || decoded_ranks.gpu.size() != selected_bdfs.size())
                throw PlanFailed("native v3 measurement rank count differs from the selected ordered BDFs");
            for (size_t i = 0; i < selected_bdfs.size(); ++i)
                if (decoded_plan.vram.cards[i].free != decoded_ranks.gpu[i].claimable_bytes)
                    throw PlanFailed("native v3 measured plan and rank receipt disagree on same-rank free VRAM");
            return std::make_tuple(decoded_plan, decoded_ranks, engine_resident_mib);
        };
        Json measured_plan, rank_demand;
        uint64_t measured_helpers_mib = 0;
        if (carried) {
            // The stored measurement is sealed again under this build: no helper or measuring engine runs.
            measured_plan = carried->plan_json;
            rank_demand = carried->rank_demand;
            measured_helpers_mib = carried->resident.helpers_mib;
            write_atomic(attempt_dir / "carried-from.json", carried->provenance().dump(2) + "\n");
        } else {
        const auto measuring_helpers = helper_starts(
            {processes, current_facts}, frozen_runtime_home, helper_binary, verified.parsed, true);
        const auto baseline = measure_helper_baseline(processes, in);
        Hooks measuring = hooks;
        {
            Timing limits;
            apply_limits(native_inspection.x_bigcherry.limits, limits);
            measuring.measuring_helper_timeout = limits.measuring_helper_timeout;
            measuring.measuring_engine_timeout = limits.measuring_engine_timeout;
            measuring.helper_stop_timeout = limits.helper_stop_timeout.count() ? limits.helper_stop_timeout
                                                                               : hooks.helper_stop_timeout;
        }
        if (measuring.phase)
            require_callback(measuring.phase.invoke("session.hooks.phase", true, measuring_helpers.size()),
                             "hooks.phase");
        if (measuring.make_room)
            require_callback(measuring.make_room.invoke("session.hooks.make_room", verified.parsed, in.options.sys_root),
                             "kept caches before a measuring pass");
        MeasuringHelpers group(measuring);
        // Whether the helpers come up or one refuses, what each reported about its card is recorded.
        std::vector<fs::path> helper_logs;
        const auto record_helper_memory = [&] {
            for (size_t i = 0; i < helper_logs.size(); ++i)
                if (const auto room = helper_memory::reported(helper_logs[i], i))
                    helper_memory::store(in.options.helper_memory,
                                         helper_memory::key(round_values.at("layout").at("name").get<std::string>(), i,
                                                            processes.at(i).at("arch").get<std::string>(),
                                                            helper_lane_list(round_values)),
                                         *room);
        };
        // A helper refused: plan again when what was just recorded gives other budgets, once a start.
        const auto replan_changed_budgets = [&] {
            const auto budgets = [](const Json& values) { return values.at("memory").at("helper_budgets_mib"); };
            const Json again = resolve(round_options, detect(round_options.sys_root), &settings).values;
            if (!budget_replanned && budgets(again) != budgets(round_values))
                throw HelperBudgetChanged("helper budgets " + budgets(round_values).dump() + " MiB do not fit the cards; " +
                                          budgets(again).dump() + " MiB do");
        };
        try {
            launch_measure_helpers(measuring_helpers, run_dir, measuring, &group.pids, &helper_logs);
        } catch (const PlanStopped&) {
            throw;
        } catch (const PlanFailed&) {
            record_helper_memory();
            replan_changed_budgets();
            throw;
        }
        record_helper_memory();
        measured_helpers_mib = helper_resident_mib(group.pids);
        if (!measuring_helpers.empty()) require_segment(handoff);
        launch.root.require_matches(snapshot.resolution_root());
        const auto measure = [&](const fs::path& plan_path, const fs::path& ranks_path,
                                 const fs::path& measurement_log, const std::string& split, const std::string& reason) {
            const EngineInputs measuring_inputs = engine_inputs(verified.parsed, true, std::nullopt, split, reason);
            std::vector<std::string> measuring_argv = engine_argv(absolute_engine, measuring_inputs);
            measuring_argv.insert(measuring_argv.end(),
                                  {"--plan-memory", plan_path.string(), "--plan-memory-ranks", ranks_path.string()});
            if (hooks.engine_cards)
                require_callback(hooks.engine_cards.invoke("session.hooks.engine_cards",
                                                           verified.parsed.spec.processes.engine.device.gpus),
                                 "measuring engine cards");
            Env measuring_env = launch.environment;
            for (const auto& [name, value] :
                 runner_visibility({processes, current_facts}, frozen_runtime_home, verified.parsed))
                measuring_env[name] = value;
            const pid_t measuring_pid = spawn(
                measuring_argv,
                measuring_env, measurement_log,
                [&](pid_t pid) {
                    if (hooks.started)
                        require_callback(hooks.started.invoke("session.hooks.started", ChildKind::measuring_engine,
                                                              "native v3 measuring engine", pid, measurement_log),
                                         "native v3 measuring engine registration");
                },
                measuring_inputs.config->descriptor(), launch.root.descriptor(), {measuring_inputs.admission->descriptor()});
            const int status = wait_measuring_engine(measuring_pid, group, measuring);
            // The measuring engine exits without teardown, so runners inside it cannot retire their transport; it is gone now.
            if (helpers_in_engine(verified.parsed) && !handoff.empty() && ::shm_unlink(handoff.c_str()) != 0 && errno != ENOENT)
                throw PlanFailed("native v3 cannot retire the measuring transport: " + errno_text());
            return status;
        };
        const int measuring_status = measure(plan_path, ranks_path, measurement_log, measured_split, measured_reason);
        if (helpers_in_engine(verified.parsed)) {   // their reports are in the engine's log
            helper_logs.assign(processes.size(), measurement_log);
            record_helper_memory();
            if (!WIFEXITED(measuring_status) || WEXITSTATUS(measuring_status) != 0) replan_changed_budgets();
        }
        if (!WIFEXITED(measuring_status) || WEXITSTATUS(measuring_status) != 0 ||
            !fs::is_regular_file(plan_path) || !fs::is_regular_file(ranks_path) ||
            fs::file_size(plan_path) == 0 || fs::file_size(ranks_path) == 0 ||
            fs::file_size(plan_path) > v2::kMaxDocumentBytes || fs::file_size(ranks_path) > v2::kMaxDocumentBytes) {
            const std::string why = "native v3 measuring engine failed or produced incomplete plan/rank output" +
                                    engine_reason(measurement_log) + "; see " + measurement_log.string();
            // The engine's one source of this exit is its VRAM fit (rad0011, bc_plan_memory.cpp: static weights, staging
            // and the expert floor). The floor follows from the host pool, so a predicted pool can cause it.
            if (WIFEXITED(measuring_status) && WEXITSTATUS(measuring_status) == kEngineRoomRefusalExit) {
                if (chose_zero_pool()) {
                    drop_zero_pool("the measuring engine refused it");
                    require_retired_transport();
                    restart_with_pool(initial_pool);
                    round = -1;
                    continue;
                }
                throw HostPoolRefused(why);
            }
            throw PlanFailed(why);
        }
        measured_plan = parse_plan_json(read_file(plan_path), plan_path.string());
        rank_demand = parse_plan_json(read_file(ranks_path), ranks_path.string());
        const fs::path proposal = plan_path.string() + ".proposal";
        if (!ownership_settled && handoff.empty() && fs::is_regular_file(proposal)) {
            ownership_settled = true;
            validate_measurement(measured_plan, rank_demand, plan_path, ranks_path, measurement_log);
            try {
                const auto load = [](const fs::path& path) {
                    if (!fs::is_regular_file(path) || fs::file_size(path) > v2::kMaxDocumentBytes)
                        throw PlanFailed("invalid expert split measurement " + path.string());
                    return parse_plan_json(read_file(path), path.string());
                };
                const auto score = [](const Json& receipt, const Json& ranks) {
                    const auto off = receipt.at("missing_slots").get<int64_t>();
                    const auto tokens = ranks.at("cache_tokens").get<int64_t>();
                    if (off < 0 || tokens <= 0) throw PlanFailed("invalid expert split score");
                    return std::make_pair(off, -tokens);
                };
                const Json first = load(proposal);
                const auto original = score(first, rank_demand);
                const auto split = first.at("split").get<std::string>();
                const auto reason = first.at("reason").get<std::string>();
                if (split.empty() || reason.empty()) throw PlanFailed("incomplete expert split proposal");
                const fs::path other = attempt_dir / "moved";
                fs::create_directory(other);
                const fs::path plan = other / "plan.json", ranks = other / "rank-demand.json";
                const fs::path log = other / "engine-measuring.log";
                if (measuring.phase)
                    require_callback(measuring.phase.invoke("session.hooks.phase", true, 0), "hooks.phase");
                if (hooks.await_measurement_release)
                    require_callback(hooks.await_measurement_release.invoke("session.hooks.await_measurement_release"),
                                     "waiting for the first engine's cards");
                const int status = measure(plan, ranks, log, split, reason);
                if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
                    throw PlanFailed("candidate engine failed, see " + log.string());
                Json candidate = load(plan), demand = load(ranks);
                validate_measurement(candidate, demand, plan, ranks, log);
                if (candidate.value("effective_expert_split", "") != split ||
                    candidate.value("expert_split_reason", "") != reason)
                    throw PlanFailed("measurement did not apply proposed ownership");
                const auto moved = score(load(plan.string() + ".proposal"), demand);
                std::cerr << "bc-serve: expert split trial " << split << reason
                          << ", off-card slots/cache tokens " << original.first << "/" << -original.second
                          << " -> " << moved.first << "/" << -moved.second
                          << (moved < original ? ", accepted\n" : ", original retained\n");
                if (moved < original) {
                    measured_split = split;
                    measured_reason = reason;
                    measured_plan = std::move(candidate);
                    rank_demand = std::move(demand);
                    measurement_log = log;
                }
            } catch (const PlanStopped&) {
                throw;
            } catch (const std::exception& e) {
                std::cerr << "bc-serve: WARNING retaining original expert ownership after failed trial: "
                          << e.what() << '\n';
            }
        }
        ownership_settled = true;
        release_measuring_helpers(group, baseline, in, measuring);
        if (!handoff.empty() && complete_file_identity(helper_binary) != helper_identity)
            throw PlanFailed("native v3 helper worker changed during measurement");

        }
        const auto [decoded_plan, decoded_ranks, engine_resident_mib] =
            validate_measurement(measured_plan, rank_demand, plan_path, ranks_path, measurement_log);
        launch.root.require_matches(snapshot.resolution_root());
        const Json after_facts = detect(in.options.sys_root);
        const Resolved after_resolve = resolve(round_options, after_facts, &settings);
        const fs::path after_home = after_resolve.values.at("engine").at("radiance_home").get<std::string>();
        if (fs::canonical(after_home) != frozen_runtime_home)
            throw PlanFailed("native v3 runtime home changed during measurement; refusing to publish its result");
        const Json after_key = plan_key_inputs(
            after_resolve.values, after_facts,
            container_identity(after_resolve.values.at("engine").at("model").get<std::string>()),
            "budgets: default", snapshot);
        if (plan_key(after_key) != plan_key(frozen_key) ||
            engine_identity(engine, frozen_runtime_home) != matched_engine_identity)
            throw PlanFailed("native v3 plan inputs, native snapshot, model or engine build changed during "
                             "measurement; refusing to publish or re-key the result: " +
                             key_differences(frozen_key, after_key));

        const fs::path owner_cache = attempt_dir / "plan-cache";
        const CachedPlan owned = plan_cache_store_owned(
            owner_cache, frozen_key, measured_plan, rank_demand, round_values,
            HostResident{measured_helpers_mib, engine_resident_mib},
            OwnerMeasurementEvidence{attempt_id, verified.sha256});
        if (!owned.owner || owned.owner->attempt_id != attempt_id || owned.key != plan_key(frozen_key))
            throw PlanFailed("native v3 owner cache publication did not return the exact attempt receipt");

        const fs::path measured_manifest = fs::absolute(run_dir) / ("manifest-native-" + attempt_id + ".json");
        const fs::path experiment_file = fs::absolute(run_dir) / "lab-experiment.json";
        const fs::path s8_source = measured_manifest.string() + ".s8-evidence.json";
        NativeWriterRequest final_request = writer_base;
        final_request.host_pool_limit_mib = host_pool_limit_mib;
        final_request.allow_pool_retry = round < kMaxHostPoolChanges;
        final_request.ordinary_host_pool = ordinary_pool;
        final_request.options = round_options;
        if (!handoff.empty()) final_request.options.decisions.emplace_back("handoff.shm", handoff);
        final_request.unmeasured = false;
        final_request.engine_resident_units = engine_units;
        final_request.engine_binary = absolute_engine;
        final_request.plan_cache = owner_cache;
        final_request.expected_plan_key = plan_key(frozen_key);
        final_request.expected_owner_attempt = attempt_id;
        final_request.manifest_name = measured_manifest.filename().string();
        final_request.want_s8_replay_evidence = bool(cache);
        if (in.lab_experiment) {
            // The measured manifest, and only it, carries the schedule: the measuring start ran the production
            // plan. The file is kept in the run directory as the record of what was applied.
            write_atomic(experiment_file, in.lab_experiment->document.dump(2) + "\n");
            final_request.lab_profile = true;
            final_request.experiment = in.lab_experiment->document;
            final_request.experiment_from = "--experiment " + experiment_file.filename().string();
        }
        NativeWriterOutcome finished;
        if (hooks.writer_request)
            require_callback(hooks.writer_request.invoke("session.hooks.writer_request", final_request), "hooks.writer_request");
        try {
            finished = write_native_manifest(final_request);
        } catch (const HostPoolShortage& error) {
            const std::string why = std::string("native v3 measured writer refused its owner receipt: ") + error.what();
            if (predicted) throw HostPoolRefused(why);
            throw PlanFailed(why);
        } catch (const HostLedgerRefused& error) {
            const std::string why = std::string("native v3 measured writer refused its owner receipt: ") + error.what();
            if (predicted) throw HostPoolRefused(why);
            throw PlanFailed(why);
        } catch (const std::exception& error) {
            throw PlanFailed(std::string("native v3 measured writer refused its owner receipt: ") + error.what());
        }
        if (finished.kind == NativeWriterOutcome::Kind::host_kv_off) {
            std::cerr << finished.notes;
            if (!kv_off_sets.empty())
                throw PlanFailed("native v3 host KV tier did not stay off");
            require_retired_transport();
            kv_off_sets = {{"memory.host_kv_mib", 0}};
            carried.reset();  // a carried plan reserved the tier's staging
            round_options.decisions.insert(round_options.decisions.end(), kv_off_sets.begin(), kv_off_sets.end());
            --round;  // not a host-pool change
            continue;
        }
        if (finished.kind == NativeWriterOutcome::Kind::host_pool_change) {
            const int64_t pool = finished.derived_pool_mib;
            if (finished.host_pool_limit_mib) host_pool_limit_mib = finished.host_pool_limit_mib;
            std::cerr << finished.notes;
            if (chose_zero_pool() && pool > 0) {
                drop_zero_pool("the measurement made with it needs " + std::to_string(pool) + " MiB");
                measured_pools = {measuring_pool};
                round = 0;
            }
            if (round == kMaxHostPoolChanges || !measured_pools.insert(pool).second)
                throw PlanFailed("native v3 host pool did not converge (last " + std::to_string(pool) + " MiB)");
            require_retired_transport();
            round_options.decisions = in.options.decisions;
            round_options.decisions.insert(round_options.decisions.end(), kv_off_sets.begin(), kv_off_sets.end());
            round_options.decisions.emplace_back("memory.host_pool_mib", pool);
            measuring_pool = pool;
            predicted = false;
            std::cerr << "plan: native v3 measured inputs need a " << pool
                      << " MiB host pool; measuring with it\n";
            continue;
        }
        if (finished.kind == NativeWriterOutcome::Kind::cache_miss)
            throw PlanFailed("native v3 measured writer found no owner-cache entry for the measuring attempt (key " +
                             finished.plan_key.substr(0, 16) + ")");
        // The measurement has converged (host pool and tier settled): this is the one the experts are derived from.
        if (engine_first_round) {
            // The second measure must still leave room for the experts it reserved, or the plan it sealed would not fit.
            const EngineFirstDerivation again = derive_engine_first(decoded_ranks);
            if (again.reason == EngineFirstReason::derived && again.units < engine_units && !engine_first_refined) {
                // Holding the reserved experts costs the engine room the first measure did not charge (the host pool they need grows).
                // What the remeasure actually holds is a measured fact: reserve that, once; the next measure either holds it or the
                // start falls back to the single-pass plan.
                engine_first_refined = true;
                std::cerr << "plan: engine-first refined engine_units=" << again.units << " (the remeasure held " << again.units
                          << " of the " << engine_units << " reserved); measuring once more with the held count reserved\n";
                engine_units = again.units;
                require_retired_transport();
                round = new_reservation_budget();
                continue;
            }
            if (again.reason != EngineFirstReason::derived || again.units < engine_units)
                throw EngineFirstFallback("the remeasure holds " + std::to_string(again.units) + " engine experts, fewer than the " +
                                          std::to_string(engine_units) + " it reserved");
            const uint64_t owned = finished.built.routed_experts - finished.built.helper_experts;
            for (const auto& gpu : decoded_ranks.gpu) {
                if (const auto slots = measured_expert_slots(gpu); slots && *slots < owned)
                    std::cerr << "warning: engine card " << gpu.bdf << " is short by " << owned - *slots
                              << " expert slots with the KV cache full; those experts may need RAM\n";
            }
        } else if (!carried && !engine_first_done && !handoff.empty()) {
            engine_first_done = true;
            const EngineFirstDerivation room = derive_engine_first(decoded_ranks);
            EngineFirstDerivation first =
                bound_engine_first(room, finished.built.routed_experts, finished.built.helper_experts);
            if (room.units != first.units)
                std::cerr << "plan: engine-first: the engine ranks have room for " << room.units << " experts and the model routes "
                          << finished.built.routed_experts << "; the helpers keep the " << finished.built.helper_experts
                          << " they held\n";
            // The owner planner can check a reservation without starting another measuring
            // engine. If a tail winds up empty, give the heads room to finish filling and
            // the tail one unit, then check once more before paying for a measure.
            std::optional<std::string> unplannable;
            if (first.reason == EngineFirstReason::derived) {
                auto probe_reservation = [&](uint64_t units, std::optional<uint64_t>* retry) -> std::optional<std::string> {
                    NativeWriterRequest probe = draft_request;
                    probe.engine_resident_units = units;
                    const NativeWriterOutcome probed = write_native_manifest(probe);
                    if (probed.kind != NativeWriterOutcome::Kind::built)
                        throw std::runtime_error("the planner did not build an owner map");
                    const Json& spec = probed.built.document.at("spec");
                    const Json& owned = spec.at("plan").at("owner_map").at("helpers");
                    const Json& processes = spec.at("processes").at("helpers");
                    std::vector<HelperExpertRoom> rooms;
                    std::optional<std::string> empty;
                    for (size_t i = 0; i < owned.size(); ++i) {
                        const auto count = owned.at(i).at("count").get<uint64_t>();
                        const Json& helper = processes.at(i);
                        rooms.push_back({helper.at("vram_budget_mib").get<uint64_t>() << 20,
                                         owned.at(i).at("bytes").get<uint64_t>(), count});
                        if (!count && !empty)
                            empty = "helper " + std::to_string(i) + " (" + helper.at("gpu").get<std::string>() +
                                    ") would own no experts";
                    }
                    if (empty && retry)
                        *retry = reduce_engine_reservation(units, probed.built.required_local_experts, rooms);
                    return empty;
                };
                try {
                    std::optional<uint64_t> retry;
                    unplannable = probe_reservation(first.units, &retry);
                    if (retry) {
                        if (const auto still_empty = probe_reservation(*retry, nullptr)) {
                            unplannable = still_empty;
                        } else {
                            std::cerr << "plan: engine-first reduced the reservation from " << first.units << " to " << *retry
                                      << " experts so every helper can start (" << *unplannable
                                      << " at the original reservation)\n";
                            first.units = *retry;
                            unplannable.reset();
                        }
                    }
                } catch (const OwnerPlanRefused& refused) {
                    unplannable = refused.what();
                } catch (const PlanStopped&) {
                    throw;
                } catch (const std::exception& probe_error) {
                    std::cerr << "plan: engine-first: the owner map with " << first.units << " experts reserved could not be planned ("
                              << probe_error.what() << "); measuring as before\n";
                }
            }
            if (unplannable) {
                std::cerr << "plan: engine-first helper_would_be_empty: reserving " << first.units
                          << " experts leaves a helper none (" << *unplannable << "); this measure is the plan\n";
                first = {EngineFirstReason::helper_would_be_empty, 0};
                engine_first_unplannable = *unplannable;
            } else {
                std::cerr << "plan: engine-first " << engine_first_reason_name(first.reason) << " engine_units=" << first.units
                          << (first.reason == EngineFirstReason::derived ? "; measuring once more with them reserved\n"
                                                                        : "; this measure is the plan\n");
            }
            if (first.reason == EngineFirstReason::derived) {
                engine_units = first.units;
                engine_first_round = true;
                require_retired_transport();
                round = new_reservation_budget();
                continue;
            }
        }

        std::cerr << finished.notes;
        write_manifest_file(measured_manifest, finished.built.text);
        if (!finished.s8_replay_source.is_null())
            write_manifest_file(s8_source, finished.s8_replay_source.dump(2) + "\n");
        auto final_snapshot = pin_manifest_file(measured_manifest, v2::PlanUse::serving);
        const auto& final_spec = final_snapshot.parsed.spec;
        if (in.lab_experiment) {
            const auto& experiment = final_spec.experiment;
            const auto forced = experiment && experiment->placement ? experiment->placement->forced : std::nullopt;
            const auto cycle = experiment && experiment->placement ? experiment->placement->epoch_cycle_s : std::nullopt;
            if (in.lab_experiment->trace_level) {
                const auto lanes = experiment && experiment->diagnostics ? experiment->diagnostics->lanes : std::nullopt;
                if (final_spec.intent.service.profile != v2::Profile::kLab || forced || cycle || !lanes ||
                    !lanes->trace_level || uint64_t(*lanes->trace_level) != in.lab_experiment->trace_level)
                    throw PlanFailed("native v3 measured manifest does not carry the requested lane trace");
            } else if (in.lab_experiment->epoch_cycle_s) {
                if (final_spec.intent.service.profile != v2::Profile::kLab || forced || !cycle ||
                    uint64_t(*cycle) != in.lab_experiment->epoch_cycle_s)
                    throw PlanFailed("native v3 measured manifest does not carry the requested epoch cycle period");
            } else if (final_spec.intent.service.profile != v2::Profile::kLab || !forced ||
                uint64_t(forced->steps.size()) * uint64_t(forced->repeat) != in.lab_experiment->transactions)
                throw PlanFailed("native v3 measured manifest does not carry the requested forced placement schedule");
        }
        if (final_spec.intent.model != v.at("engine").at("model").get<std::string>() ||
            final_spec.processes.engine.device.gpus != selected_bdfs)
            throw PlanFailed("native v3 measured serving artifact changed the frozen model or ordered engine devices");
        const auto& draft_host = verified.parsed.spec.resources.host;
        const auto& final_host = final_spec.resources.host;
        // The measuring manifest's host KV tier is a capacity ceiling,
        // not the final number of retained-token bytes. S8 derives that
        // smaller, exact tier from the owned engine KV measurement. The
        // reserve and pool are unchanged; an increased tier still refuses. An
        // auto tier is sized after the measuring run (which held only the
        // probe), so its ceiling is the ledger room S8 has just checked it in.
        if (!in.quality_score) {
            auto ceiling = draft_host;
            if (finished.host_kv_sized) ceiling.kv_mib = final_host.kv_mib;
            if (const auto refusal = v2::require_measured_host_tiers(ceiling, final_host))
                throw PlanFailed("native v3 measured host tiers changed: " + refusal->path + ": " +
                                 refusal->message);
        }
        check_native_helper_roles(final_snapshot.parsed, processes, selected_bdfs, handoff);
        // The engine's rank receipt is the only authority for an auto
        // n-gram tier. Seal its exact RAM/disk/VRAM result; a final
        // artifact must not carry the auto intent through to execution.
        if (settings.ngram_placement == "auto" &&
            (!decoded_ranks.ngram_placement ||
             *decoded_ranks.ngram_placement != v2::kNgramPlacementNames[
                 static_cast<size_t>(final_spec.processes.engine.execution.ngram_placement)]))
            throw PlanFailed("native v3 final n-gram placement differs from measured engine rank receipt");
        if (!native_settings_match(settings, final_spec))
            throw PlanFailed("native v3 measured serving artifact differs from the matched parser's engine settings");
        const fs::path final_home = final_spec.processes.engine.runtime.radiance_home;
        if (fs::canonical(final_home) != frozen_runtime_home ||
            engine_identity(engine, frozen_runtime_home) != matched_engine_identity ||
            (!handoff.empty() && complete_file_identity(helper_binary) != helper_identity))
            throw PlanFailed("native v3 measured serving artifact changed the frozen runtime home or engine build");
        if (!final_spec.plan.engine_memory)
            throw PlanFailed("native v3 measured serving artifact has no engine memory receipt");
        // The manifest cache_key is the serving-contract key recomputed by read_manifest(). It is
        // intentionally distinct from the operational owner-cache key used for this measurement.
        if (v2::encode(final_spec.plan.engine_memory->expected) != owned.plan_json ||
            final_spec.plan.engine_memory->model_identity != frozen_key.at("model").get<std::string>() ||
            final_spec.plan.engine_memory->engine_identity != matched_engine_identity ||
            !final_spec.plan.resource_inputs ||
            final_spec.plan.resource_inputs->resident_other_bytes != decoded_ranks.resident_other_bytes)
            throw PlanFailed("native v3 measured serving artifact changed the owner plan or frozen model/build identities");
        if (cache) {
            const auto current =
                named_cache(in, native_inspection, resolve(in.options, after_facts, &settings), after_facts, engine, helper_binary,
                                run_dir, &snapshot);
            if (!current || current->key != cache->key)
                throw PlanFailed("native v3 static inputs changed during measurement; refusing named cache publication");
            if (!fs::is_regular_file(s8_source) || fs::is_symlink(s8_source))
                throw PlanFailed("native v3 measured writer did not publish ordinary S8 replay evidence");
            StoredManifestIndex entry{
                cache->key, measured_manifest.filename().string(), final_snapshot.file_identity, cache->model_digest,
                complete_file_identity(s8_source),
                StoredManifestIndex::NativeMeasurement{attempt_id, owned.owner_sha256}};
            entry.input_digests = cache->inputs;
            write_stored_index(measured_manifest.string() + ".replay-index.json", entry);
            if (!cache->index.empty()) {
                try {   // the store is for later starts: it never fails this one
                    publish_stored_measurement(cache->index, entry, measured_manifest);
                    // The first pool of a later measurement, nothing else (RSC51). A trial arm does not overwrite
                    // the terms of the served layout.
                    if (!in.quality_score && !in.auto_calibrate && final_spec.plan.resource_inputs) {
                        try {
                            write_pool_terms(pool_terms_path(in.work_root, in.named_config),
                                             {cache->model_digest, final_spec.plan.resource_inputs->host_embedding_bytes,
                                              final_spec.plan.resource_inputs->staging_bytes});
                        } catch (const std::exception& unwritten) {
                            std::cerr << "bc-serve: WARNING the host pool terms could not be stored (" << unwritten.what() << ")\n";
                        }
                    }
                } catch (const std::exception& unstored) {
                    std::cerr << "bc-serve: WARNING the measurement could not be stored (" << unstored.what()
                              << "); this start goes on, the store is unchanged\n";
                }
            }
        }
        out.manifest = measured_manifest;
        out.stored_sha256 = std::move(final_snapshot.sha256);
        out.pinned_manifest = std::move(final_snapshot.pinned);
        out.admitted = std::make_shared<const v2::Manifest>(final_snapshot.parsed);
        {
            const EngineInputs inputs = engine_inputs(final_snapshot.parsed, false);
            out.config = inputs.config;
            out.admission = inputs.admission;
            out.argv = engine_argv(absolute_engine, inputs);
        }
        out.helpers = helper_starts({processes, after_facts}, frozen_runtime_home, helper_binary,
                                    final_snapshot.parsed, false);
        out.runner_visibility = runner_visibility({processes, after_facts}, frozen_runtime_home, final_snapshot.parsed);
        for (const auto& helper : final_snapshot.parsed.spec.processes.helpers)
            if (!out.runner_visibility.empty()) out.runner_cards.push_back(helper.gpu);
        out.native_helper_resident_mib = measured_helpers_mib;
        out.handoff_shm = handoff;
        out.summary["plan_measurement_attempt"] = attempt_id;
        if (!engine_first_unplannable.empty()) out.summary["engine_first_unplannable"] = engine_first_unplannable;
        if (carried) {
            out.summary["plan_carried_from"] = carried->provenance();
            if (cache) out.reused_store = cache->index;   // the engine's plan check can still refuse it
        }
        out.summary["manifest_digest"] = final_snapshot.parsed.metadata.content_digest;
        if (in.lab_experiment) {
            out.forced_transactions = in.lab_experiment->transactions;
            out.epoch_cycle_s = in.lab_experiment->epoch_cycle_s;
            out.trace_level = in.lab_experiment->trace_level;
            out.summary["lab_experiment"] = {{"file", experiment_file.string()},
                                             {"transactions", in.lab_experiment->transactions},
                                             {"trace_level", in.lab_experiment->trace_level}};
        }
        lap("measure");
        out.plan_reuse = plan_reuse_json(reuse);
        out.phase_ms = phases;
        return out;
    } catch (const PlanStopped&) {
        throw;
    } catch (const HelperBudgetChanged& changed) {
        // Once a start: the record now caps the derived budgets, which are part of the plan's inputs.
        std::cerr << "plan: " << changed.what() << "; planning again\n";
        budget_replanned = true;
        require_retired_transport();
        const Json fresh = detect(round_options.sys_root);
        const Resolved replanned = resolve(in.options, fresh, &settings);
        processes = replanned.manifest.at("process_helpers");  // each carries its budget
        initial_key = plan_key_inputs(replanned.values, fresh, initial_key.at("model").get<std::string>(),
                                      "budgets: default", snapshot);
        if (cache)  // the named store's key holds the budgets too
            cache = named_cache(in, native_inspection, replanned, fresh, engine, helper_binary, run_dir, &snapshot);
        carried.reset();
        --round;  // not a host-pool change
    } catch (const std::exception& refused) {
        if (predicted && dynamic_cast<const HostPoolRefused*>(&refused)) {
            std::cerr << "plan: the predicted host pool was refused (" << refused.what()
                      << "); measuring with the configured one\n";
            require_retired_transport();
            restart_with_pool(initial_pool);   // once a start: nothing sets `predicted` again
            round = -1;
            continue;
        }
        if (engine_first_round) {
            // The remeasure with experts reserved failed: this start must not do worse than the single pass it replaces.
            const EngineFirstReason why = dynamic_cast<const EngineFirstFallback*>(&refused)
                                              ? EngineFirstReason::room_shrank : EngineFirstReason::measure_refused;
            std::cerr << "bc-serve: WARNING engine_first_fallback reason=" << engine_first_reason_name(why) << " ("
                      << refused.what() << "); this start measures the single-pass plan\n";
            engine_units = 0;
            engine_first_round = false;
            require_retired_transport();   // a transport that is still up cannot be measured over: the start is refused
            // The single-pass plan converges its host pool from the configured one, as a start without the second measure does.
            restart_with_pool(initial_pool);
            round = -1;   // the single-pass start has its own host-pool budget; the engine-first round is never repeated
            continue;
        }
        if (!carried || (power_asked && !power_admitted))
            throw;   // not about the stored measurement
        // Nothing was started for a carried plan: this same start measures. The stored entry stays until a new
        // measurement replaces it, so a refusal that was only about today's room costs nothing.
        reuse.outcome = PlanReuseOutcome::carried_plan_unusable;
        reuse.detail = refused.what();
        std::cerr << "bc-serve: WARNING the stored measurement was refused (" << refused.what()
                  << "); this start measures, the stored entry stays until that replaces it\n";
        carried.reset();
        engine_units = 0;
        engine_first_done = false;   // this start now measures, and derives its own reservation
        round_options = in.options;
        kv_off_sets.clear();
        restart_with_pool(initial_pool);
        round = -1;
    }
    }
    throw PlanFailed("native v3 host pool did not converge");
}

static EngineStart replay_stored_manifest(const EnginePlanInputs& given, const fs::path& run_dir,
                                          const Hooks& hooks, const NativeReplayAdmission* expected_native) {
    if (!hooks.admit_power || !hooks.wait)
        throw PlanFailed("replay: missing required durable power admission or owner stop gate");
    if (given.stored_manifest.empty())
        throw PlanFailed("replay: no stored manifest file");
    if (given.lab_experiment)
        throw PlanFailed("replay: a lab experiment needs a fresh plan; a stored manifest is production-only");
    const fs::path stored = fs::absolute(given.stored_manifest);
    if (!fs::is_regular_file(stored) || fs::file_size(stored) > 16ULL * 1024ULL * 1024ULL)
        throw PlanFailed("replay: manifest must be an existing bounded regular file");
    const std::string bytes = read_manifest_file(stored);
    const Json source = Json::parse(bytes, nullptr, false);
    const auto verified = v2::read_manifest(bytes, stored.string(), v2::PlanUse::serving);
    if (!verified)
        throw PlanFailed(v2::render_human("bc-serve replay", verified.error()));
    const auto& m = verified.value();
    const auto native = v2::native_config_view(m);
    if (!native)
        throw PlanFailed("replay: the stored manifest has no admitted native YAML snapshot");
    const std::optional<NativeConfigSnapshot> native_snapshot = NativeConfigSnapshot::admitted(
        std::string(native->yaml_utf8), std::string(native->identity.sha256),
        std::string(native->identity.resolution_root));
    if (expected_native && expected_native->snapshot.manifest_field() != native_snapshot->manifest_field())
        throw PlanFailed("replay: stored native snapshot differs from the named start");
    if (given.native_admission &&
        fs::canonical(given.native_admission->resolution_root) != native_snapshot->resolution_root())
        throw PlanFailed("replay: requested resolution root differs from the stored native snapshot");
    const fs::path home = m.spec.processes.engine.runtime.radiance_home;
    const fs::path native_runtime_home = fs::canonical(home);
    const fs::path engine =
        given.engine_binary.empty() ? home.parent_path() / "bin" / "radiance" : given.engine_binary;
    const fs::path helper_binary =
        given.helper_binary.empty() ? home / "helpers" / "r3_moe_worker" : given.helper_binary;
    if (::access(engine.c_str(), X_OK) != 0 ||
        (!m.spec.processes.helpers.empty() && ::access(helper_binary.c_str(), X_OK) != 0))
        throw PlanFailed("replay: matching engine/helper binaries must be executable");
    if (!m.spec.processes.helpers.empty() &&
        fs::canonical(helper_binary) != fs::canonical(native_runtime_home / "helpers" / "r3_moe_worker"))
        throw PlanFailed("replay: native v3 helpers must use the worker that the measured writer verifies");
    const fs::path own_home = given.self.parent_path().parent_path();
    const fs::path own_engine = own_home.parent_path() / "bin" / "radiance";
    if (given.self.parent_path().filename() == "bin" && own_home.filename() == "radiance_home" &&
        fs::exists(own_engine) &&
        (fs::weakly_canonical(home) != fs::weakly_canonical(own_home) ||
         fs::weakly_canonical(engine) != fs::weakly_canonical(own_engine) ||
         (!m.spec.processes.helpers.empty() &&
          fs::weakly_canonical(helper_binary) != fs::weakly_canonical(own_home / "helpers" / "r3_moe_worker"))))
        throw PlanFailed("replay: the engine, helper and runtime home must belong to this bc-serve build");

    EnginePlanInputs in = given;
    in.options.run_dir = run_dir;
    if (in.options.model_root.empty())
        in.options.model_root = native_snapshot->resolution_root();
    const std::string name = m.spec.intent.layout;
    in.named_config = name;
    if (!in.options.inspected)   // replay reads the admitted bytes, not a file on disk
        in.options.inspected = inspect_config_snapshot(
            engine, *native_snapshot, name, fs::path(name + ".yaml"), native_runtime_home, in.options.sys_root, hooks,
            given.native_admission ? given.native_admission->runtime_overrides : Env{});
    std::string source_name;
    ReplayEvidence evidence;
    std::optional<NamedCache> attestation;
    std::optional<Resolved> current_config;
    std::shared_ptr<const NativeEngineLaunch> native_launch;
    if (!in.options.inspected)
        throw PlanFailed("replay: the admitted YAML was not read");
    in.options.configs.clear();   // the admitted YAML bytes are the one source
    if (!session_string(in.options, "layout", "name"))
        in.options.decisions.emplace_back("layout.name", name);
    if (m.spec.handoff) {
        const std::string shm = m.spec.handoff->transport.shm;
        if (shm.rfind("/r3-serve-", 0) != 0 || shm.size() > 220U)
            throw PlanFailed("replay: stored helper shared-memory name is not owner-scoped");
    }
    // The original operator/config/variant inputs must be reconstructed
    // identically on first write and replay. A prior run's transport and
    // S8 allocations are authenticated artifacts, never operator inputs.
    const Json fresh = detect(in.options.sys_root);
    Resolved resolved = resolve(in.options, fresh);
    // What is on disk now; compared again before the children start.
    const std::string build_at_admission = engine_identity(engine, native_runtime_home);
    const std::string helper_at_admission =
        m.spec.processes.helpers.empty() ? std::string{} : complete_file_identity(helper_binary);
    const auto& e = resolved.values.at("engine");
    if (fs::canonical(e.at("radiance_home").get<std::string>()) != native_runtime_home)
        throw PlanFailed("replay: native runtime home differs from the current configuration");
    const auto bdfs = resolved.values.at("layout").at("engine_cards").get<std::vector<std::string>>();
    const auto selected = engine_visibility(native_runtime_home, bdfs, fresh);
    native_launch = expected_native ? expected_native->launch : prepare_native_launch(
        native_snapshot->resolution_root(), native_runtime_home, selected,
        given.native_admission ? given.native_admission->runtime_overrides : Env{}, in.options.sys_root);
    native_launch->root.require_matches(native_snapshot->resolution_root());
    for (const auto& [key, value] : selected)
        if (native_launch->environment.at(key) != value)
            throw PlanFailed("replay: ordered native rank visibility changed during admission");
    const auto report = expected_native ? expected_native->inspection : inspect_native_config(
        engine, *native_snapshot, native_launch->environment, hooks, native_launch->root.descriptor());
    if (in.step_phase_trace && !report.step_phase_trace)
        throw PlanFailed("step-phase trace requires the radiance-diag source (rad0055)");
    reconcile_native_config(report, *native_snapshot, native_runtime_home, e.at("model").get<std::string>(),
                            bdfs, e.at("tp").get<int>());
    if (!native_settings_match(report.settings, m.spec))
        throw PlanFailed("replay: native parser settings differ from the stored engine inputs");
    resolved = resolve(in.options, fresh, &report.settings);
    const Json definitions = load_layouts(in.options);
    source_name = definitions.at("source").value(name, "");
    if (definitions.at("kind").value(name, "") != "config")
        throw PlanFailed(
            "replay: only a current RSC12 named config is eligible for stored-manifest replay");

    const std::string expected_profile = "production";
    const std::string stored_profile =
        source.at("spec").at("intent").at("service").at("profile").get<std::string>();
    if (expected_profile != stored_profile)
        throw PlanFailed("replay: only a production manifest can be replayed");
    ManifestInputs draft;
    draft.resolved = resolved;
    if (!report.settings.max_context) {
        // No max-model-len in the YAML: the stored length is the measured one, so the draft that is compared with the
        // stored manifest carries it (RSC42).
        NativeEngineSettings sealed = report.settings;
        sealed.max_context = static_cast<uint32_t>(m.spec.intent.service.max_context_tokens);
        draft.resolved = resolve(in.options, fresh, &sealed);
    }
    draft.native_config = native_snapshot;
    draft.profile = expected_profile;
    draft.instance_id = new_instance_id();
    draft.producer_sha256 = file_sha256(given.self);
    draft.calibration_cache = in.options.calibration_cache;
    draft.calibration_refusal = in.options.calibration_refusal;
    // The sealed plan may reserve experts on the engine ranks (RUM36); the reconstruction carries the same number.
    draft.engine_resident_units = m.spec.handoff ? static_cast<uint64_t>(
                                                       m.spec.handoff->placement.engine_resident_units.value_or(0))
                                                 : uint64_t{0};
    if (report.x_bigcherry.power_profile() != m.spec.intent.power.profile)
        throw ReplayFailed(ReplayRefusal::execution_projection,
                           "replay: the config selects a different power profile than the stored manifest");
    draft.s10.power_profile = m.spec.intent.power.profile;
    draft.s10.power_rules = selected_power_rules(report.power_profiles, m.spec.intent.power.profile);
    if (!expected_native)   // a start that came here from the named store has logged it
        log_power_profile(report);
        announce_limits(report, hooks);
    // This start's own request. A stored plan that chose otherwise differs and is refused here; its measurement is
    // then sealed again with this start's power plan.
    draft.s10.power_apply = in.power.apply;
    draft.s10.power_evidence = given.power.evidence;
    draft.s10.power_evidence.site_overrides = report.power_site;
    draft.s10.now_unix_s = static_cast<int64_t>(std::time(nullptr));
    draft.s10.calibration_records = Json::array();
    if (source.at("spec").contains("experiment"))
        throw PlanFailed(
            "replay: lab experiment requires RSC12 static input-key verification, not available here");
    const BuiltManifest draft_manifest = build_manifest(draft);

    evidence.model_identity = container_identity(m.spec.intent.model);
    evidence.fresh_facts = fresh;
    evidence.effective_spec = draft_manifest.document.at("spec");
    // The unmeasured draft still has the session's derived heat.live.
    // Match the measured writer before comparing telemetry. Measured policy
    // and calibration consumers are known only from the stored placement.
    if (m.spec.handoff && evidence.effective_spec.contains("handoff")) {
        const auto& placement = source.at("spec").at("handoff").at("placement");
        Json provenance = Json::object();
        drop_unconsumed_histogram(evidence.effective_spec, provenance, draft.resolved.provenance,
                                  learned_placement_on(draft.resolved) || placement.contains("live_policy") ||
                                      placement.contains("live_calibration"));
    }
    evidence.live_moves = live_moves_on(resolved);
    attestation = named_cache(in, report, resolved, fresh, engine, helper_binary, stored.parent_path(),
                              &*native_snapshot);
    // The live checks compare the context length (S8's scope), so they read the draft's: the stored one when the YAML
    // states none. The attestation key above stays on the authored state.
    current_config = draft.resolved;
    const Json& facts = evidence.fresh_facts;
    const ReplayResult checked = authenticate_replay(bytes, stored.string(), evidence,
                                                     CalibrationVerification::require_fresh_measured_s8);
    if (const auto* error = std::get_if<ReplayError>(&checked))
        throw ReplayFailed(error->reason, v2::render_human("bc-serve replay", error->detail));
    const auto& accepted = std::get<v2::Manifest>(checked);
    std::optional<StoredManifestIndex> bound;
    if (attestation) {
        const fs::path sidecar = stored.string() + ".replay-index.json";
        if (!fs::is_regular_file(sidecar) || fs::is_symlink(sidecar))
            throw ReplayFailed(
                ReplayRefusal::missing_gate,
                "replay: the original manifest has no durable RSC12 static identity attestation");
        try {
            bound = read_stored_index(sidecar);
        } catch (const std::exception& e) {
            throw ReplayFailed(ReplayRefusal::bytes_or_digest,
                               std::string("replay: stored attestation is corrupt: ") + e.what());
        }
        if (bound->manifest_filename != stored.filename().string() ||
            bound->digest != complete_file_identity_bytes(bytes))
            throw ReplayFailed(ReplayRefusal::bytes_or_digest,
                               "replay: stored attestation no longer binds the original manifest bytes");
        if (bound->model_digest.empty() || bound->model_digest != attestation->model_digest)
            throw ReplayFailed(ReplayRefusal::model,
                               "replay: complete model artifact bytes no longer match the original");
        if (bound->key != attestation->key)
            throw ReplayFailed(
                ReplayRefusal::execution_projection,
                "replay: RSC12 static resolution key changed (config, inputs, calibration or power)");
    }
    uint64_t native_helper_resident_mib = 0;
    if (!bound || !bound->native_measurement || !current_config)
        throw ReplayFailed(ReplayRefusal::missing_gate,
                           "replay: native v3 requires the manifest-bound owner measurement");
    const auto& receipt = *bound->native_measurement;
    const auto& current = current_config->values;
    check_native_helper_roles(accepted, current_config->manifest.at("process_helpers"),
                              current.at("layout").at("engine_cards").get<std::vector<std::string>>(),
                              accepted.spec.handoff ? accepted.spec.handoff->transport.shm : std::string{});
    // The attestation binds the static selection; the owner entry it names holds what was measured.
    const CarriedLoad measured = load_carried_measurement(stored);
    if (!measured.carried || measured.carried->attempt != receipt.attempt_id ||
        v2::encode(accepted.spec.plan.engine_memory->expected) != measured.carried->plan_json ||
        (measured.carried->resident.helpers_mib > 0) !=
            (!accepted.spec.processes.helpers.empty() && !helpers_in_engine(accepted)) ||
        !accepted.spec.plan.resource_inputs)
        throw ReplayFailed(ReplayRefusal::bytes_or_digest,
                           "replay: native owner measurement no longer matches the exact final manifest" +
                               (measured.carried ? std::string{} : " (" + measured.reason + ")"));
    native_helper_resident_mib = measured.carried->resident.helpers_mib;
    const auto ranks = decode_engine_rank_demand(measured.carried->rank_demand, accepted.spec.processes.engine.device.gpus,
                                                 "stored native owner rank demand");
    const auto plan = decode_engine_plan(measured.carried->plan_json, "stored native owner plan");
    if (accepted.spec.plan.resource_inputs->resident_other_bytes != ranks.resident_other_bytes ||
        plan.vram.cards.size() != ranks.gpu.size())
        throw ReplayFailed(ReplayRefusal::bytes_or_digest,
                           "replay: native owner resident or rank facts differ from the final manifest");
    for (size_t i = 0; i < ranks.gpu.size(); ++i)
        if (plan.vram.cards[i].free != ranks.gpu[i].claimable_bytes)
            throw ReplayFailed(ReplayRefusal::bytes_or_digest,
                               "replay: native owner rank facts disagree with the measured plan");
    v2::P1LiveRoom room{};
    if (given.replay_live_room) {
        room = given.replay_live_room.require("session.replay.live_room", accepted, facts);
    } else {
        const auto measured = measure_session_live_room(accepted, facts, in.options.sys_root);
        if (!measured)
            throw PlanFailed(v2::render_human("bc-serve replay room", measured.error()));
        room = measured.value();
    }
    if (const auto error = check_replay_live_room(accepted, facts, room))
        throw PlanFailed(v2::render_human("bc-serve replay room", *error));
    // Production never substitutes the unmeasured RSC12 draft for S8.
    // The original native P1 and raw P2 records were published by the
    // strict measured writer. Requalify them against current scope/time
    // BEFORE pinning/admitting any GPU child.
    if (!current_config || !bound || bound->s8_digest.empty())
        throw ReplayFailed(ReplayRefusal::calibration, "replay: current RSC12 scope or S8 evidence is missing");
    const StoredS8Evidence issued = [&] {
        try {
            return read_stored_s8_evidence(stored.string() + ".s8-evidence.json",
                                          accepted.metadata.content_digest, bound->s8_digest);
        } catch (const std::exception& error) {
            throw ReplayFailed(ReplayRefusal::calibration, error.what());
        }
    }();
    const v2::Status renewed = verify_stored_s8(accepted, *current_config, facts, room, issued,
                                                static_cast<int64_t>(std::time(nullptr)));
    if (renewed)
        throw ReplayFailed(ReplayRefusal::calibration, v2::render_human("bc-serve replay S8", *renewed));

    // Preserve the operator's original file as immutable input evidence;
    // hand every child only the authenticated sealed bytes, never that name.
    auto pinned = std::make_shared<PinnedManifest>(bytes);
    const auto pinned_read = v2::load_manifest(pinned->path(), v2::PlanUse::serving);
    if (!pinned_read || pinned_read.value().metadata.content_digest != accepted.metadata.content_digest)
        throw ReplayFailed(ReplayRefusal::bytes_or_digest,
                           "replay: sealed handoff does not match admitted manifest bytes");
    EngineStart out;
    out.manifest = stored;
    out.stored_sha256 = sha256_hex(bytes);
    out.pinned_manifest = std::move(pinned);
    out.admitted = std::make_shared<const v2::Manifest>(accepted);
    out.port = int(accepted.spec.processes.engine.server.port);
    {
        const EngineInputs inputs = engine_inputs(accepted, false);
        out.config = inputs.config;
        out.admission = inputs.admission;
        out.argv = engine_argv(engine, inputs);
    }
    std::string ordinals, hip_ordinals;
    for (size_t i = 0; i < accepted.spec.processes.engine.device.gpus.size(); ++i) {
        const std::string& bdf = accepted.spec.processes.engine.device.gpus[i];
        const Json* gpu = nullptr;
        for (const auto& g : facts.at("gpus"))
            if (g.at("bdf") == bdf)
                gpu = &g;
        if (!gpu)
            throw PlanFailed("replay: engine BDF vanished after live admission: " + bdf);
        ordinals += (i ? "," : "") + std::to_string(gpu->at("hip_ordinal").get<int>());
        hip_ordinals += (i ? "," : "") + std::to_string(i);
    }
    out.runtime = {{"RADIANCE_HOME", home.string()},
                   {"ROCR_VISIBLE_DEVICES", ordinals},
                   {"HIP_VISIBLE_DEVICES", hip_ordinals}};
    out.argv.front() = fs::absolute(engine).string();
    out.native_launch = std::move(native_launch);
    out.native_launch->root.require_matches(native_snapshot->resolution_root());
    out.native_helper_resident_mib = native_helper_resident_mib;
    if (fs::canonical(home) != native_runtime_home ||
        engine_identity(engine, native_runtime_home) != build_at_admission)
        throw PlanFailed("replay: engine or runtime build changed during admission");
    if (!helper_at_admission.empty() && complete_file_identity(helper_binary) != helper_at_admission)
        throw PlanFailed("replay: native helper build changed during admission");
    out.helpers = helper_starts({current_config->manifest.at("process_helpers"), facts}, native_runtime_home,
                                fs::absolute(helper_binary), accepted, false);
    out.runner_visibility = runner_visibility({current_config->manifest.at("process_helpers"), facts}, native_runtime_home, accepted);
    for (const auto& helper : accepted.spec.processes.helpers)
        if (!out.runner_visibility.empty()) out.runner_cards.push_back(helper.gpu);
    if (accepted.spec.handoff) {
        out.handoff_shm = accepted.spec.handoff->transport.shm;
        if (!hooks.selected_segment)
            throw PlanFailed("replay: native v3 helpers require an owner-held segment");
        require_callback(hooks.selected_segment.invoke("session.hooks.selected_segment", out.handoff_shm),
                         "replay handoff namespace");
    }
    out.summary = {{"config", name},
                   {"source", source_name},
                   {"model", accepted.spec.intent.model},
                   {"engine", engine.string()},
                   {"engine_cards", accepted.spec.processes.engine.device.gpus},
                   {"helper_cards", source.at("spec").at("processes").at("helpers")},
                   {"manifest_digest", accepted.metadata.content_digest},
                   {"replay", true}};
    for (auto key : {"host-pool-mib", "host-kv-mib", "checkpoint-slots", "host-reserve-mib"})
        if (report.x_bigcherry.memory.contains(key))
            out.summary["requested_memory"][key] = report.x_bigcherry.memory.at(key);
    out.summary["native_scheduler"] = {{"snapshot_sha256", report.snapshot_sha256},
                                       {"parsed", report.receipt.at("engine").at("scheduler")}};
    out.summary["plan_measurement_attempt"] = bound->native_measurement->attempt_id;
    // Replay starts no writer or measuring child. The owner admits power
    // durably before the serving engine can be forked.
    require_callback(hooks.admit_power.invoke("session.hooks.admit_power", out.pinned_manifest->path(),
                                              accepted, v2::PlanUse::serving),
                     "stored manifest power admission");
    return out;
}

EngineStart replay_stored_manifest(const EnginePlanInputs& given, const fs::path& run_dir,
                                   const Hooks& hooks) {
    return replay_stored_manifest(given, run_dir, hooks, nullptr);
}

// `bc-serve helper-exec MANIFEST ROLE [--measuring] -- WORKER [ARGS...]`: for the lab scripts that run one helper alone
// (replays, sweeps, profiling). It does what the owner does for a helper, no more: read the manifest, take the role's
// typed settings, seal them in a memfd and exec the worker with --settings-fd. The worker never opens a manifest.
int helper_exec_command(int argc, char** argv) {
    // argv: bc-serve helper-exec MANIFEST ROLE [--measuring] -- WORKER ARGS...
    int i = 2;
    if (argc < i + 4) {
        std::fprintf(stderr, "usage: bc-serve helper-exec MANIFEST helperN [--measuring] -- WORKER [ARGS...]\n");
        return 2;
    }
    const fs::path manifest_path = argv[i++];
    const std::string role = argv[i++];
    bool measuring = false;
    if (i < argc && std::strcmp(argv[i], "--measuring") == 0) {
        measuring = true;
        ++i;
    }
    if (i >= argc || std::strcmp(argv[i], "--") != 0 || i + 1 >= argc) {
        std::fprintf(stderr, "bc-serve helper-exec: the worker command follows --\n");
        return 2;
    }
    ++i;
    auto manifest = v2::load_manifest(manifest_path, measuring ? v2::PlanUse::measuring : v2::PlanUse::serving);
    if (!manifest) {
        std::fputs(v2::render_human("bc-serve helper-exec", manifest.error()).c_str(), stderr);
        return v2::exit_code_of(manifest.error());
    }
    auto settings = helper_settings(manifest.value(), role);
    if (!settings) {
        std::fputs(v2::render_human("bc-serve helper-exec", settings.error()).c_str(), stderr);
        return v2::exit_code_of(settings.error());
    }
    settings.value().measuring = measuring;
    PinnedManifest sealed(helper_settings_to_json(settings.value()).dump());
    const int flags = ::fcntl(sealed.descriptor(), F_GETFD);
    if (flags < 0 || ::fcntl(sealed.descriptor(), F_SETFD, flags & ~FD_CLOEXEC) != 0) {
        std::fprintf(stderr, "bc-serve helper-exec: cannot hand the settings descriptor to the worker\n");
        return 2;
    }
    const std::string fd_text = std::to_string(sealed.descriptor());
    std::vector<char*> args{argv[i], const_cast<char*>("--settings-fd"), const_cast<char*>(fd_text.c_str()),
                            const_cast<char*>("--role"), const_cast<char*>(role.c_str())};
    for (int k = i + 1; k < argc; ++k) args.push_back(argv[k]);
    args.push_back(nullptr);
    ::execv(args[0], args.data());
    std::fprintf(stderr, "bc-serve helper-exec: cannot start %s: %s\n", args[0], std::strerror(errno));
    return 2;
}


} // namespace bc::serving::session
