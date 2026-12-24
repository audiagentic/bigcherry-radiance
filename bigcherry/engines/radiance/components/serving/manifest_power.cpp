#include "manifest_power.h"
#include "manifest_writer.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <utility>

#include <nlohmann/json.hpp>

namespace bc::serving::session {
namespace {
using Code = v2::ConfigErrorCode;
v2::ConfigError refusal(std::string reason) {
    return v2::make_error(Code::admission_refused, "session.power", std::move(reason));
}
v2::Result<std::vector<power::SelectedGpu>> selection(const v2::Manifest& manifest) {
    std::vector<power::SelectedGpu> result;
    std::set<std::string> unique;
    for (const auto& device : manifest.spec.processes.engine.device.gpus) {
        auto pci = power::PciAddress::parse(device);
        if (!pci)
            return pci.error();
        if (!unique.insert(pci.value().value).second)
            return refusal("engine and helpers must have distinct PCI addresses");
        result.push_back({power::Role{}, std::move(pci.value())});
    }
    if (result.empty())
        return refusal("no engine PCI addresses");
    for (size_t index = 0; index < manifest.spec.processes.helpers.size(); ++index) {
        const auto& helper = manifest.spec.processes.helpers[index];
        const auto expected = "helper" + std::to_string(index);
        if (helper.role != expected)
            return refusal("helper role is not in manifest order: " + helper.role);
        auto role = power::Role::parse(helper.role);
        auto pci = power::PciAddress::parse(helper.gpu);
        if (!role)
            return role.error();
        if (!pci)
            return pci.error();
        if (!unique.insert(pci.value().value).second)
            return refusal("engine and helpers must have distinct PCI addresses");
        result.push_back({role.value(), std::move(pci.value())});
    }
    return result;
}
bool same_policy(const power::PowerPlan& x, const power::PowerPlan& y) {
    if (x.mode != y.mode || x.profile != y.profile || x.profile_digest.value != y.profile_digest.value ||
        x.devices.size() != y.devices.size())
        return false;
    for (size_t i = 0; i < x.devices.size(); ++i) {
        const auto& a = x.devices[i];
        const auto& b = y.devices[i];
        if (!(a.device.role == b.device.role) || !(a.device.pci == b.device.pci) ||
            a.tuning.voltage_offset != b.tuning.voltage_offset ||
            a.tuning.shader_ceiling != b.tuning.shader_ceiling ||
            a.tuning.shader_offset != b.tuning.shader_offset ||
            a.tuning.memory_ceiling != b.tuning.memory_ceiling || a.tuning.board_cap != b.tuning.board_cap)
            return false;
    }
    return true;
}
} // namespace

ManifestPower::ManifestPower(power::Hardware& hardware, power::Records& records, power::Sensor& sensor,
                             power::SessionPower::Predicate owner, std::string workload)
    : hardware_(hardware), records_(records), sensor_(sensor), owner_(std::move(owner)),
      workload_(std::move(workload)) {}

v2::Status ManifestPower::begin(const v2::Manifest& manifest, v2::PlanUse use) {
    if (transaction_)
        return refusal("power was already bound to a session manifest");
    (void)use;
    const auto selected = selection(manifest);
    if (!selected)
        return selected.error();
    const auto plan = power::bind(manifest, selected.value());
    if (!plan)
        return plan.error();
    // Whether to apply was decided once, by the S10 plan (the profile's default_mode or --allow-power-apply); the owner lock,
    // the probe ranges and the readback still gate every write.
    for (const auto& bdf : manifest.spec.processes.engine.device.gpus) {
        const auto pci = power::PciAddress::parse(bdf);
        if (!pci)
            return pci.error();
        engine_.push_back(pci.value());
    }
    bound_ = plan.value();
    // Each owner execution owns exactly one durable power transaction and
    // receipt. The authenticated instance id names the immutable origin only.
    execution_ = PowerExecution{"power-" + new_instance_id(), manifest.metadata.instance_id};
    transaction_ = std::make_unique<power::SessionPower>(plan.value(), execution_->run_id, hardware_, records_,
                                                         owner_, [this] { return verified_exit_; });
    transaction_->set_workload(workload_);
    return transaction_->begin();
}

v2::Status ManifestPower::verify_serving(const std::filesystem::path& manifest) {
    if (!transaction_ || !bound_)
        return refusal("serving manifest appeared before authenticated power admission");
    const auto authenticated = v2::load_manifest(manifest, v2::PlanUse::serving);
    if (!authenticated)
        return authenticated.error();
    const auto selected = selection(authenticated.value());
    if (!selected)
        return selected.error();
    const auto plan = power::bind(authenticated.value(), selected.value());
    if (!plan)
        return plan.error();
    if (!same_policy(*bound_, plan.value()))
        return refusal("measured serving manifest changed admitted power profile, settings or ordered BDFs");
    return std::nullopt;
}

v2::Status ManifestPower::capture(power::WindowPhase phase) {
    if (!transaction_)
        return refusal("GFXOFF capture requested before power admission");
    if (phase == power::WindowPhase::no_process) {
        floor_.clear();
        for (const auto& pci : engine_) {
            const auto window = sensor_.measure(pci, phase, 3U);
            if (window)
                floor_.push_back(window.value());
            else
                floor_.push_back(std::nullopt); // advisory sensor failure, never substitute a healthy floor
        }
        return std::nullopt;
    }
    for (size_t i = 0; i < engine_.size(); ++i) {
        const auto loaded = sensor_.measure(engine_[i], phase, 3U);
        const std::optional<power::Window> idle =
            loaded ? std::optional<power::Window>{loaded.value()} : std::nullopt;
        const auto previous = i < floor_.size() ? floor_[i] : std::optional<power::Window>{};
        if (auto error = transaction_->report_gfxoff(power::evaluate(previous, idle)))
            return error; // receipt persistence is mandatory, unlike unavailable sensor data
    }
    return std::nullopt;
}

void ManifestPower::children_verified() noexcept {
    verified_exit_ = true;
}
v2::Status ManifestPower::finish() {
    if (!transaction_)
        return refusal("power restoration requested without a transaction");
    return transaction_->finish();
}
} // namespace bc::serving::session
