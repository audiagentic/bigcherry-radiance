#include "power_qualification.h"

namespace bc::serving::power {
namespace {
constexpr std::pair<const char*, ControlId> kControls[] = {{"vddgfx_offset_mv", ControlId::voltage},
                                                           {"sclk_max_mhz", ControlId::shader},
                                                           {"mclk_max_mhz", ControlId::memory},
                                                           {"power_cap_w", ControlId::board_cap},
                                                           {"sclk_offset_mhz", ControlId::shader_offset}};

} // namespace

v2::S10DeviceProbe probe_of(const CardSnapshot& card) {
    v2::S10DeviceProbe probe;
    probe.bdf = card.pci.value;
    probe.driver = card.amdgpu ? "amdgpu" : "";
    for (const auto& [key, id] : kControls) {
        const Capability& cap = card.at(id);
        v2::S10ControlProbe control;
        control.supported = cap.writable && cap.minimum && cap.maximum;
        control.minimum = cap.minimum.value_or(0);
        control.maximum = cap.maximum.value_or(0);
        control.original_readable = cap.current.has_value();
        probe.controls.emplace(key, control);
    }
    return probe;
}

} // namespace bc::serving::power
