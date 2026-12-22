/* bc_rank_engine.cpp -- BC_VTP14_N1: see bc_rank_engine.h. Also the Registry members for the rank list and the per-library
 * rank mask (declared by the managed registry.h edit). */
#include "bc_rank_engine.h"

#include "../device/device.h"
#include "../rad_internal.h"
#include "registry.h"

namespace rad {

/* The rank list belongs to this registry view and is set before the engine's first selection, so the masks selection reads
 * never change while rank threads select (rebuild_device_filter_ runs here, on the caller's thread). */
int Registry::set_rank_code_devices(const std::vector<int>& devices) {
    if (devices.empty() || devices.size() > 32) return RAD_E_INVAL;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] < 0) return RAD_E_INVAL;
        for (size_t j = 0; j < i; ++j)
            if (devices[j] == devices[i]) return RAD_E_INVAL;
    }
    code_device_ = devices[0];
    code_devices_ = devices;
    rank_code_filter_ = true;
    /* As set_code_device: a shared registry keeps its own tuning rows for its card. */
    if (shared()) {
        own_tune_ = TuneCache{};
        has_own_tune_ = true;
    }
    rebuild_device_filter_(true);
    return RAD_OK;
}

uint32_t Registry::rank_bits(int rank) const {
    if (!rank_code_filter_) return 0;
    const size_t n = code_devices_.size();
    const uint32_t all = n >= 32 ? ~0u : ((1u << n) - 1u);
    if (rank < 0) return all;
    if ((size_t)rank >= n) return ~0u;   /* more bits than any device row carries: no match */
    return 1u << rank;
}

uint32_t Registry::row_rank_mask(const KernelRow& r) const {
    if (!rank_code_filter_ || !r.info || r.info->domain != RAD_DOMAIN_DEVICE) return ~0u;
    auto it = set_->plugin_idx.find(r.plugin);
    if (it == set_->plugin_idx.end() || it->second >= plugin_rank_mask_.size()) return ~0u;
    return plugin_rank_mask_[it->second];
}

/* With a rank list, a library's code is checked against each rank's card. Its device rows stay when any rank runs them,
 * carrying the mask; selection offers a row only to those ranks. A library no rank runs loses its device rows exactly as on
 * the one-device path (mask 0). `why` names each rank that cannot run it. */
uint32_t Registry::rank_plugin_mask(const Plugin& p, std::string* why) const {
    uint32_t mask = 0;
    std::string skipped;
    for (size_t i = 0; i < code_devices_.size(); ++i) {
        std::string why_i;
        if (probe_plugin_device_(p, code_devices_[i], &why_i)) {
            mask |= 1u << i;
        } else {
            skipped += fmt("%srank %zu (device %d: %s)", skipped.empty() ? "" : ", ", i, code_devices_[i],
                           why_i.empty() ? "no code object for it" : why_i.c_str());
        }
    }
    if (why) *why = skipped;
    return mask;
}

std::vector<BcDeviceInfo> bc_device_inventory() {
    std::vector<BcDeviceInfo> inventory;
    for (int i = 0, n = rad_dev_count(); i < n; ++i) {
        RadDeviceProps p{};
        if (rad_dev_props(i, &p) < 0) continue;
        inventory.push_back({ i, dev_pci_address(i), p.arch, p.name, dev_integrated(i) });
    }
    return inventory;
}

int bc_admit_rank_devices(const Config& cfg, BcRankDevicesAdmission* out) {
    BcRankDevicesRequest request;
    request.want = cfg.rank_devices;
    request.tp = cfg.tp;
    request.wire_exact = cfg.tp_wire_exact != 0;
    request.wire_unvalidated = cfg.tp_wire_unvalidated;
    request.fleet_devices = cfg.devices;
    const int status = bc_rank_devices_admit(request, bc_device_inventory(), out);
    for (const std::string& w : out->warnings) RAD_WARN("%s", w.c_str());
    if (status != RAD_OK) RAD_ERR("%s", out->refusal.c_str());
    return status;
}

BcProgramReceipt bc_program_receipt(const Program& program) {
    BcProgramReceipt receipt;
    for (const OpInfo& op : program.ops)
        for (const Band& b : op.bands) {
            for (int dm = 0; dm < RAD_N_DOMAINS; ++dm)
                if (const KernelRow* row = b.dom[dm].row)
                    ++receipt.bands_by_library[row->plugin + (dm == RAD_DOMAIN_HOST ? " (host)" : "")];
            const KernelRow* row = b.dom[RAD_DOMAIN_DEVICE].row;
            if (row && row->info && row->collective)
                receipt.collectives.push_back({ op.op, row->info->name, row->plugin,
                                                b.span + ": " + b.dom[RAD_DOMAIN_DEVICE].geom.str() });
        }
    return receipt;
}

std::string bc_rank_receipt_line(int rank, int device, const std::string& pci, const std::string& arch,
                                 const BcProgramReceipt& receipt) {
    std::string libs;
    for (const auto& [lib, n] : receipt.bands_by_library)
        libs += fmt("%s%s %d", libs.empty() ? "" : ", ", lib.c_str(), n);
    const std::vector<BcCollStep>& c = receipt.collectives;
    return fmt("rank receipt: rank %d on device %d %s %s; op bands by library: %s; %zu collective "
               "band(s)%s%s", rank, device, pci.c_str(), arch.c_str(),
               libs.empty() ? "none" : libs.c_str(), c.size(), c.empty() ? "" : ", first ",
               c.empty() ? "" : (c[0].kernel + " (" + c[0].plugin + ")").c_str());
}

std::vector<BcCollStep> bc_report_rank_program(const Program& program, int rank, int device) {
    const BcProgramReceipt receipt = bc_program_receipt(program);
    RadDeviceProps dp{};
    (void)rad_dev_props(device, &dp);
    RAD_INFO("%s", bc_rank_receipt_line(rank, device, dev_pci_address(device), dp.arch, receipt).c_str());
    return receipt.collectives;
}

}  /* namespace rad */
