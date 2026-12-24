// The helper's kernel libraries as one ordered Registry set (RUM32 D2-2). Card-free: nothing here touches a device.
//
// The libraries load through the Registry's own directory path, so its rules decide what the helper used to decide by hand:
// the configured order (an override library ahead of the card's own), the generic marker (rad_plugin_uses_generic /
// rad_plugin_generic: the shared-kernel build is kept and ranked after the last library that imports it), the ABI version and
// layout fingerprint checks, rad_plugin_open / close, and the registry's own cleanup of a set that did not finish loading.
// What stays here is what the Registry does not know: an architecture-family check against the card, and the helper
// configuration each provider takes once, before any callback runs.
#pragma once
#include "worker_plugin_config.h"
#include "plugin/registry.h"
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace r3_serving {

// The directory and the hierarchy names the Registry loads. A lab override names one file; otherwise the libraries are the
// names listed for the card under <radiance_home>/kernels, in selection order.
struct HelperPluginPlan {
    std::string dir;
    std::vector<std::string> hierarchy;
};

inline bool plan_helper_plugins(const std::string& override_path, const std::string& list, const std::string& radiance_home,
                                HelperPluginPlan* out, std::string* why) {
    out->hierarchy.clear();
    if (!override_path.empty()) {
        const size_t slash = override_path.find_last_of('/');
        out->dir = slash == std::string::npos ? "." : override_path.substr(0, slash ? slash : 1);
        out->hierarchy.push_back(override_path.substr(slash == std::string::npos ? 0 : slash + 1));
        return true;
    }
    out->dir = radiance_home + "/kernels";
    for (size_t at = 0; at < list.size();) {
        const size_t comma = std::min(list.find(',', at), list.size());
        if (comma > at) out->hierarchy.push_back(list.substr(at, comma - at));
        at = comma + 1;
    }
    if (out->hierarchy.empty()) {
        if (why) *why = "no kernel library is named for this card";
        return false;
    }
    return true;
}

// Whether a build-target list (separated by spaces, commas or semicolons) names the card's architecture, either exactly or
// through a family target: gfx10-3-generic covers gfx1030..gfx103f, gfx11-generic covers gfx11xx. Never a substring match.
inline bool target_covers_arch(const std::string& declared, const std::string& arch) {
    for (size_t i = 0; i < declared.size();) {
        size_t e = declared.find_first_of(" ,;", i);
        if (e == std::string::npos) e = declared.size();
        const std::string tok = declared.substr(i, e - i);
        i = e + 1;
        if (tok.empty()) continue;
        if (tok == arch) return true;
        const std::string tail = "-generic";
        if (tok.size() > tail.size() + 3 && tok.compare(0, 3, "gfx") == 0 &&
            tok.compare(tok.size() - tail.size(), tail.size(), tail) == 0) {
            std::string family = tok.substr(3, tok.size() - 3 - tail.size());   // "10-3" or "11"
            std::string digits;
            for (char c : family) if (c != '-') digits += c;
            if (!digits.empty() && arch.size() > 3 + digits.size() - 1 && arch.compare(0, 3, "gfx") == 0 &&
                arch.compare(3, digits.size(), digits) == 0)
                return true;
        }
    }
    return false;
}

// A library that runs no device code (the host build, the reference library) claims no card.
inline bool claims_no_card(const rad::Plugin& p) { return p.build_target.empty() || p.build_target == "host" || p.reference; }

// Whether the configuration names this library (a name may carry the lib prefix and the .so suffix), as against one the registry
// pulled in through a generic marker.
inline bool names_plugin(const HelperPluginPlan& plan, const rad::Plugin& p) {
    for (std::string n : plan.hierarchy) {
        if (n.size() > 3 && n.compare(n.size() - 3, 3, ".so") == 0) n.resize(n.size() - 3);
        const std::string bare = n.compare(0, 3, "lib") == 0 ? n.substr(3) : n;
        if (n == p.name || n == p.file || bare == p.name || bare == p.file) return true;
    }
    return false;
}

// Loads the planned libraries into `registry` for card `device` (architecture `arch`; device -1 filters nothing), refusing a set
// that cannot serve it, and hands each provider the helper configuration, which a library accepts once. On a refusal the loaded
// set stays in `registry`, whose destructor closes every opened library (rad_plugin_close); the helper then ends, so a library
// configured before the refusal is never used.
inline bool load_helper_plugins(rad::Registry& registry, const HelperPluginPlan& plan, int device, const std::string& arch,
                                const bc::serving::HelperSettings& settings, std::string* why) {
    registry.set_code_device(device);
    const int rc = registry.load_dirs({plan.dir}, plan.hierarchy);
    if (rc != RAD_OK) {
        if (why) {
            *why = std::string("kernel libraries did not load: ") + rad_strerror(rc);
            for (const std::string& e : registry.load_errors()) *why += "; " + e;
        }
        return false;
    }
    // Every named library must have loaded: the registry only warns about a name that matches nothing, and a library that
    // declines this machine is a skip. The helper needs the set it was configured with, so each name is matched against a loaded
    // kernel library (a count would let a library pulled in through a generic marker stand in for a missing named one).
    for (const std::string& name : plan.hierarchy) {
        HelperPluginPlan one;
        one.hierarchy = {name};
        bool loaded = false;
        for (const rad::Plugin& p : registry.plugins()) loaded = loaded || (p.kind == RAD_PLUGIN_KERNEL && names_plugin(one, p));
        if (!loaded) {
            if (why) *why = "named kernel library " + name + " is missing, or declined this machine";
            return false;
        }
    }
    bool any = false;
    for (const rad::Plugin& p : registry.plugins()) {
        if (p.kind != RAD_PLUGIN_KERNEL) continue;
        any = true;
        if (!claims_no_card(p) && !target_covers_arch(p.build_target, arch)) {
            // A library the configuration names must serve this card. One the registry pulled in through a generic marker (the
            // importer's shared-kernel build, which may be built for another family) is left out of selection for this card, as
            // the engine does, and is not a refusal.
            const bool named = names_plugin(plan, p);
            if (named) {
                if (why) *why = "kernel library " + p.name + " builds for " + p.build_target + ", not " + arch;
                return false;
            }
        }
    }
    if (!any) {
        if (why) *why = "no kernel library loaded";
        return false;
    }
    // Every loaded kernel library that exports the configuration takes it, and one that exports it and refuses is a refusal. A
    // library with no export is skipped, named or not: an imported shared-kernel build may export none, and upstream's own
    // library for a card (the unpatched one listed after BigCherry's) cannot. The helper must still be configured, so a plan
    // that names libraries is refused when none of them took the configuration (a mistyped or stripped library cannot leave it
    // silently unconfigured).
    bool names_any = false, named_configured = false;
    for (const rad::Plugin& p : registry.plugins()) {
        if (p.kind != RAD_PLUGIN_KERNEL) continue;
        const bool named = names_plugin(plan, p);
        names_any = names_any || named;
        if (!dlsym(p.handle, "bc_r4d_configure_helper")) continue;
        if (!configure_plugin(p.handle, settings)) {
            if (why) *why = "kernel library " + p.name + " refused the helper configuration";
            return false;
        }
        named_configured = named_configured || named;
    }
    if (names_any && !named_configured) {
        if (why) *why = "no kernel library the configuration names exports bc_r4d_configure_helper, so the helper settings were not installed";
        return false;
    }
    return true;
}

// The first row of `op` in selection order and the provider it came from: the one library that supplies the op's rows and its
// layout / relayout callbacks. A provider earlier in the order that carries the op without the callbacks is refused rather
// than skipped, so the callback and the launch never come from different libraries.
inline const rad::KernelRow* first_layout_row(const rad::Registry& registry, const char* op, std::string* why) {
    const auto* rows = registry.rows_for(op);
    if (!rows || rows->empty()) {
        if (why) *why = std::string("no kernel library carries ") + op;
        return nullptr;
    }
    const rad::KernelRow* first = rows->front();
    if (!first->info->layout || !first->info->relayout) {
        if (why) *why = std::string(op) + " from " + first->plugin + " has no layout/relayout callbacks";
        return nullptr;
    }
    return first;
}

}  // namespace r3_serving
