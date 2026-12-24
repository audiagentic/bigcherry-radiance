#pragma once
// The S10 inputs bc-serve builds for one manifest: the native P1 measurement (measured manifests), the usable P2
// calibration records, the resolver's own setting values with their sources, and the named power profile. Records are
// evidence, never a precondition (spec: provenance, not gating).
#include "v2/s10_resolver.h"
#include "serving.h"

#include <nlohmann/json.hpp>
#include <map>
#include <string>

namespace bc::serving::v2 {

struct WriterInputs {
  nlohmann::json p1_record;           // bc_serve_v2_measured_inputs; null for the measuring start's manifest
  nlohmann::json calibration_records; // array of P2 store records (calibration_store.py); may be empty
  std::string power_profile;          // the named profile (x-bigcherry.power.profile, "default" when absent)
  S10PowerProfile power_rules;        // that profile, resolved from the loaded profile file; same name
  bool power_apply = false;           // --allow-power-apply: a non-stock profile applies even when its default_mode observes
  S10PowerEvidence power_evidence;    // site overrides, the capability probe and the receipt qualification
  int64_t now_unix_s = 0;
};

// The named power profiles of the work root's power-profiles.yaml, as the engine's YAML parser converted it to JSON:
// {schema: 1, profiles: {NAME: {extends, default_mode, rules}}}, strictly decoded, each resolved through the profiles
// it extends. A child's rule overrides its parent's of the same (role, arch) setting by setting, null removing one.
// No name is special; a missing parent or a loop is refused.
using PowerProfiles = std::map<std::string, S10PowerProfile>;
Result<PowerProfiles> decode_power_profiles(const nlohmann::json &document);
// The `devices` section of the work root's power-profiles.yaml (the same converted document as the profiles): per-card
// settings, keyed by PCI BDF, that replace the selected profile's settings for that card only. Empty without the section.
using PowerSite = std::map<std::string, PowerPatch>;
Result<PowerSite> decode_power_devices(const nlohmann::json &document);
// `draft` is the decoded manifest with its owner map; `resolved` is what it was resolved from.
Result<S10Inputs> s10_inputs(const Manifest &draft, const bc::serving::Resolved &resolved,
                             const WriterInputs &in);

// The P2 store's record JSON as S8 reads it.
Result<S8Calibration> parse_calibration_record(const nlohmann::json &record);

} // namespace bc::serving::v2
