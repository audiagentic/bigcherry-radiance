#pragma once
#include "server/http.h"

namespace bc::recorder {
inline constexpr const char* snapshot_path = "/admin/recorder/snapshot";
// The native server owns dispatch/auth primitives; the component owns route policy.
void install_route(rad::server::Router& router, rad::server::Handler handler);
bool snapshot_read(const std::string& canonical_path);
} // namespace bc::recorder
