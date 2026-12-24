// Keep the router, the grouped launcher and both dot projections on the same
// token boundary. An MXFP4 operation sees one row per routed expert.
#pragma once
namespace nck_limits {
constexpr int small_tokens = 64;
constexpr int top_k = 10;
constexpr int small_routes = small_tokens * top_k;
}
