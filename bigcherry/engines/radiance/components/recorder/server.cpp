#include "server/server_priv.h"
#include "recorder.h"
#include "recorder_server.h"

namespace bc::recorder {
void install_route(rad::server::Router& router, rad::server::Handler handler) {
    router.get_guarded(snapshot_path, std::move(handler));
}
bool snapshot_read(const std::string& canonical_path) {
    return canonical_path == snapshot_path;
}
} // namespace bc::recorder

namespace rad::server {
// Direct on-demand snapshot: no timer, no scheduler-step hooks, no response reuse.
HttpResponse Server::handle_recorder_snapshot(const HttpRequest& req) {
    auto no_store = [](HttpResponse r) {
        r.set_header("Cache-Control", "no-store");
        return r;
    };
    if (opt_.api_key.empty() && !local_operator(req)) {
        ApiError e;
        e.status = 403;
        e.type = "permission_error";
        e.message = "recorder snapshots require operator access";
        return no_store(error_response(e, req.peer));
    }
    if (!deps_.recorder) {
        ApiError e;
        e.status = 404;
        e.type = "not_found_error";
        e.message = "recorder unavailable for this model";
        return no_store(error_response(e, req.peer));
    }
    try {
        HttpResponse r = HttpResponse::json_body(200, deps_.recorder->capture());
        r.content_type = "application/json";
        r.set_header("Cache-Control", "no-store");
        metrics_.observe_http(200);
        return r;
    } catch (...) {
        ApiError e;
        e.status = 500;
        e.type = "internal_server_error";
        e.message = "recorder capture failed";
        return no_store(error_response(e, req.peer));
    }
}

} // namespace rad::server
