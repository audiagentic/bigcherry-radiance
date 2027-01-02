#define BC_EXPERT_RUNNERS_LIBRARY 1
#include "r3_moe_worker.cpp"

#include "build/startup.h"
#include "engine/abi/bc_expert_runners.h"

#include <future>

namespace {
struct RunnerThread {
    std::string claim;   // the name its instance slot is held under
    std::unique_ptr<r3_serving::RunnerContext> context;
    std::future<int> result;
    std::thread thread;
    bool ended() const { return result.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }
    std::string name() const { return context->settings.role + " on device " + std::to_string(context->device); }
};
}  // namespace

struct BcExpertRunners {
    std::vector<std::unique_ptr<RunnerThread>> threads;
    ~BcExpertRunners() {
        for (auto& t : threads) {
            r3_serving::RunnerBinding bound(*t->context);
            request_stop();
        }
        for (auto& t : threads) {
            if (t->thread.joinable()) t->thread.join();
            rad::rad_engine_release(t->claim, t->context->slot, 1);
        }
    }
};

extern "C" int bc_expert_runners_start(const BcExpertRunner* wanted, size_t count, BcExpertRunners** out, char* why,
                                       size_t why_size) {
    *out = nullptr;
    const auto refuse = [&](const std::string& text) {
        std::snprintf(why, why_size, "%s", text.c_str());
        return RAD_E_DEVICE;
    };
    try {
        auto all = std::make_unique<BcExpertRunners>();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kStartupWaitSeconds);
        for (size_t i = 0; i < count; ++i) {
            const auto document = nlohmann::json::parse(wanted[i].settings, nullptr, false);
            auto settings = bc::serving::helper_settings_from_json(document);
            if (!settings) return refuse(bc::serving::v2::render_human("expert runner", settings.error()));
            auto t = std::make_unique<RunnerThread>();
            t->claim = "bc_expert_runner:" + settings.value().role;
            int slot = -1;
            if (const int rc = rad::rad_engine_claim(t->claim, 1, &slot); rc != RAD_OK)
                return refuse(settings.value().role + ": no instance slot left in the engine process");
            t->context = std::make_unique<r3_serving::RunnerContext>(std::move(settings.value()), wanted[i].device, slot);
            all->threads.push_back(std::move(t));
            auto& added = *all->threads.back();
            std::packaged_task<int()> run([context = added.context.get()] {
                r3_serving::RunnerBinding bound(*context);
                std::string name = "r3_moe_runner", model = context->settings.model;
                char* argv[] = {name.data(), model.data(), nullptr};
                return run_runner(2, argv, [] {});
            });
            added.result = run.get_future();
            added.thread = std::thread(std::move(run));
            // One at a time until it waits for the engine's maps: the core loads kernel libraries on one thread only (the code of
            // a library is what was registered while it was opened). A runner waits for no later one; the weights still load together.
            while (!added.context->attached.load(std::memory_order_acquire)) {
                for (auto& other : all->threads)
                    if (other->ended()) return refuse(other->name() + " ended before it was ready; its log lines say why");
                if (std::chrono::steady_clock::now() > deadline) return refuse(added.name() + " was not ready in time");
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        *out = all.release();
        return RAD_OK;
    } catch (const std::exception& failure) {
        return refuse(std::string("expert runners: ") + failure.what());
    }
}

extern "C" void bc_expert_runners_stop(BcExpertRunners* runners) { delete runners; }
