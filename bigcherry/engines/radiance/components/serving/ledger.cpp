#include "ledger.h"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>

namespace bc::serving {
namespace {
using Json = nlohmann::json;
constexpr uint64_t kMiB = 1048576;

uint64_t mib_up(uint64_t bytes) { return bytes / kMiB + (bytes % kMiB != 0); }

void exact(const Json& j, const std::set<std::string>& keys, const std::string& where) {
    if (!j.is_object()) throw std::runtime_error(where + ": expected an object");
    for (auto it = j.begin(); it != j.end(); ++it)
        if (!keys.count(it.key())) throw std::runtime_error(where + ": unknown key " + it.key());
    for (const auto& k : keys)
        if (!j.contains(k)) throw std::runtime_error(where + ": missing " + k);
}

std::string text(const Json& j, const char* key, const std::string& where) {
    if (!j.at(key).is_string() || j.at(key).get_ref<const std::string&>().empty())
        throw std::runtime_error(where + "." + key + " must be a non-empty string");
    return j.at(key).get<std::string>();
}

uint64_t count(const Json& j, const char* key, const std::string& where) {
    const Json& v = j.at(key);
    if (!v.is_number_integer() || (!v.is_number_unsigned() && v.get<int64_t>() < 0))
        throw std::runtime_error(where + "." + key + " must be a byte count");
    return v.get<uint64_t>();
}

Residence residence_of(const std::string& name, const std::string& where) {
    if (name == "pinned") return Residence::pinned;
    if (name == "mlocked") return Residence::mlocked;
    if (name == "pageable") return Residence::pageable;
    throw std::runtime_error(where + ".residence must be pinned, mlocked or pageable, not " + name);
}

const char* residence_name(Residence r) {
    return r == Residence::pinned ? "pinned" : r == Residence::mlocked ? "mlocked" : "pageable";
}

struct Limit {
    std::string name;
    uint64_t room = 0;           // bytes
    bool all = true;             // counts every consumer, the tier and the reserve
    Residence only = Residence::pageable;   // when !all: the residence it counts
};
}  // namespace

Ledger host_ledger(const LedgerInputs& in) {
    const Json& h = in.host_facts;
    std::vector<Limit> limits;
    limits.push_back({"MemAvailable", host_bytes_mul(h.at("mem_available_mib").get<uint64_t>(), kMiB, "MemAvailable MiB to bytes")});
    for (const Json& cg : h.at("memory_cgroups"))
        limits.push_back({"memory cgroup " + cg.at("dir").get<std::string>(), host_bytes_mul(cg.at("room_mib").get<uint64_t>(), kMiB, "memory cgroup room MiB to bytes")});
    const Json& pin = h.at("amdgpu_pin");
    if (pin.at("loaded").get<bool>() && !pin.at("lifted").get<bool>())
        limits.push_back({"the amdgpu pin cap", host_bytes_mul(pin.at("cap_mib").get<uint64_t>(), kMiB, "amdgpu pin cap MiB to bytes"), false, Residence::pinned});
    const Json& lock = h.at("memlock");
    if (!lock.at("limit_mib").is_null() && !lock.at("cap_ipc_lock").get<bool>())
        limits.push_back({"RLIMIT_MEMLOCK", host_bytes_mul(lock.at("limit_mib").get<uint64_t>(), kMiB, "RLIMIT_MEMLOCK MiB to bytes"), false, Residence::mlocked});

    const uint64_t reserve = host_bytes_mul(in.reserve_mib, kMiB, "memory.host_reserve_mib MiB to bytes");
    const CheckpointStore& ck = in.checkpoints;
    if (ck.share != "want" && ck.share != "floor" && ck.share != "tier_first" && ck.share != "resumable")
        throw std::runtime_error("calibration.checkpoint_share must be want, floor, tier_first or resumable, not " + ck.share);
    if (ck.floor_slots > ck.want_slots)
        throw std::runtime_error("checkpoint store: floor_slots exceeds want_slots");
    Json consumers = Json::array();
    for (const auto& c : in.consumers)
        consumers.push_back({{"name", c.name}, {"mib", mib_up(c.bytes)}, {"residence", residence_name(c.residence)},
                             {"from", c.from}});

    // The room each limit leaves for the tier with the store at `slots`; refuses when even that does not fit.
    // The store and the tier are pinned host memory; they count where pinned memory counts.
    struct Room { uint64_t bytes = 0; std::string limit; Json rows; };
    // The resumable share always leaves a pin margin. For tier_first it applies only to optional extra slots.
    const uint64_t pin_margin = ck.share == "resumable" && ck.slot_bytes ? in.pin_margin_bytes : 0;
    auto room_with = [&](uint64_t slots, uint64_t extra_margin = 0) {
        Room r{std::numeric_limits<uint64_t>::max(), "", Json::array()};
        const uint64_t store = host_bytes_mul(slots, ck.slot_bytes, "checkpoint slots x slot_bytes");
        for (const Limit& l : limits) {
            const bool pinned_counts = l.all || l.only == Residence::pinned;
            uint64_t used = host_bytes_add(l.all ? reserve : 0, pinned_counts ? store : 0, "reserve + checkpoint store under " + l.name);
            const HostConsumer* largest = nullptr;
            for (const auto& c : in.consumers) {
                if (!l.all && c.residence != l.only) continue;
                used = host_bytes_add(used, c.bytes, "consumer " + c.name + " under " + l.name);
                if (!largest || c.bytes > largest->bytes) largest = &c;
            }
            r.rows.push_back({{"limit", l.name}, {"room_mib", l.room / kMiB}, {"planned_mib", mib_up(used)},
                              {"counts", l.all ? "every consumer, the checkpoint store and the reserve" :
                                         l.only == Residence::pinned ? "pinned consumers and the checkpoint store" :
                                         std::string(residence_name(l.only)) + " consumers"}});
            if (used > l.room) {
                std::string why = "host memory plan refused: " + std::to_string(mib_up(used)) + " MiB planned under " +
                                  l.name + " (" + std::to_string(l.room / kMiB) + " MiB)";
                if (l.all) why += ", including the " + std::to_string(in.reserve_mib) + " MiB reserve";
                if (pinned_counts && store)
                    why += " and the checkpoint floor of " + std::to_string(slots) + " slot(s), " +
                           std::to_string(mib_up(store)) + " MiB";
                if (largest)
                    why += "; the largest consumer is " + largest->name + " (" +
                           std::to_string(mib_up(largest->bytes)) + " MiB, " + largest->from + ")" +
                           (largest->remedy.empty() ? "" : ": " + largest->remedy);
                throw HostLedgerRefused(why);
            }
            // The pin cap's room is read again by the engine at start: what is handed out leaves the drift margin free.
            // The refusal above does not, so the floor is never refused for it.
            uint64_t left = l.room - used;
            if (!l.all && l.only == Residence::pinned)
                left -= std::min(left, std::max(pin_margin, extra_margin));
            if (pinned_counts && left < r.bytes) { r.bytes = left; r.limit = l.name; }
        }
        return r;
    };

    const bool tier_first = ck.share == "tier_first";
    const bool resumable = ck.share == "resumable";
    uint64_t planned = ck.share == "want" || resumable ? ck.want_slots : ck.floor_slots;
    std::string ck_why = "the calibrated share (" + ck.share + "): " + ck.share_from;
    // The floor must fit whatever happens: checking it first makes a refusal name the floor, not the want.
    const Room floor_room = room_with(ck.floor_slots);
    const bool keep = in.retention_keep;
    // A want that does not fit beside a tier whose size is already chosen gives way, down to the floor.
    std::string gave_way;
    if (planned > ck.floor_slots && ck.slot_bytes) {
        const uint64_t tier_held = !in.split_tier && keep ? std::min<uint64_t>(in.tier_target_bytes, floor_room.bytes) : 0;
        const uint64_t fit = host_bytes_add(ck.floor_slots, floor_room.bytes > tier_held ? (floor_room.bytes - tier_held) / ck.slot_bytes : 0,
                                            "checkpoint slots that fit");
        if (fit < planned) {
            planned = fit;
            gave_way = std::to_string(fit) + " of a want of " + std::to_string(ck.want_slots) + ": " + floor_room.limit + " room";
            ck_why += "; " + gave_way;
        }
    }
    uint64_t slots = planned;
    Room room = room_with(slots);
    // tier_first: the tier takes its calibrated target out of the room the floor leaves, and the store the remainder,
    // up to the measured want or a higher calibrated target for retained conversations.
    uint64_t tier_bytes = 0;
    if (tier_first) {
        const Room at_floor = room_with(ck.floor_slots);
        tier_bytes = keep ? std::min<uint64_t>(in.tier_target_bytes, at_floor.bytes) : 0;
        if (tier_bytes < in.min_tier_bytes) tier_bytes = 0;
        const uint64_t left = at_floor.bytes - tier_bytes;
        // Keep the measured want intact. Extra snapshots use only the space left after the chosen tier.
        slots = ck.floor_slots + std::min(ck.want_slots - ck.floor_slots, ck.slot_bytes ? left / ck.slot_bytes : 0);
        const uint64_t target = keep && tier_bytes ? std::max(ck.want_slots, ck.target_slots) : ck.want_slots;
        if (target > ck.want_slots && slots == ck.want_slots && ck.slot_bytes) {
            const uint64_t available = room_with(slots, in.pin_margin_bytes).bytes;
            if (available > tier_bytes)
                slots += std::min(target - slots, (available - tier_bytes) / ck.slot_bytes);
        }
        room = room_with(slots);
        ck_why = "the calibrated share (tier_first: " + ck.share_from + "): the host KV tier takes " +
                 std::to_string(tier_bytes / kMiB) + " MiB first and the store the remainder, " + std::to_string(slots) +
                 (target > ck.want_slots ? " of calibration.checkpoint_target_slots " + std::to_string(target) +
                                               ", engine want " : " of a want of ") +
                 std::to_string(ck.want_slots) + " (floor " + std::to_string(ck.floor_slots) + ")";
    }
    if (!tier_first && keep && room.bytes < in.min_tier_bytes && slots > ck.floor_slots && ck.slot_bytes) {
        // Step 1: give the tier its minimum out of the store, never below the floor.
        const uint64_t short_by = in.min_tier_bytes - room.bytes;
        const uint64_t give = std::min<uint64_t>(slots - ck.floor_slots, short_by / ck.slot_bytes + (short_by % ck.slot_bytes != 0));
        slots -= give;
        room = room_with(slots);
        ck_why = "shrunk from " + std::to_string(planned) + " (" + ck.share + ") to " + std::to_string(slots) +
                 " slot(s) so the host KV tier keeps its minimum allocation" +
                 (slots == ck.floor_slots ? ", reaching the floor" : "");
    }

    if (resumable) {
        // The running sessions' want is planned above; what it leaves holds the tier and the idle conversations' snapshots.
        // (tier_held above is the tier's part of that room, so the extra slots give way before the want does.)
        // With no linear state there is no snapshot to hold: the tier as asked, and nothing kept back for slots.
        TierSplit s;
        if (keep && in.split_tier && ck.slot_bytes)
            s = split_store(room.bytes, ck.cache_vram_bytes, in.tier_target_bytes, in.min_tier_bytes);
        else if (keep) {
            s.tier = std::min<uint64_t>(in.tier_target_bytes, room.bytes);
            if (ck.slot_bytes) s.idle = idle_store(room.bytes, ck.cache_vram_bytes, s.tier);
        }
        tier_bytes = s.tier < in.min_tier_bytes ? 0 : s.tier;
        const uint64_t extra = ck.slot_bytes ? s.idle / ck.slot_bytes : 0;
        const std::string before = !gave_way.empty() ? gave_way
                                   : slots == ck.want_slots ? "want " + std::to_string(slots)
                                                            : std::to_string(slots) + " of a want of " + std::to_string(ck.want_slots);
        const uint64_t pages = host_bytes_add(ck.cache_vram_bytes, tier_bytes, "cached pages in VRAM and host");
        slots = host_bytes_add(slots, extra, "checkpoint slot accumulation");
        room = room_with(slots);
        ck_why = "the calibrated share (resumable: " + ck.share_from + "): " + before + " + " + std::to_string(extra) +
                 " for " + std::to_string(pages / kMiB) + " MiB of cached pages";
    }

    Ledger out;
    out.checkpoint_slots = slots;
    out.pinned_room_bytes = room.bytes;
    std::string tier_why;
    if (!keep) {
        tier_why = "service.retention = discard: finished sessions are not kept";
    } else if (tier_first || resumable ? tier_bytes == 0 : room.bytes < in.min_tier_bytes) {
        tier_why = "the room left (" + std::to_string(room.bytes / kMiB) + " MiB under " + room.limit +
                   ", with the checkpoint store at " + std::to_string(slots) + " slot(s)" +
                   (slots == ck.floor_slots ? ", its floor" : "") + ") is less than the minimum host KV allocation (" + std::to_string(mib_up(in.min_tier_bytes)) +
                   " MiB), so the tier would hold less than its minimum allocation";
    } else if (tier_first) {
        out.host_kv_mib = tier_bytes / kMiB;
        tier_why = tier_bytes == in.tier_target_bytes
                       ? "its calibrated target (calibration.host_kv_tier.target_mib), taken before the checkpoint store"
                       : "the room left under " + room.limit + " with the store at its floor, below its calibrated target";
    } else if (resumable) {
        out.host_kv_mib = tier_bytes / kMiB;
        tier_why = "sized with the checkpoint store, under " + room.limit;
    } else {
        out.host_kv_mib = room.bytes / kMiB;
        tier_why = "the room left under " + room.limit + " after every consumer, the checkpoint store and the reserve";
    }
    out.explain = {{"limits", room.rows}, {"consumers", consumers}, {"reserve_mib", in.reserve_mib},
                   {"checkpoints", {{"slots", slots}, {"floor_slots", ck.floor_slots}, {"want_slots", ck.want_slots},
                                    {"slot_mib", mib_up(ck.slot_bytes)}, {"mib", mib_up(host_bytes_mul(slots, ck.slot_bytes, "checkpoint slots x slot_bytes"))},
                                    {"from", ck.from}, {"why", ck_why}}},
                   {"host_kv_mib", out.host_kv_mib}, {"host_kv_why", tier_why},
                   {"min_tier_mib", mib_up(in.min_tier_bytes)}};
    return out;
}

uint64_t idle_store(uint64_t room, uint64_t vram, uint64_t tier) {
    const uint64_t half = host_bytes_add(vram, tier, "cached pages in VRAM and host") / 2;
    return std::min(room - std::min(tier, room), half);
}

TierSplit split_store(uint64_t room, uint64_t vram, uint64_t target, uint64_t minimum) {
    const uint64_t half = host_bytes_add(vram, target, "cached pages in VRAM and host") / 2;
    if (target <= room && half <= room - target) return {target, half};
    const uint64_t share = std::min(target, std::max(room / 2, std::min(minimum, room)));
    const uint64_t idle = idle_store(room, vram, share);
    return {std::min(target, room - idle), idle};
}

namespace {
// What an authored setting asks for, before any limit.
long double host_kv_asked_mib(const HostKvDemand& d, const HostKvSetting& request) {
    if (request.mode == HostKvSetting::Mode::fixed) return request.mib;
    const uint64_t tokens = request.mode == HostKvSetting::Mode::kv ? d.pool_tokens : d.max_context;
    const uint64_t blocks = tokens / d.block_tokens + (tokens % d.block_tokens != 0);
    return std::ceil(request.multiplier * static_cast<long double>(blocks) * d.slot_bytes / kMiB);
}
}  // namespace

Json unstated_host_kv(const HostKvDemand& d, uint64_t fixed_mib, const std::string& auto_expression) {
    if (!d.slot_bytes || !d.block_tokens) return fixed_mib;   // no paged cache: size_host_kv says so
    return host_kv_asked_mib(d, parse_host_kv_setting(auto_expression)) > fixed_mib ? Json("auto") : Json(fixed_mib);
}

HostKvSize size_host_kv(const HostKvDemand& d, uint64_t room_mib,
                        const Json& setting, const std::string& auto_expression) {
    auto request = parse_host_kv_setting(setting);
    if (request.mode == HostKvSetting::Mode::automatic) {
        request = parse_host_kv_setting(auto_expression);
        if (request.mode != HostKvSetting::Mode::kv)
            throw std::logic_error("contract host_kv_auto default must be a kv multiplier");
    }
    if (request.mode == HostKvSetting::Mode::fixed && request.mib == 0)
        return {0, "memory.host_kv_mib: fixed 0 MiB"};
    if (!d.slot_bytes || !d.block_tokens)
        return {0, "the prefix cache indexes no paged KV group, so there is nothing a host tier could hold"};
    // Finished conversations are independent of concurrency. A stateful hit needs a surviving
    // checkpoint: at most one full context per checkpoint slot can remain independently resumable.
    // A pure paged cache has no finite workload cap; history keeps accumulating.
    const uint64_t max_bytes = kWireUintMax;
    uint64_t cap_mib = max_bytes / kMiB;
    std::string cap_why = "the manifest's exact integer byte capacity";
    if (d.checkpoint_slots) {
        const uint64_t blocks = d.max_context / d.block_tokens + (d.max_context % d.block_tokens != 0);
        const auto slots = static_cast<unsigned __int128>(blocks) * d.checkpoint_slots;
        if (slots <= max_bytes / d.slot_bytes) {
            const uint64_t useful_bytes = static_cast<uint64_t>(slots) * d.slot_bytes;
            const uint64_t useful_mib = mib_up(useful_bytes);
            if (useful_mib < cap_mib) {
                cap_mib = useful_mib;
                cap_why = "the checkpoint-backed history capacity (" + std::to_string(d.checkpoint_slots) +
                          " slots x " + std::to_string(d.max_context) + " tokens)";
            }
        }
    }
    const long double target_mib = host_kv_asked_mib(d, request);
    const uint64_t target = static_cast<uint64_t>(std::min(target_mib, static_cast<long double>(max_bytes / kMiB)));
    const uint64_t size = std::min({room_mib, cap_mib, target});
    const bool wire_clamped = target_mib > static_cast<long double>(max_bytes / kMiB) &&
                              size == max_bytes / kMiB;
    const std::string bound = wire_clamped ? "the manifest's exact integer byte capacity" :
                              size == target ? "expression " + (setting == "auto" ? "auto=" + auto_expression : setting.dump()) :
                              size == room_mib ? "host room after system reserve" : cap_why;
    const auto bytes = static_cast<unsigned __int128>(size) * kMiB;
    if (bytes < d.slot_bytes)
        return {0, "off: " + bound + " cannot hold one paged KV block (" + std::to_string(d.slot_bytes) +
                       " bytes); target " + std::to_string(target) + "; host room " + std::to_string(room_mib) + " MiB"};
    return {size, "bound: " + bound + "; target " + std::to_string(target) +
                  " MiB; room " + std::to_string(room_mib) + " MiB after consumers, checkpoint store and reserve"};
}

}  // namespace bc::serving
