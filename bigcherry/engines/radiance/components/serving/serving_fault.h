#pragma once
// RUM31: which child brought a serving session down. Children stop because of each other, so the first one reaped need
// not be the cause.
#include <cstddef>
#include <string>
#include <sys/wait.h>
#include <vector>

namespace bc::serving::session {

struct ChildExit {
    std::string role;   // "engine" or "helperN"
    int status;         // as waitpid gave it
};

/* The first child in `exits` that a rule blames, exits.size() for none: a helper ended by a signal, the helper the
 * mailbox's helper_fault names (`named_helper`, -1 for none), a helper with a non-zero exit. */
inline size_t blamed_helper(const std::vector<ChildExit>& exits, int named_helper) {
    const auto first = [&](auto&& is) {
        size_t i = 0;
        while (i < exits.size() && !is(exits[i])) ++i;
        return i;
    };
    const auto helper = [](const ChildExit& e) { return e.role.rfind("helper", 0) == 0; };
    size_t at = first([&](const ChildExit& e) { return helper(e) && WIFSIGNALED(e.status); });
    if (at == exits.size() && named_helper >= 0)
        at = first([&](const ChildExit& e) { return e.role == "helper" + std::to_string(named_helper); });
    if (at == exits.size())
        at = first([&](const ChildExit& e) { return helper(e) && WIFEXITED(e.status) && WEXITSTATUS(e.status) != 0; });
    return at;
}

/* The index in `exits` (not empty, in the order seen) of the child to blame: the blamed helper, else the engine, else
 * the first one seen. So an engine fault with helpers that follow it and exit 0 names the engine. */
inline size_t exit_cause(const std::vector<ChildExit>& exits, int named_helper) {
    size_t at = blamed_helper(exits, named_helper);
    if (at < exits.size()) return at;
    at = 0;
    while (at < exits.size() && exits[at].role != "engine") ++at;
    return at == exits.size() ? 0 : at;
}

/* A helper that refused a request and is still running: the engine traps on its status. */
struct Refused {
    unsigned helper;
    int status;
};

/* For a client of the front, which may be on a network: no PID and no log path. */
inline std::string exit_text(const ChildExit& e) {
    const std::string who = e.role == "engine" ? "the engine"
                            : e.role.rfind("helper", 0) == 0 ? "helper " + e.role.substr(6)
                                                             : e.role;
    if (WIFSIGNALED(e.status)) return who + " was killed (signal " + std::to_string(WTERMSIG(e.status)) + ")";
    if (WIFEXITED(e.status)) return who + " exited (exit " + std::to_string(WEXITSTATUS(e.status)) + ")";
    return who + " is gone";
}

/* Helpers inside the engine have no exit of their own: the one the mailbox names ended it. */
inline std::string runner_text(int helper, const std::string& card) {
    return "helper " + std::to_string(helper) + " (card " + card + ") failed and the engine stopped with it";
}

/* What the client is told. A refusal explains an engine that ended when no helper was killed, named or ended
 * non-zero. */
inline std::string cause_text(const std::vector<ChildExit>& exits, int named_helper, const Refused* refused) {
    if (refused && blamed_helper(exits, named_helper) == exits.size())
        return "helper " + std::to_string(refused->helper) + " refused a request (status " +
               std::to_string(refused->status) + ")";
    return exit_text(exits[exit_cause(exits, named_helper)]);
}

} // namespace bc::serving::session
