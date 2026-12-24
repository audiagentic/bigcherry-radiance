#pragma once

/* One a rank, inside RankState: the launch table of the kernel library that rank's card uses. No HIP. */
#include "mailbox_device.h"
#include "rad_abi.h"

class RankLaunch {
    const R3MoeMailboxLaunch* table_ = nullptr;

public:
    int install(const R3MoeMailboxLaunch* t) {
        if (!t || t->struct_size != sizeof(*t) || !t->ticket || !t->seal) return RAD_E_INVAL;
        if (table_ && table_ != t) return RAD_E_STATE; /* one rank, two libraries */
        table_ = t;
        return RAD_OK;
    }
    int ticket(const R3MoeMailboxDevice* dev, StepTicket value, void* stream) const {
        return table_ ? table_->ticket(dev, value, stream) : RAD_E_STATE;
    }
    int seal(const R3MoeMailboxDevice* dev, StepTicket value, void* stream) const {
        return table_ ? table_->seal(dev, value, stream) : RAD_E_STATE;
    }
    void reset() { table_ = nullptr; }
};
