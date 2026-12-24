#pragma once
// PWR08 S3: what the S10 resolver needs from the power controller, derived from facts the controller already
// produces. No second probe: a setting is admitted when it lies inside the card's probed range (and the gfx1100
// pairing rule holds); the transaction's readback, journal and restore guard every write.
#include "power_transaction.h"
#include "v2/s10_resolver.h"

namespace bc::serving::power {

// The transaction's own capability read (Hardware::inspect), in S10 control names.
v2::S10DeviceProbe probe_of(const CardSnapshot& card);

} // namespace bc::serving::power
