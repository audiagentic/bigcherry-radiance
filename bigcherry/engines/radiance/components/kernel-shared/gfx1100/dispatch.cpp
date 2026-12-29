// The dispatch log libr4d's launch helper (r4d_emit.h) appends to while a caller records a launch sequence. libr4d defines it in
// r4d_rows.cpp, whose row table this library does not build; null means off, which is all a plugin that never records needs.
#include <cstddef>

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;
