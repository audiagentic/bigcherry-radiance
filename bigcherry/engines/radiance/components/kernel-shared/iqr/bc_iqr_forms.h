#pragma once

// KSR09, dense weights only. The layout hook and both launchers expand this list.
// Run length is normalized by kernel_word, as in libr4d.
#define BC_IQR_FORMS(X) \
    X(kTable, 4, 0, 0, 0, kBf16) \
    X(kTrellisMad, 5, 0, 16, 0, kRowF32)
