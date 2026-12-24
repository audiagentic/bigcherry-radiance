#pragma once
/* The column chunks of the mailbox merge kernel (mailbox_add_rows_kernel) for a step: how many blocks share one token's columns.
 *
 * The merge runs one block a token, and a decode or verify step has one to a few tokens, so with one block a token it uses one to
 * a few compute units of a card of dozens. Every output column is independent (its own f32 sum in slot order, narrowed once), so
 * splitting a token's columns over `chunks` blocks changes where a column is computed and nothing about how.
 *
 * The rule: as many chunks as fill the card (cus / rows, rounded up), at most one column a thread (hidden / threads, rounded
 * up), at least one. A step of `cus` rows or more keeps one chunk, the original grid, which prefill steps then run unchanged. */
#include <cstdint>

constexpr uint32_t add_rows_chunks(uint32_t rows, uint32_t hidden, uint32_t threads, uint32_t cus) {
    if (rows == 0 || threads == 0 || cus == 0) return 1;
    const uint32_t cols = (hidden + threads - 1) / threads;       /* chunks beyond this have no column */
    const uint32_t fill = (cus + rows - 1) / rows;                /* chunks that keep rows * chunks near the card's units */
    const uint32_t c = fill < cols ? fill : cols;
    return c ? c : 1;
}

static_assert(add_rows_chunks(1, 2304, 256, 64) == 9, "one row: a column a thread");
static_assert(add_rows_chunks(4, 2304, 256, 64) == 9, "four rows: 16 would fill, capped at a column a thread");
static_assert(add_rows_chunks(8, 2304, 256, 64) == 8, "eight rows fill 64 units with 8 chunks");
static_assert(add_rows_chunks(64, 2304, 256, 64) == 1, "a card's worth of rows keeps the original grid");
static_assert(add_rows_chunks(2048, 2304, 256, 64) == 1, "prefill keeps the original grid");
static_assert(add_rows_chunks(1, 2304, 256, 0) == 1, "an unknown card keeps the original grid");
static_assert(add_rows_chunks(1, 2048, 256, 96) == 8, "hidden 2048: eight columns a thread at most");
