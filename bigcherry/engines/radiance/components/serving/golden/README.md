# Golden owned sets (RSC03 slice 2)

`owned_golden.txt` is what the worker's own selection returned, before it moved into `bc_experts` (commit
`6a3d11433`), for each case in `golden_cases.h` on the test fixture, for every helper:
`case helper ok|refused bytes l:e ...`. `bc_experts_test` runs the same cases through `bc::experts::select_owned` and
compares line for line.

A deliberate change of the selection edits the expected lines, reviewed against the old ones.
