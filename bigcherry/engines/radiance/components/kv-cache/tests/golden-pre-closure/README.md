The trace fixtures before prefix closure (RSC30 slice 2): the seam of slice 1 (`../golden`'s history up to
c67672b69), the behaviour of Radiance 2.4.1 with rad0076 and rad0078-rad0081 plus `../golden/pre-seam-dedup.diff`.
Kept beside the closure-adjusted fixtures in `../golden` until the closure change is reviewed: the difference between
the two sets is the closure's effect on copy-all. To compare, build `trace_test.cpp` against each tree and diff their
`--print` output.
