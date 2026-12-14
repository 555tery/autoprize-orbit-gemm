# Iteration 002 — direct-product coordinate orbit and packed leaves

Official baseline: accepted, 118.259 GFLOPS vs 102.35, ratio 1.1554, maxerr 0.001713, position 17, zero points; [judge response](https://github.com/555tery/autoprize-orbit-gemm/actions/runs/49402010946/job/152054083524).

Transfer from [B-20 and the orbit methodology](https://github.com/555tery/quandle-orbit-series/blob/main/RESULTS_INDEX_S.md): use the coordinate-permutation subgroup of the monomial tensor stabilizer. This is a methodological transfer, not a consequence of B-20's specific braid representation theorem. At each internal recursion node, independently permute row, contraction, and column indices. A depth-d uniform-level schedule lies in (C2^3)^d, so there are 8^d schedules preserving the exact map. Only selected schedules are tested; no new tensor rank claim. Packed microkernel variants are engineering changes and evaluated separately.

Baseline and variants measured on one CI runner. The depth-5 variants are experimental: with LEAF=128 they recurse to 64, and numerical failure is possible. Official score and tolerance are not inferred from local benchmarks. No new submission until validated and cooldown permits.
