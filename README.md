# AutoPrize Orbit GEMM

Goal: first place in at least one size at [AutoPrize](https://autoprize.org/challenge). Initial target N=2048. Inspired by orbit methods from [quandle-orbit-series](https://github.com/555tery/quandle-orbit-series). The (C2)^3 coordinate permutations preserve the classical seven-product, fifteen-addition Winograd identity. No new tensor rank or proven quandle-derived acceleration is claimed.

The kernel is a compact reconstruction of the previous local prototype, with AVX2/FMA 6x16, 4x16 and 8x8 microkernels and configurable recursion. Previous archive measurements do not certify this exact revision. `verify_orbit.py` proves the bilinear identity by 128 exact basis-pair tests; `bench.c` checks NaN overwrite and sampled FP64 error, and measures against single-thread OpenBLAS. CI performance is not official judge performance.

## Submission
Set Actions secret AUTOPRIZE_CONTACT (private prize email) and variable AUTOPRIZE_AUTHOR (nonpromotional public handle; suggested 555tery). Never commit private contact information. Submit one tested candidate at a time, not more than seven attempts per ten minutes per IP; do not rotate runners to evade the limit. No automatic retry. Confirm judge acceptance separately from successful HTTP response. Accepted submissions are public under MIT. The existing repository Apache license remains; challenge_gemm.c is explicitly MIT-licensed (see LICENSE-MIT).

## Status
No official result yet. Default depth 3, orbit 7, leaf 128. Depth 4 is experimental due to rounding error.

## Workflows

`Validate and benchmark` runs on pushes, compares depths 0, 2, 3 and 4, saves results and attempts to read official standings. `Submit one tested candidate` runs on manual dispatch or an explicit change to `submission.json` on main, e.g. `{"size":2048,"depth":3,"orbit":7}`. It requires AUTOPRIZE_CONTACT, defaults the handle to 555tery unless AUTOPRIZE_AUTHOR is set, validates the candidate, and sends one POST. It rejects re-runs and recent completed submission runs within ten minutes. This is a conservative repository-level cooldown, not a guarantee of the service's shared-IP quota. Do not retry on uncertain outcomes. No queue file is committed until contact setup and selection of a candidate.
