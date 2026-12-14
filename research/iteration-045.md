# 045 — nested panel views on the right input

Extend iteration 044's C-223 coordinate-change analogy to a representation closed under dyadic subdivision. For pitch p in floats define P_p(i,j)=16p floor(j/16)+16i+(j mod 16). For c divisible by 16,
P_p(r+i,c+j) = 16r+pc+P_p(i,j).
Thus direct child views need only a pointer displacement. They must inherit p, even when the logical child width is smaller. Fresh differences of width h use P_h. The ordinary Winograd T1 through T4 subtractions are unchanged. The generated code uses a negative internal B stride as the packed-view tag. Only the tested B-only, LEAF=128, depth 4, orbit 7 configuration is intended. Run python3 recursive_forms.py to generate recursive_candidate.c.

At a converted level four of seven child products create a packed right operand and three inherit their parent's representation. With d such levels, only 3^d of 7^d leaf paths from unpacked input still require explicit packing. This counts paths, not runtime. For N1024 the bottom three levels convert, avoiding 7*316 leaf copies (72,482,816 logical read+write bytes vs baseline). N2048 converts two levels, avoiding 49*40 copies (256,901,120 bytes). Scratch allocation unchanged. Local exact checks covered every aligned 64/128 subview of larger pitches 128/256, plus the generator's bijection checks.

[Mirrored sweep](https://github.com/555tery/autoprize-orbit-gemm/actions/runs/49423887334) in order baseline, terminal, recursive, recursive, terminal, baseline. EPYC 7763 Milan. All FP64 reference checks passed. Means in GFLOPS, with individual jitter for the recursive pair.

|N|B-only|Terminal|Recursive|Recursive vs B-only|Jitter pair|
|---|---|---|---|---|---|
|64|88.18|89.28|87.97|-0.24%|0.0928, 0.1188|
|256|90.96|91.98|93.67|2.98%|0.2534, 0.1669|
|1024|105.39|105.85|107.04|1.57%|0.5502, 1.553|
|2048|120.92|122.13|121.71|0.65%|0.2258, 0.1764|

N64 bypasses conversion. The best relative signal is N256, where both recursive samples exceed both controls. N1024 has substantial sample spread. Terminal packing alone wins N2048 in this run. No official ranking inferred or POST performed.
