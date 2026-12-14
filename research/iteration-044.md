# 044 — terminal mass budget and B-panel conjugation

C-223 in the quandle-orbit-series RESULTS_INDEX_C.md motivates changing coordinates before applying a tensor of linear maps and counting capacity by digits. This is an analogy only. No group-algebra theorem is assumed.

## A budget independent of internal flips

Fix five levels of iteration 041 S, with arbitrary child row/column permutations, followed by S or W independently at each of 16807 terminal nodes. Sum the envelope over the two high root quadrants and all 4^5 suffixes. The all-S sum is 2*4^5*393216 by permutation invariance and mean row weight 8 (the equality is for the sum even for unbalanced flips). Each substitution adds exactly 24 times the product of the root high-row column sum and the next four full column sums, since sum(W)-sum(S)=56-32. Root weights are (2,2,2,4,4,8,2), later weights (4,4,4,4,4,8,4). Consequently the cheapest 11360 replacements exhaust the entire available mass 2*4^5*(6561-6144)*64. More are impossible under G<=6561 in this class. Uniform W at the bottom cannot work.

A feasible placement uses balanced mask 30 and W only when each of the first three product digits belongs to bitset 95 and the remaining two to bitset 71 (zero-based). This gives 6^3*4^2=3456 replacements, G=6544 by exact enumeration in verify_terminal_budget.py. No global optimality or floating point guarantee. N2048 savings 10,616,832 adds, insufficient by themselves to explain away the D6 proxy deficit. Not timed.

## Practical experiment

Iteration 043 Milan run 49421177281 repeat N2048 hybrid D5 100.23 vs control 112.47. Keep D4. The permutation P(i,j)=16*h*floor(j/16)+16*i+j%16 commutes with subtraction. Form P(T1), P(T2), P(T3), P(T4) directly in terminal Winograd scratch, retaining the T2 buffer until T4. Four fewer B copies per terminal node, 179830784 logical bytes of copy reads plus writes removed at N2048 (not DRAM traffic). Generate with packed_forms.py. The sweep now compares control and candidate in ABBA order. Original 043 sweep remains at 8abe8b4.

[Run 49422200362](https://github.com/555tery/autoprize-orbit-gemm/actions/runs/49422200362) EPYC 9V74 proxy, full FP64 reference checks passed for 64/256/1024/2048. N1024 127.98/129.11 control vs 129.87/130.35 packed (+1.22% on means, first packed jitter 3.66%). N2048 141.59/139.36 vs 139.85/139.60 (-0.54%). Neither warrants submission. Prioritize N1024 paired Milan validation. No official POST.
