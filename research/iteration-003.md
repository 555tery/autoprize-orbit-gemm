# Iteration 003: sparse tensor-factor coordinate basis

Methodological transfer from C-91 (Boolean-cube coordinate sparsity) and B-20 (monomial representations): exploit a tensor-product indexing of block coordinates, apply sparse changes of basis separately on each tensor factor, and isolate equivalent algorithms. No theorem in the index directly yields a faster GEMM.

Known prior art: Karstadt–Schwartz, Matrix Multiplication, a Little Faster, JACM 2020, DOI 10.1145/3364504 (12-addition alternative-basis rank-7 core); Schwartz et al., Alternative Basis matrix multiplication is fast and stable, Numer. Math. 2026, DOI 10.1007/s00211-026-01531-9. Rank-48 4x4 real algorithms also exist (https://fmm.univ-lille.fr/4x4x4.html); not implemented here.

Derived concrete Winograd coordinates A=(a,b,a-c,d), B=(e,f-e,g,h), output C'=(C11,C12,C22-C21,C22). A and B encoding and output decoding each cost one addition per 2x2 coordinate. The internal core uses three A additions, three B additions, six C additions, seven products. Distinct tensor-factor maps commute; all recursive basis pairs are tested for n=2,4,8. Use contiguous recursive quadrant layout, with classical packed leaf kernels. Extra whole-input encoding/decoding and memory traffic may erase the arithmetic benefit; measure.

For uniform depth d and N divisible by 2^d, core addition cost is 4N^2((7/4)^d-1) instead of 5N^2((7/4)^d-1); the three basis transforms together add 3dN^2/4, excluding copies. The difference is N^2((7/4)^d-1-3d/4), positive for d>=2. No new rank claim. Test against same-runner baseline at 512,1024,2048. Official judge tolerance not inferred from the local error criterion.
