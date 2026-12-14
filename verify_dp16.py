from generate_fixed16 import dp_variants,tile_cached
from verify_cache16 import symbolic
from itertools import product
for v,parts in enumerate(dp_variants,25):
    row=0;out={}
    for r,c in parts:
        assert 2*r+3+c<=16 and 0<=c<=r
        p=symbolic(tile_cached(row,r,c,1))
        assert not set(out)&set(p);out.update(p);row+=r
    assert row==16 and len(out)==256
    for i,j in product(range(16),repeat=2):
        assert out[16*i+j]=={(('A',16*i+k),('B',16*k+j)) for k in range(16)}
    print('PASS DP',v,parts,flush=True)
