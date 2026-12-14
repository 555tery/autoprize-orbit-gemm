from generate_cover import SIZES,plan,feasible,kernel
from itertools import product
for n in SIZES:
    cost,p=plan(n);seen=set();i=0;fmas=0
    for r,vs in p:
        j=0
        for v in vs:
            assert feasible(r,v)
            t={(i+x,j+y) for x,y in product(range(r),range(8*v))}
            assert not seen&t;seen|=t
            code=kernel(n,r,v)
            assert sum(x.startswith('vfmadd231ps') for x in code)==r*v
            assert sum(x.startswith('vmovups %%ymm') for x in code)==r*v
            fmas+=r*v;j+=8*v
        assert j==n;i+=r
    assert i==n and len(seen)==n*n and fmas==n*n//8
    print('PASS',n,'cost per k',cost,'FMA per k',fmas,'plan',p)
