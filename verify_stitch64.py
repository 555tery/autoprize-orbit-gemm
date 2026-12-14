from generate_stitch64 import coords,plan,kernel
for mode in range(1,5):
    seen=set();a=b=f=0
    for i,k in plan(mode):
        p=coords(k)
        for r,j in p:
            assert 0<=i+r<64 and (i+r,j) not in seen
            seen.add((i+r,j))
        code=kernel(k)
        a+=sum(x.startswith('vbroadcastss') for x in code)
        b+=sum(x.startswith('vmovups') and '(%[b])' in x for x in code)
        f+=sum(x.startswith('vfmadd231ps') for x in code)
        assert sum(x.startswith('vmovups %%ymm') for x in code)==len(p)
    assert len(seen)==128 and f==128
    print('PASS',mode,'A loads',a,'B loads',b,'FMAs',f,'per k per 16-column strip')
