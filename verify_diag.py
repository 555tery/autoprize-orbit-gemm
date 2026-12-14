from itertools import product
for g in (1,2,3):
    seen=set()
    for group,v,h,t in product(range(g),range(4),range(2),range(4)):
        pair=(4*group+t,4*h+(t^v))
        assert pair not in seen
        seen.add(pair)
    assert seen==set(product(range(4*g),range(8)))
    assert 4*g+g+1<=16
    for t,j in product(range(4),range(4)):
        assert (t^(j^t))==j
print('PASS: diagonal exact covers 4x8, 8x8, 12x8 and register budgets')
