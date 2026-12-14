from itertools import product
plans=[
[(i,j,4,16) for i in range(0,64,4) for j in range(0,64,16)],
[(i,j,4,w) for i in range(0,64,4) for j,w in ((0,24),(24,24),(48,16))],
[(i,j,4,24) for i in range(0,64,4) for j in (0,24)]+[(i,48,6,16) for i in range(0,60,6)]+[(60,48,4,16)],
[(i,j,3,32) for i in range(0,60,3) for j in (0,32)]+[(60,0,4,24),(60,24,4,24),(60,48,4,16)],
[(i,j,3,32) for i in range(0,60,3) for j in (0,32)]+[(60,j,4,16) for j in range(0,64,16)],
[(i,j,6,16) for i in range(0,60,6) for j in range(0,64,16)]+[(60,j,4,16) for j in range(0,64,16)]]
for p,plan in enumerate(plans,1):
    seen=set()
    for i,j,r,w in plan:
        t={(i+x,j+y) for x,y in product(range(r),range(w))}
        assert not seen&t;seen|=t
    assert seen==set(product(range(64),repeat=2))
    loads=sum(r+w//8 for i,j,r,w in plan)
    fmas=sum(r*w//8 for i,j,r,w in plan)
    assert fmas==512
    print(f'PASS plan {p}: {len(plan)} tiles, {loads} operand loads per k, {fmas} vector FMAs per k')
