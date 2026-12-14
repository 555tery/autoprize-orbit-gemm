from functools import lru_cache
from itertools import product
Q=((2,2,0,0,0,0,0),(2,0,2,0,4,4,0),(0,2,0,4,0,4,2),(0,0,2,0,0,0,2))
costs=sorted((Q[1][p]+Q[2][p])*a*b*c*d for p in range(7) for a,b,c,d in product(map(sum,zip(*Q)),repeat=4))
assert sum(costs[:11360])*6==2*4**5*(6561-6144)*64
assert costs[11360]>0
@lru_cache(None)
def profile(depth,allowed):
    if depth==1:
        return (2,18,18,18) if allowed else (4,12,12,4)
    g=profile(depth-1,False)
    h=profile(depth-1,True)
    return tuple(sum(w*(h if allowed and (mask[depth]>>p)&1 else g)[j^(len(g)//2 if 30>>p&1 else 0)] for p,w in enumerate(row)) for row in Q for j in range(len(g)))
mask={6:71,5:95,4:95,3:71,2:71}
assert max(profile(6,False))==6144*64
assert max(profile(6,True))==6544*64
print('3456 feasible, at most 11360 terminal W nodes')
