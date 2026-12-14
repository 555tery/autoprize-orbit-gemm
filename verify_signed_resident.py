"""Exact signed-resident output scheduling for the balanced rank-seven tree."""
from itertools import permutations, product
U=[[1,1,0,0],[0,1,0,0],[0,0,1,0],[0,1,0,-1],[1,0,-1,0],[0,1,1,0],[0,0,1,1]]
V=[[1,0,0,0],[1,0,-1,0],[0,1,0,-1],[0,0,1,-1],[1,-1,0,0],[1,0,0,-1],[0,0,0,1]]
W=[[1,-1,0,0,0,0,0],[1,0,1,0,-1,-1,0],[0,-1,0,-1,0,1,1],[0,0,1,0,0,0,1]]
ORDER=[3,4,1,2,5,0,6]
# A block may temporarily store either sign of its partial sum.
# Only previously untouched output blocks may be direct recursion destinations.
def simulate(order):
    rows=[[0]*7 for _ in range(4)];sign=[0]*4;copies=negations=adds=passes=direct=0
    last=[next(p for p in reversed(order) if r[p]) for r in W]
    for p in order:
        dest=[i for i in range(4) if W[i][p]]
        fresh=[i for i in dest if not sign[i]]
        d=fresh[0] if fresh else -1
        direct+=int(d>=0); copies+=max(0,len(fresh)-1)
        if len(dest)>int(d>=0):passes+=1
        for i in dest:
            if not sign[i]:
                sign[i]=W[i][p];rows[i][p]=1
            elif last[i]==p and sign[i]<0:
                # A final reverse subtraction P-old gives the correct sign
                # only if the incoming term has coefficient +1.
                if W[i][p]<0:negations+=1
                rows[i]=[-v for v in rows[i]]
                rows[i][p]=W[i][p];sign[i]=1;adds+=1
            else:
                rows[i][p]=sign[i]*W[i][p];adds+=1
        # singleton outputs would need a sign correction; none here.
    assert sign==[1]*4 and rows==W
    return copies,negations,adds,passes,direct
for i,j,k in product(range(4),repeat=3):
    assert sum(U[p][i]*V[p][j]*W[k][p] for p in range(7))==int(i//2==k//2 and j%2==k%2 and i%2==j//2)
result=simulate(ORDER)
assert result==(0,0,8,5,4),result
best=min(simulate(o)[:2] for o in permutations(range(7)))
assert best==(0,0)
print('PASS exact signed schedule',ORDER,result,'minimum copy/negation counts in restricted schedule',best)
# Four output initializations and 12 nonzero coefficients imply eight
# additions when summing products directly (no output CSE).
assert sum(x!=0 for r in W for x in r)-4==8
