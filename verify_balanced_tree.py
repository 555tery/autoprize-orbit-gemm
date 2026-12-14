"""Exact coordinatewise growth certificate for signed rank-seven orbit.
The bound is on absolute bilinear expansion, not FP32 forward error."""
from itertools import product
Q=((2,2,0,0,0,0,0),(2,0,2,0,4,4,0),(0,2,0,4,0,4,2),(0,0,2,0,0,0,2))
R=tuple(map(sum,Q))
MASK=30
# For each output block, sum of weights in either orientation is equal.
for row in Q:
 assert sum(v for i,v in enumerate(row) if MASK>>i&1)*2==sum(row)
# Row flip swaps quadrants 0<->2, 1<->3.
def profile(d):
 if d==0:return (1,)
 v=profile(d-1)
 stride=4**(d-2) if d>=2 else 0
 return tuple(sum(w*v[j^(2*stride) if d>=2 and MASK>>p&1 else j] for p,w in enumerate(row)) for row in Q for j in range(len(v)))
for d in range(1,7):
 v=profile(d)
 assert len(v)==4**d
 assert v==tuple(r*8**(d-1) for r in R for _ in range(4**(d-1)))
 assert max(v)==12*8**(d-1)
 print('PASS depth',d,'coordinates',len(v),'absolute growth',max(v),'normalized',max(v)//2**d)
# Check optimality of max at depth 2 among binary child row orientations.
peaks=[]
for mask in range(128):
 v=[sum(w*R[j^(2 if mask>>p&1 else 0)] for p,w in enumerate(row)) for row in Q for j in range(4)]
 peaks.append(max(v))
assert min(peaks)==96 and peaks[MASK]==96
# Same dimension: leaf classical absolute product bound is (n/2^d)*max|A|*max|B|.
assert 12*8**5//2**6==6144<9**4
n=2048
f0=7**4*(n//16)**3;l0=sum(15*7**i*(n//2**(i+1))**2 for i in range(4))
for d in (5,6):
 f=7**d*(n//2**d)**3;l=sum(18*7**i*(n//2**(i+1))**2 for i in range(d))
 print('COST depth',d,'leaf multiplications',f,'linear additions',l,'nominal reduction',1-(2*f+l)/(2*f0+l0))
