"""Finite orbit audit and mixed-depth absolute-form bound.
No global tensor-rank or additive-complexity optimality claim."""
from itertools import product
from collections import Counter
from functools import lru_cache
U=((1,0,0,0),(0,1,0,0),(1,1,-1,-1),(0,0,0,1),(0,0,1,1),(-1,0,1,1),(1,0,-1,0))
V=((1,0,0,0),(0,0,1,0),(0,0,0,1),(1,-1,-1,1),(-1,1,0,0),(1,-1,0,1),(0,-1,0,1))
W=((1,1,0,0,0,0,0),(1,0,1,0,1,1,0),(1,0,0,-1,0,1,1),(1,0,0,0,1,1,1))
G=[p for p in product((-1,0,1),repeat=4) if abs(p[0]*p[3]-p[1]*p[2])==1]
def inv(p):
 a,b,c,d=p;det=a*d-b*c;return tuple(x*det for x in (d,-b,-c,a))
def mul(a,b):return (a[0]*b[0]+a[1]*b[2],a[0]*b[1]+a[1]*b[3],a[2]*b[0]+a[3]*b[2],a[2]*b[1]+a[3]*b[3])
def tr(p):return (p[0],p[2],p[1],p[3])
def trans(m):return tuple(zip(*m))
def forms(f,p,q):return tuple(mul(mul(tr(inv(p)),r),tr(q)) for r in f)
def output(p,r):return trans(tuple(mul(mul(p,f),inv(r)) for f in trans(W)))
def admissible(m):return all(abs(x)<=1 for r in m for x in r)
def support(m):return sum(x!=0 for r in m for x in r)
def weights(a,b,w):return tuple(tuple(abs(v)*sum(map(abs,a[i]))*sum(map(abs,b[i])) for i,v in enumerate(r)) for r in w)
def growth(a,b,w):return max(map(sum,weights(a,b,w)))
@lru_cache(None)
def cost(m):
 rows=tuple(tuple(v*(i+1) for i,v in enumerate(r) if v) for r in m)
 @lru_cache(None)
 def go(rows,nxt):
  best=sum(max(0,len(r)-1) for r in rows);pairs=Counter()
  for r in rows:
   for i,x in enumerate(r):
    for y in r[i+1:]:
     if abs(x)>abs(y):x,y=y,x
     sg=1 if x>0 else -1;pairs[sg*x,sg*y]+=1
  for (x,y),num in pairs.items():
   if num<2:continue
   new=[]
   for r in rows:
    sg=1 if x in r and y in r else -1 if -x in r and -y in r else 0
    new.append(tuple(sorted([v for v in r if v not in (sg*x,sg*y)]+[sg*nxt],key=abs)) if sg else r)
   best=min(best,1+go(tuple(new),nxt+1))
  return best
 return go(rows,len(m[0])+1)
def check(a,b,w):
 for i,j,k in product(range(4),repeat=3):
  assert sum(a[p][i]*b[p][j]*w[k][p] for p in range(7))==int(i//2==k//2 and j%2==k%2 and i%2==j//2)
def main():
 A={(p,q):forms(U,p,q) for p,q in product(G,repeat=2)}
 B={(q,r):forms(V,q,r) for q,r in product(G,repeat=2)}
 C={(p,r):output(p,r) for p,r in product(G,repeat=2)}
 counts=Counter();supports=Counter();seen=set()
 for p,q,r in product(G,repeat=3):
  a,b,w=A[p,q],B[q,r],C[p,r]
  if not all(map(admissible,(a,b,w))):continue
  if (a,b,w) not in seen:check(a,b,w);seen.add((a,b,w))
  e=growth(a,b,w)
  counts[cost(a),cost(b),cost(w),e]+=1
  supports[support(a),support(b),support(w),e]+=1
 expected={(5,4,7,14):3072,(5,5,8,12):1536,(4,5,7,14):3072,(4,4,7,18):3072,(4,4,8,20):3072}
 assert len(G)==40 and counts==expected,(counts,expected)
 print('PASS',sum(counts.values()),'admissible triples;',len(seen),'distinct tensors')
 print('CSE classes',sorted(counts.items()),'support classes',sorted(supports.items()))
 a,b,w=forms(U,(-1,0,-1,1),(-1,0,-1,1)),forms(V,(-1,0,-1,1),(-1,0,0,-1)),output((-1,0,-1,1),(-1,0,0,-1))
 assert (a,b,w)==(((1,1,0,0),(0,-1,0,0),(0,0,1,0),(0,-1,0,1),(1,0,-1,0),(0,-1,-1,0),(0,0,1,1)),((1,0,0,0),(1,0,-1,0),(0,1,0,-1),(0,0,1,-1),(-1,1,0,0),(1,0,0,-1),(0,0,0,-1)),((1,1,0,0,0,0,0),(1,0,1,0,1,1,0),(0,1,0,1,0,-1,-1),(0,0,1,0,0,0,-1)))
 q=weights(a,b,w);assert growth(a,b,w)==12
 feasible=[]
 for mask in range(128):
  d=[3+((mask>>j)&1) for j in range(7)]
  e=max(sum(q[i][j]*12**d[j] for j in range(7)) for i in range(4))
  f=sum(7**x*8**(4-x) for x in d)
  if e<=18**4:feasible.append((f,e,mask,d))
 f,e,mask,d=min(feasible)
 assert (f,e,mask)==(17836,96768,71)
 n=2048
 l0=sum(15*7**i*(n//2**(i+1))**2 for i in range(4))
 l1=18*(n//2)**2+sum(18*7**i*(n//2**(i+2))**2 for depth in d for i in range(depth))
 f0=7**4*8*64**3;f1=f*64**3
 print('PASS mixed tree',d,'growth',e,'baseline',18**4,'leaf multiplications',f1,'baseline',f0,'linear additions',l1,l0,'ideal arithmetic reduction',1-(2*f1+l1)/(2*f0+l0))
if __name__=='__main__':main()
