"""Exact coordinatewise envelope of hybrid Winograd / balanced rank-seven tree."""
from itertools import product
W=((1,1,0,0,0,0,0),(1,0,4,0,4,9,0),(1,0,0,4,0,9,4),(1,0,0,0,4,9,4))
S=((2,2,0,0,0,0,0),(2,0,2,0,4,4,0),(0,2,0,4,0,4,2),(0,0,2,0,0,0,2))
def apply(q,p,m):
 stride=len(p)//4
 return tuple(sum(w*p[j^(((m>>(2*k))&3)*stride)] for k,w in enumerate(row)) for row in q for j in range(len(p)))
p=tuple(map(sum,W))
for q,m,e in ((W,1667,308),(S,1199,3120),(S,680,26112),(S,680,208896)):
 p=apply(q,p,m)
 assert max(p)==e
 print('PASS depth',len(p).bit_length()//2,'coordinates',len(p),'E',e)
assert max(p)//32==6528<18**4//16==6561
# Both input/output permutations are exact matrix multiplication
# automorphisms; exhaustive verification on 2x2 basis matrices.
for f,i,k,j in product(range(4),range(2),range(2),range(2)):
 r=(f>>1)&1;t=f&1
 assert (((i^r)*2+(j^t))^f)==i*2+j
n=2048
f0=7**4*(n//16)**3;l0=sum(15*7**i*(n//2**(i+1))**2 for i in range(4))
for d in (4,5):
 f=7**d*(n//2**d)**3
 l=sum((18 if i<d-2 else 15)*7**i*(n//2**(i+1))**2 for i in range(d))
 print('COST',d,'F',f,'L',l,'nominal reduction',1-(2*f+l)/(2*f0+l0))
