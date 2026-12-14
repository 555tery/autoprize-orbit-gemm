import random
from itertools import product
def morton(i,j,d):
    z=0
    for b in reversed(range(d)):z=4*z+2*((i>>b)&1)+((j>>b)&1)
    return z
# Independent recursive implementation matching old transform.
def encode(a,d,side):
    if not d:return [a[0][0]]
    h=len(a)//2;q=h*h
    v=[x for i in (0,h) for j in (0,h) for x in encode([r[j:j+h] for r in a[i:i+h]],d-1,side)]
    for z in range(q):
        if side==0:v[2*q+z]=v[z]-v[2*q+z]
        else:v[q+z]-=v[z]
    return v
def decode(v,d):
    if not d:return [[v[0]]]
    q=len(v)//4;v=v[:]
    for z in range(q):v[2*q+z]=v[3*q+z]-v[2*q+z]
    a,b,c,e=[decode(v[i*q:(i+1)*q],d-1) for i in range(4)]
    return [x+y for x,y in zip(a,b)]+[x+y for x,y in zip(c,e)]
def cube(src,d,side):
    m=1<<d;out=[None]*(m*m);seen=set()
    for fixed in range(m):
        mask=fixed if side==2 else (m-1)^fixed
        bits=[b for b in range(d) if mask>>b&1]
        for root in range(m):
            if root&mask:continue
            coords=[]
            for v in range(1<<len(bits)):
                idx=root|sum(1<<b for u,b in enumerate(bits) if v>>u&1)
                coords.append((idx,fixed) if side==0 else (fixed,idx))
            x=[src[morton(i,j,d)] if side==2 else src[i][j] for i,j in coords]
            for b in (reversed(range(len(bits))) if side==2 else range(len(bits))):
                for v in range(len(x)):
                    if side==2 and not v>>b&1:x[v]=x[v|(1<<b)]-x[v]
                    if side!=2 and v>>b&1:x[v]=x[v^(1<<b)]-x[v] if side==0 else x[v]-x[v^(1<<b)]
            for (i,j),val in zip(coords,x):
                assert (i,j) not in seen;seen.add((i,j))
                out[i*m+j if side==2 else morton(i,j,d)]=val
    assert len(seen)==m*m
    return out
rng=random.Random(731)
for d in range(1,5):
    m=1<<d
    for trial in range(20):
        a=[[rng.randrange(-999,1000) for j in range(m)] for i in range(m)]
        for side in (0,1):assert cube(a,d,side)==encode(a,d,side)
        v=[rng.randrange(-999,1000) for i in range(m*m)]
        assert cube(v,d,2)==[x for r in decode(v,d) for x in r]
print('PASS: 240 exact recursive/cube comparisons, all depths 1–4')
