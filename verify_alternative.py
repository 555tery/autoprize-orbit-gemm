from itertools import product
def Aenc(a):return a[0],a[1],a[0]-a[2],a[3]
def Benc(b):return b[0],b[1]-b[0],b[2],b[3]
def Cdec(c):return c[0],c[1],c[3]-c[2],c[3]
def core(a,b,mul=lambda x,y:x*y):
    aa,ab,s3,ad=a;be,t1,bg,bh=b
    s2=ad-s3;t2=bh-t1
    p1=mul(aa,be);p6=mul(s2,t2);p5=mul(s2+aa,t1)
    p7=mul(s3,t2-be);p3=mul(ab-s2,bh);p4=mul(ad,t2-bg);p2=mul(ab,bg)
    u4=p1+p6+p5
    return p1+p2,u4+p3,p5+p4,u4+p7
for i,j in product(range(4),repeat=2):
    a=tuple(int(k==i) for k in range(4));b=tuple(int(k==j) for k in range(4))
    ref=tuple(sum(a[2*r+z]*b[2*z+t] for z in range(2)) for r,t in product(range(2),repeat=2))
    assert Cdec(core(Aenc(a),Benc(b)))==ref
print('PASS: 16 exact basis pairs for alternative basis')
# Exact recursive integer verification with elementwise vector addition,
# independent of C storage and SIMD. Use a small vector class.
class V(tuple):
    def __add__(self,b):return V(x+y for x,y in zip(self,b))
    def __sub__(self,b):return V(x-y for x,y in zip(self,b))
def transform(x,d,fn):
    if not d:return x
    q=len(x)//4
    return V(y for block in fn(tuple(V(transform(x[i*q:(i+1)*q],d-1,fn)) for i in range(4))) for y in block)
def rec(a,b,d):
    if not d:return V([a[0]*b[0]])
    q=len(a)//4
    A=tuple(V(a[i*q:(i+1)*q]) for i in range(4));B=tuple(V(b[i*q:(i+1)*q]) for i in range(4))
    return V(y for block in core(A,B,lambda x,y:rec(x,y,d-1)) for y in block)
def morton(a,n):
    if n==1:return V(a)
    h=n//2
    return V(x for i,j in product(range(2),repeat=2) for x in morton([a[(i*h+r)*n+j*h+t] for r,t in product(range(h),repeat=2)],h))
for n in (2,4,8):
    d=n.bit_length()-1
    for i,j in product(range(n*n),repeat=2):
        a=[int(k==i) for k in range(n*n)];b=[int(k==j) for k in range(n*n)]
        ref=[0]*(n*n)
        if i%n==j//n:ref[(i//n)*n+j%n]=1
        assert transform(rec(transform(morton(a,n),d,Aenc),transform(morton(b,n),d,Benc),d),d,Cdec)==morton(ref,n)
    print(f'PASS: {n}x{n}, {n**4} exact recursive basis pairs',flush=True)
