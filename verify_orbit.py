from itertools import product
def winograd(A,B):
 a,b,c,d=A;e,f,g,h=B
 s1=c+d;s2=s1-a;s3=a-c;s4=b-s2
 t1=f-e;t2=h-t1;t3=h-f;t4=t2-g
 p1=a*e;p2=b*g;p3=s4*h;p4=d*t4;p5=s1*t1;p6=s2*t2;p7=s3*t3
 u2=p1+p6;u3=u2+p7;u4=u2+p5
 return (p1+p2,u4+p3,u3-p4,u3+p5)
def perm(A,r,c):return tuple(A[2*(i^r)+(j^c)] for i,j in product(range(2),repeat=2))
for r,k,t in product(range(2),repeat=3):
 for a,b in product(range(4),repeat=2):
  A=tuple(int(x==a) for x in range(4));B=tuple(int(x==b) for x in range(4))
  C=perm(winograd(perm(A,r,k),perm(B,k,t)),r,t)
  ref=tuple(sum(A[2*i+z]*B[2*z+j] for z in range(2)) for i,j in product(range(2),repeat=2))
  assert C==ref,(r,k,t,a,b,C,ref)
print('PASS: 128 exact basis-pair tests, all 8 coordinate actions')

# Direct product of coordinate actions over recursive levels: all eight
# actions preserve the same bilinear map. Composition is XOR.
for x,y in product(range(8), repeat=2):
    a=tuple(range(4))
    assert perm(perm(a,x&1,(x>>1)&1),y&1,(y>>1)&1)==perm(a,(x^y)&1,((x^y)>>1)&1)
print('PASS: 64 coordinate-action composition tests')
