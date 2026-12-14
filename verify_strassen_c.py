from itertools import product
U=((1,0,0,1),(0,0,1,1),(1,0,0,0),(0,0,0,1),(1,1,0,0),(-1,0,1,0),(0,1,0,-1))
V=((1,0,0,1),(1,0,0,0),(0,1,0,-1),(-1,0,1,0),(0,0,0,1),(1,1,0,0),(0,0,1,1))
def unit(k):return tuple(int(i==k) for i in range(7))
def add(a,b,sgn=1):return tuple(x+sgn*y for x,y in zip(a,b))
# Reproduce the overwrite and update order, not merely the final identities.
c11=unit(0);c21=unit(1);c12=unit(2);c22=unit(5)
c22=add(add(add(c22,c11),c21,-1),c12)
c11=add(c11,unit(3));c21=add(c21,unit(3))
c11=add(c11,unit(4),-1);c12=add(c12,unit(4))
c11=add(c11,unit(6))
W=(c11,c12,c21,c22)
for r,k,t in product(range(2),repeat=3):
    def ix(a,b):return 2*a+b
    def perm(a,b,x,y):return ix(a^x,b^y)
    for i,j,z in product(range(4),repeat=3):
        a=perm(i//2,i%2,r,k);b=perm(j//2,j%2,k,t);c=perm(z//2,z%2,r,t)
        assert sum(U[p][a]*V[p][b]*W[c][p] for p in range(7))==int(i//2==z//2 and j%2==z%2 and i%2==j//2)
print('PASS: 512 exact coefficients over eight coordinate actions; all output blocks initialized before update')
