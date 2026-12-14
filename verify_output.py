from itertools import product
from verify_fused import U,V,W
for i,j in product(range(4),repeat=2):
 p=[U[t][i]*V[t][j] for t in range(7)]
 c11,c22,c12,c21=p[0],p[4],p[5],p[6]
 u2=c11+c12;u3=u2+c21;u4=u2+c22
 c12=u4;c21=u3;c22=u3+c22
 c12+=p[2];c21-=p[3];c11+=p[1]
 assert (c11,c12,c21,c22)==tuple(sum(w[t]*p[t] for t in range(7)) for w in W)
print('PASS: 16 exact delayed-output basis pairs')
