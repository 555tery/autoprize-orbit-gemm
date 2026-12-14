from itertools import product
# Coefficient supports, independent of generated C implementation.
U=((1,0,0,0),(0,1,0,0),(1,1,-1,-1),(0,0,0,1),(0,0,1,1),(-1,0,1,1),(1,0,-1,0))
V=((1,0,0,0),(0,0,1,0),(0,0,0,1),(1,-1,-1,1),(-1,1,0,0),(1,-1,0,1),(0,-1,0,1))
W=((1,1,0,0,0,0,0),(1,0,1,0,1,1,0),(1,0,0,-1,0,1,1),(1,0,0,0,1,1,1))
for i,j,k in product(range(4),repeat=3):
    expected=int(i//2==k//2 and j%2==k%2 and i%2==j//2)
    assert sum(U[p][i]*V[p][j]*W[k][p] for p in range(7))==expected,(i,j,k)
print('PASS: 64 exact tensor coefficients for directly packed linear forms')
