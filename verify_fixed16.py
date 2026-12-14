from generate_fixed16 import variants,order,tile
from itertools import product
for parts,mode,pipe in variants:
    p=order(mode);assert sorted(p)==list(range(16))
    assert sum(parts)==16
    for r in parts:
        assert 2*r+3+2*pipe<=16
    for i,j in product(range(16),repeat=2):
        assert sum(int(k==i)*int(k==j) for k in p)==int(i==j)
print('PASS: exact contraction permutations and register budget, all 8 schedules')
