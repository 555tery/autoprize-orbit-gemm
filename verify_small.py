from itertools import product
for n in (8,16,32,64):
    for chains in (1,2,4):
        for xor in (0,1,3):
            p=[[(z+i)^xor for z in range(0,n,chains)] for i in range(chains)]
            assert sorted(sum(p,[]))==list(range(n))
            for a,b in product(range(n),repeat=2):
                assert sum(int(k==a)*int(k==b) for row in p for k in row)==int(a==b)
print('PASS: every tested coset partition and XOR permutation preserves contraction')
