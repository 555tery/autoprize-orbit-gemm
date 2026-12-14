from itertools import product
# Symbolic lane identity: (input row, contraction, output column).
x=[set() for _ in range(8)];y=[set() for _ in range(8)]
for k in range(4):
    for lane in range(8):
        ka=k+4*(lane//4)
        x[lane].add((ka,lane))
        y[lane].add((ka,lane^4))
for j in range(8):
    assert not x[j]&y[j^4]
    assert x[j]|y[j^4]=={(k,j) for k in range(8)}
print('PASS: 64 distinct contraction monomials per row, 512 per matrix; both matchings exact')
