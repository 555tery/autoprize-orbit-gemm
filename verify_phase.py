from math import gcd
for n in range(1,8):
    q=8//gcd(n,8);v=n//gcd(n,8)
    assert q*n==8*v
    pairs=[((8*t+l)//n,(8*t+l)%n) for t in range(v) for l in range(8)]
    assert len(set(pairs))==q*n
    assert set(pairs)=={(k,j) for k in range(q) for j in range(n)}
    for j in range(n):assert [p for p in pairs if p[1]==j]==[(k,j) for k in range(q)]
print('PASS: exact contraction residue partitions for widths 1..7')
