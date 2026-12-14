for n in range(32,257,16):
    rows=[];i=0
    while i+6<=n:rows.append((i,6));i+=6
    while i<n:rows.append((i,2));i+=2
    packed=set();covered=set()
    for i,r in rows:
        for k in range(n):
            for t in range(r):
                q=i*n+r*k+t
                assert q not in packed
                packed.add(q)
        for j in range(0,n,16):
            for a in range(i,i+r):
                for b in range(j,j+16):
                    assert (a,b) not in covered
                    covered.add((a,b))
    assert packed==set(range(n*n))
    assert len(covered)==n*n
    for j in range(0,n,16):
        assert max(16*k+t for k in range(n) for t in range(16))==16*n-1
print('PASS: exact packed address bijections and output cover, 15 sizes')
