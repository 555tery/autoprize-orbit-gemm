from itertools import product
for n in range(32,257,16):
    for mode in (1,2):
        rows=[];i=0
        while i+6<=n:rows.append((i,6));i+=6
        while i<n:rows.append((i,2));i+=2
        A=set(i for i,r in rows) if mode==1 else set()
        seen=set()
        for j in range(0,n,16):
            B=False
            for i,r in rows:
                newa=mode==2 and j==0
                newb=i==0
                if newa:assert i not in A;A.add(i)
                else:assert i in A
                if newb:assert not B;B=True
                else:assert B
                for x,y in product(range(i,i+r),range(j,j+16)):
                    assert (x,y) not in seen;seen.add((x,y))
                assert i*n+r*n<=n*n
        assert len(seen)==n*n and len(A)==len(rows)
print('PASS: first-use dependencies, exact cover and packing bounds for 30 configurations')
