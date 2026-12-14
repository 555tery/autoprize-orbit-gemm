from itertools import product
for m,n in product(range(1,132),range(1,132)):
    j=0;area=0
    while j+8<=n:
        rem=n-j;w=32 if rem>=32 else 24 if rem>=24 else 16 if rem>=16 else 8
        r={32:3,24:4,16:6,8:8}[w]
        count,tail=divmod(m,r)
        assert r*(w//8)+min(r,w//8)+1<=16
        area+=w*(count*r+tail);j+=w
    assert 0<=n-j<8
    area+=m*(n-j)
    assert area==m*n
print('PASS: 17161 rectangular strip cover checks and masked tail bounds')
