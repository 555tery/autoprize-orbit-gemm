from itertools import product
def order(n,d,r=0,c=0,stride=None):
    if stride is None:stride=n
    if not d:return [(r+i)*stride+c+j for i,j in product(range(n),repeat=2)]
    h=n//2
    return [x for i,j in product(range(2),repeat=2) for x in order(h,d-1,r+i*h,c+j*h,stride)]
for n in (2,4,8,16,32,64):
    for d in range(n.bit_length()):
        p=order(n,d)
        assert sorted(p)==list(range(n*n))
        if d:
            h=n//2;q=h*h
            for i,j in product(range(2),repeat=2):
                assert all((x//n)//h==i and (x%n)//h==j for x in p[(2*i+j)*q:(2*i+j+1)*q])
print('PASS: recursive quadrant layout is a bijection, all tested depths')
