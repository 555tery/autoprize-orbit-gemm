from verify_fused import U,V,W
# Formal product coefficients: vector in Z^7.
def unit(i):return tuple(int(j==i-1) for j in range(7))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def neg(a):return tuple(-x for x in a)
x=unit(1)
c0=add(x,unit(2))
x=add(x,unit(6))
y=unit(5)
t=add(x,unit(7))
c3=add(t,y)
c2=add(t,neg(unit(4)))
c1=add(add(x,y),unit(3))
assert (c0,c1,c2,c3)==tuple(tuple(w) for w in W)
# Verify the packed address mapping for every selected tile size.
for h in (32,64,128):
    for r,w in ((2,16),(4,8)):
        assert {i*h+r*k+t for i in range(0,h,r) for k in range(h) for t in range(r)}==set(range(h*h))
        assert {k*w+t for k in range(h) for t in range(w)}==set(range(h*w))
        assert (3*r*(w//8)+w//8+1)<=16
print('PASS: shared-prefix coefficient identity and six packed layout bijections')
