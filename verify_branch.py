from itertools import product
from verify_fused import U,V,W
weights=[sum(map(abs,u))*sum(map(abs,v))*max(abs(w[i]) for w in W) for i,(u,v) in enumerate(zip(U,V))]
assert weights==[1,1,4,4,4,9,4]
for n in (1024,2048):
    h=n//16
    for cutoff in (16,64,144,576,0):
        counts=[0,0]
        for path in product(range(7),repeat=4):
            w=1
            for p in path:w*=weights[p]
            counts[int(not cutoff or w<=cutoff)]+=1
        stop,go=counts
        assert stop+go==7**4
        flops=2*stop*h**3+2*go*7*(h//2)**3
        print('N',n,'cutoff',cutoff,'stopped',stop,'deeper',go,'scalar multiplication-work ratio',flops/(2*7**4*h**3))
print('PASS: exact path counts and local coefficient weights')
