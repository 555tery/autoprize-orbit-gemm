from itertools import product
def walk(I,J,T,mode):
    if mode==1:
        for t in range(T):
            for l in range(I*J):
                p=I*J-1-l if t&1 else l
                j,i=divmod(p,I)
                yield (I-1-i if j&1 else i,j,t)
    elif mode==2:
        for j,t,l in product(range(J),range(T),range(I)):
            yield (I-1-l if (j*T+t)&1 else l,j,t)
    elif mode==3:
        for i,t,l in product(range(I),range(T),range(J)):
            yield (i,J-1-l if (i*T+t)&1 else l,t)
    elif mode==4:
        for j,l in product(range(J),range(I)):
            i=I-1-l if j&1 else l
            for t in range(T):yield i,j,t
    else:
        for t in range(T):
            for l in range(I*J):
                p=I*J-1-l if t&1 else l
                i,j=divmod(p,J)
                yield (i,J-1-j if i&1 else j,t)
for n in (32,64,128,256):
    I,J=n//4,n//16
    for kstep in (32,64):
        T=(n+kstep-1)//kstep
        for mode in range(1,6):
            path=list(walk(I,J,T,mode))
            assert len(path)==len(set(path))==I*J*T
            last={}
            for i,j,t in path:
                assert 0<=i<I and 0<=j<J
                assert t==last.get((i,j),-1)+1
                last[i,j]=t
            # Model counts only; mode 4 retains C through all T layers.
            counts=[0,0,0,0]
            for (i,j,t),(x,y,z) in zip(path,path[1:]):
                flags=(i==x and t==z,j==y and t==z,i==x and j==y)
                assert sum(flags)<=1
                counts[flags.index(True) if any(flags) else 3]+=1
            print('PASS',n,kstep,mode,'A B C none',*counts)
print('PASS: 40 exact covers, ordered K layers and first-write-before-read')
