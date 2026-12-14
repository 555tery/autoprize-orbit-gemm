from generate_turn8 import schedule
def reg(s):return int(s.removeprefix('%%ymm'))
def mem(s):return int(s.split('(')[0])//4,s[-3]
for m,n in ((4,16),(8,16),(8,32),(16,16),(16,32),(32,16),(32,32),(16,64)):
    for mode in (1,2):
        regs={};out={};al=bl=0
        for line in schedule(m,n,mode):
            op,rest=line.split(' ',1);x=rest.split(', ')
            if op=='vbroadcastss':
                off,p=mem(x[0]);assert p=='a' and off<m*8
                regs[reg(x[1])]=[('a',off)]*8;al+=1
            elif op=='vmovups':
                if x[0].startswith('%%'):
                    off,p=mem(x[1]);assert p=='c'
                    for j,z in enumerate(regs[reg(x[0])]):assert off+j not in out;out[off+j]=z
                else:
                    off,p=mem(x[0]);assert p=='b' and off+7<8*n
                    regs[reg(x[1])]=[('b',off+j) for j in range(8)];bl+=1
            elif op=='vmovaps':regs[reg(x[1])]=regs[reg(x[0])][:]
            elif op in ('vmulps','vfmadd231ps'):
                a,b=regs[reg(x[0])],regs[reg(x[1])];d=reg(x[2])
                assert all(u[0]=='a' and v[0]=='b' for u,v in zip(a,b))
                z=[[(u[1],v[1])] for u,v in zip(a,b)]
                if op=='vfmadd231ps':z=[p+q for p,q in zip(regs[d],z)]
                regs[d]=z
            else:raise AssertionError(op)
        assert len(out)==m*n
        for i in range(m):
            for j in range(n):assert out[i*n+j]==[(i*8+k,k*n+j) for k in range(8)]
        assert al==8*m*(n//8)-(8*(n//8-1) if mode==2 else 0)
        assert bl==n
        print('PASS',m,n,mode,'A broadcasts',al,'B vectors',bl,'ordered products',m*n*8)
