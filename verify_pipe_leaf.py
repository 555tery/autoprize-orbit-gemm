from generate_pipe_leaf import schedule
def r(x):return int(x.removeprefix('%%ymm'))
def mem(x):return int(x.split('(')[0])//4,x.split('%[')[1].split(']')[0]
for v in (2,4):
    for mode in (1,2):
        code=schedule(v,mode);begin=code.index('1:');end=code.index('jnz 1b')
        # Interpret 3 pairs, tracking exact ordered products for each lane.
        regs={};out={}
        def step(line,k):
            op,rest=line.split(' ',1);a=rest.split(', ')
            if op=='vxorps':regs[r(a[2])]=[[] for _ in range(8)]
            elif op=='vbroadcastss':
                off,p=mem(a[0]);assert off in (0,1);regs[r(a[1])]=[('a',int(p[1]),k+off)]*8
            elif op=='vmovaps':
                off,p=mem(a[0]);assert p=='b' and 0<=off<16*v
                regs[r(a[1])]=[('b',k+(off+i)//(8*v),(off+i)%(8*v)) for i in range(8)]
            elif op=='vfmadd231ps':
                x,y=regs[r(a[0])],regs[r(a[1])];d=r(a[2])
                assert all(u[0]=='a' and w[0]=='b' and u[2]==w[1] for u,w in zip(x,y))
                regs[d]=[z+[(u[1],u[2],w[2])] for z,u,w in zip(regs[d],x,y)]
            elif op=='vmovups':
                off,p=mem(a[1]);i=int(p[1])
                for j,z in enumerate(regs[r(a[0])]):out[i,off+j]=z
            else:raise AssertionError(line)
        for x in code[:begin]:step(x,0)
        for k in range(0,6,2):
            for x in code[begin+1:end-4+1]:
                if x.startswith(('addq','decl')):continue
                step(x,k)
        for x in code[end+1:]:step(x,0)
        assert len(out)==16*v
        for i in range(2):
            for j in range(8*v):assert out[i,j]==[(i,k,j) for k in range(6)],(v,mode,i,j,out[i,j])
        print('PASS',v,mode,'exact ordered FMA products for three periods')
