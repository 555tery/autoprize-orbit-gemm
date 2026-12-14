from generate_retain8 import schedule,variants
import re
def reg(s):return int(s.removeprefix('%%ymm'))
def mem(s):return int(s.split('(')[0])//4,s[-3]
for v in range(1,len(variants)+1):
    regs={};out={};loads=0;shuffles=0
    for line in schedule(v):
        op,rest=line.split(' ',1);a=rest.split(', ')
        if op=='vmovups':
            if a[0].startswith('%%'):
                off,p=mem(a[1]);assert p=='c'
                for l,x in enumerate(regs[reg(a[0])]):assert off+l not in out;out[off+l]=x
            else:
                off,p=mem(a[0]);assert p=='b'
                regs[reg(a[1])]=[('b',off+l) for l in range(8)];loads+=1
        elif op=='vbroadcastf128':
            off,p=mem(a[0]);assert p=='a'
            regs[reg(a[1])]=[('a',off+l%4) for l in range(8)];loads+=1
        elif op=='vpermilps':
            imm=int(a[0][1:]);x=regs[reg(a[1])]
            regs[reg(a[2])]=[x[4*(l//4)+((imm>>(2*(l%4)))&3)] for l in range(8)];shuffles+=1
        elif op in ('vmulps','vfmadd231ps'):
            x,y=regs[reg(a[0])],regs[reg(a[1])];d=reg(a[2])
            p=[frozenset([(u[1],w[1])]) for u,w in zip(x,y)]
            assert all(u[0]=='a' and w[0]=='b' for u,w in zip(x,y))
            if op=='vfmadd231ps':
                assert all(not u&w for u,w in zip(p,regs[d]))
                p=[u|w for u,w in zip(p,regs[d])]
            regs[d]=p
        elif op=='vaddps':
            x,y=regs[reg(a[0])],regs[reg(a[1])]
            assert all(not u&w for u,w in zip(x,y))
            regs[reg(a[2])]=[u|w for u,w in zip(x,y)]
        else:raise AssertionError(op)
    assert len(out)==64
    for i in range(8):
        for j in range(8):assert out[8*i+j]==frozenset((8*i+k,8*k+j) for k in range(8))
    print('PASS',v,'operand loads',loads,'shuffles',shuffles,'exact 512 monomials')
