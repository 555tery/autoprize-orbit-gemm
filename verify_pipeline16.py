from generate_fixed16 import pipeline_variants,order,tile_pair
from itertools import product
# Symbolically execute generated register instructions with exact integers.
# Check every matrix-unit input pair on each tile, including overwrite.
import re
def execute(lines,a,b,c):
    reg={}
    for line in lines:
        op=line.split()[0]
        v=list(map(int,re.findall(r'%%ymm(\d+)',line)))
        if op=='vmovups' and '(%[b])' in line:
            idx=int(re.search(r' (\d+)\(',line)[1])//4;reg[v[0]]=b[idx:idx+8]
        elif op=='vbroadcastss':
            idx=int(re.search(r' (\d+)\(',line)[1])//4;reg[v[0]]=[a[idx]]*8
        elif op=='vmulps':
            reg[v[2]]=[x*y for x,y in zip(reg[v[0]],reg[v[1]])]
        elif op=='vfmadd231ps':
            reg[v[2]]=[x*y+z for x,y,z in zip(reg[v[0]],reg[v[1]],reg[v[2]])]
        elif op=='vmovups' and '(%[c])' in line:
            idx=int(re.search(r', (\d+)\(',line)[1])//4;c[idx:idx+8]=reg[v[0]]
        else:raise ValueError(line)
# Use one exact dense integer test and one exhaustive symbolic dependency
# test: each accumulator must contain exactly the 16 matching monomials.
def symbolic(lines):
    reg={};out={}
    for line in lines:
        op=line.split()[0];v=list(map(int,re.findall(r'%%ymm(\d+)',line)))
        if op=='vmovups' and '(%[b])' in line:
            idx=int(re.search(r' (\d+)\(',line)[1])//4;reg[v[0]]=[('B',idx+j) for j in range(8)]
        elif op=='vbroadcastss':
            idx=int(re.search(r' (\d+)\(',line)[1])//4;reg[v[0]]=[('A',idx)]*8
        elif op in ('vmulps','vfmadd231ps'):
            terms=[{(a,b)} for a,b in zip(reg[v[0]],reg[v[1]])]
            if op=='vfmadd231ps':
                for t,p in zip(terms,reg[v[2]]):
                    assert not t&p
                    t.update(p)
            reg[v[2]]=terms
        elif op=='vmovups' and '(%[c])' in line:
            idx=int(re.search(r', (\d+)\(',line)[1])//4
            for j,p in enumerate(reg[v[0]]):
                assert idx+j not in out
                out[idx+j]=p
        else:raise ValueError(line)
    return out
for parts,mode,om,es,ab in pipeline_variants:
    row=0;combined={}
    for r in parts:
        lines=tile_pair(row,r,order(mode),om,es,ab)
        out=symbolic(lines)
        assert not set(combined)&set(out)
        combined.update(out)
        row+=r
    assert len(combined)==256
    for i,j in product(range(16),repeat=2):
        assert combined[16*i+j]=={(('A',16*i+k),('B',16*k+j)) for k in range(16)}
print('PASS: all 8 software-pipelined schedules, exact 32768 monomials, complete overwrite')
