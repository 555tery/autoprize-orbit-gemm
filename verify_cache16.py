from generate_fixed16 import cache_variants,tile_cached,tile
from itertools import product
import re
def symbolic(lines):
    reg={};out={}
    for line in lines:
        op=line.split()[0];v=list(map(int,re.findall(r'%%ymm(\d+)',line)))
        assert all(0<=x<16 for x in v)
        if op=='vmovups' and '(%[b])' in line:
            idx=int(re.search(r' (\d+)\(',line)[1])//4;reg[v[0]]=[('B',idx+j) for j in range(8)]
        elif op in ('vbroadcastss','vbroadcastf128'):
            idx=int(re.search(r' (\d+)\(',line)[1])//4
            reg[v[0]]=[('A',idx)]*8 if op=='vbroadcastss' else [('A',idx+j%4) for j in range(8)]
        elif op=='vpermilps':
            imm=int(re.search(r'\$(\d+)',line)[1])
            reg[v[1]]=[reg[v[0]][(j//4)*4+((imm>>(2*(j%4)))&3)] for j in range(8)]
        elif op in ('vmulps','vfmadd231ps'):
            terms=[{(a,b)} for a,b in zip(reg[v[0]],reg[v[1]])]
            if op=='vfmadd231ps':
                for t,p in zip(terms,reg[v[2]]):
                    assert not t&p;t.update(p)
            reg[v[2]]=terms
        elif op=='vmovups' and '(%[c])' in line:
            idx=int(re.search(r', (\d+)\(',line)[1])//4
            for j,p in enumerate(reg[v[0]]):
                assert idx+j not in out;out[idx+j]=p
        else:raise ValueError(line)
    return out
for v,(parts,cached,mode) in enumerate(cache_variants,17):
    row=0;combined={};load_a=load_b=shuffle=0
    for r in parts:
        lines=tile_cached(row,r,cached,mode);o=symbolic(lines)
        assert not set(combined)&set(o);combined.update(o);row+=r
        load_a+=sum('(%[a])' in x for x in lines);load_b+=sum('(%[b])' in x for x in lines)
        shuffle+=sum(x.startswith('vpermilps') for x in lines)
    assert len(combined)==256
    for i,j in product(range(16),repeat=2):
        assert combined[16*i+j]=={(('A',16*i+k),('B',16*k+j)) for k in range(16)}
    print(f'VARIANT {v}: A loads={load_a} B loads={load_b} shuffles={shuffle}')
print('PASS: 32768 exact monomials in cached-register schedules, no reads of C')
