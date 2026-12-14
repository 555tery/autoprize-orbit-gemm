#!/usr/bin/env python3
"""Exact row-strip cover via DP, with register-certified AVX2 kernels."""
from functools import lru_cache
from pathlib import Path
SIZES=(64,128,256)
def feasible(r,v):
    return r*v+min(r,v)+1<=16
def plan(n,penalty=0):
    @lru_cache(None)
    def cols(r,left):
        if not left:return (0,())
        opts=[]
        for v in range(1,min(6,left)+1):
            if feasible(r,v):
                cost,tail=cols(r,left-v)
                opts.append((cost+r+v+penalty, (v,)+tail))
        return min(opts,default=(float('inf'),()))
    @lru_cache(None)
    def rows(left):
        if not left:return (0,())
        opts=[]
        for r in range(1,min(8,left)+1):
            a,vs=cols(r,n//8)
            b,rs=rows(left-r)
            opts.append((a+b,((r,vs),)+rs))
        return min(opts)
    return rows(n)
def kernel(n,r,v):
    assert feasible(r,v)
    # Choose the smaller side to keep live. All accumulators stay in YMM.
    keep_a=r<=v
    ac=r*v
    scratch=ac+min(r,v)
    assert scratch<16
    body=[]
    for i in range(ac):body.append(f'vxorps %%ymm{i}, %%ymm{i}, %%ymm{i}')
    body.append('1:')
    if keep_a:
        for i in range(r):body.append(f'vbroadcastss {4*n*i}(%[a]), %%ymm{ac+i}')
        for j in range(v):
            body.append(f'vmovups {32*j}(%[b]), %%ymm{scratch}')
            for i in range(r):body.append(f'vfmadd231ps %%ymm{ac+i}, %%ymm{scratch}, %%ymm{i*v+j}')
    else:
        for j in range(v):body.append(f'vmovups {32*j}(%[b]), %%ymm{ac+j}')
        for i in range(r):
            body.append(f'vbroadcastss {4*n*i}(%[a]), %%ymm{scratch}')
            for j in range(v):body.append(f'vfmadd231ps %%ymm{scratch}, %%ymm{ac+j}, %%ymm{i*v+j}')
    body.extend(['addq $4, %[a]',f'addq ${4*n}, %[b]','decl %k[count]','jnz 1b'])
    for i in range(r):
        for j in range(v):body.append(f'vmovups %%ymm{i*v+j}, {4*n*i+32*j}(%[c])')
    return body
def emit():
    out=['/* Independently generated; MIT. */']
    for n in SIZES:
        _,p=plan(n)
        for r,v in sorted({(r,v) for r,vs in p for v in vs}):
            out.append(f'static inline __attribute__((always_inline)) void mc{n}_{r}_{v}(const float *a,const float *b,float *c){{int count={n};')
            out.append('__asm__ volatile(')
            out.extend('    "'+line+'\\n\\t"' for line in kernel(n,r,v))
            out.append(' : [a] "+&r"(a), [b] "+&r"(b), [count] "+&r"(count) : [c] "r"(c) : "cc", "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');}')
        out.append(f'static void cover{n}(const float *a,const float *b,float *c){{')
        # Group adjacent identical strips and identical column tiles.
        i=0
        while i<len(p):
            r,vs=p[i];end=i+1
            while end<len(p) and p[end]==p[i]:end+=1
            row=sum(x[0] for x in p[:i]);stop=row+r*(end-i)
            out.append(f'for(int i={row};i<{stop};i+={r}){{')
            j=0;col=0
            while j<len(vs):
                v=vs[j];e=j+1
                while e<len(vs) and vs[e]==v:e+=1
                limit=col+8*v*(e-j)
                out.append(f'for(int j={col};j<{limit};j+={8*v})mc{n}_{r}_{v}(a+(size_t)i*{n},b+j,c+(size_t)i*{n}+j);')
                col=limit;j=e
            out.append('}')
            i=end
        out.append('}')
    Path('cover_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
