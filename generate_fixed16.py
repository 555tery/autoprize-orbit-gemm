#!/usr/bin/env python3
"""Generate independently scheduled register-resident kernels, no spills.
All addresses are compile-time constants within the 16x16 inputs/outputs."""
from pathlib import Path
# row tile partitions and contraction permutation (a coordinate action).
variants = [
    ([4,4,4,4], 'identity', False),
    ([6,6,4], 'identity', False),
    ([5,5,6], 'identity', False),
    ([4,4,4,4], 'gray', False),
    ([6,6,4], 'xor1', False),
    ([4,4,4,4], 'identity', True),
    ([6,6,4], 'gray', False),
    ([4,4,4,4], 'reverse', True),
]
def order(mode):
    return [k if mode=='identity' else k^(k>>1) if mode=='gray' else k^1 if mode=='xor1' else int(f'{k:04b}'[::-1],2) for k in range(16)]
def tile(row,r,perm,pipeline):
    assert 2*r+3<=16
    acc=list(range(2*r)); br0,br1=2*r,2*r+1
    ar=2*r+2
    if pipeline:assert 2*r+5<=16
    lines=[]
    def load(k,reg):
        lines.extend([f'vmovups {64*k}(%[b]), %%ymm{reg}',f'vmovups {64*k+32}(%[b]), %%ymm{reg+1}'])
    for z,k in enumerate(perm):
        br=br0 if not pipeline or z%2==0 else ar+1
        if not pipeline or z==0:load(k,br)
        for i in range(r):
            lines.append(f'vbroadcastss {64*(row+i)+4*k}(%[a]), %%ymm{ar}')
            for j in range(2):
                dest=acc[2*i+j]
                op='vmulps' if z==0 else 'vfmadd231ps'
                lines.append(f'{op} %%ymm{ar}, %%ymm{br+j}, %%ymm{dest}')
            if pipeline and i==1 and z+1<len(perm):
                load(perm[z+1],ar+1 if br==br0 else br0)
    for i in range(r):
        for j in range(2):lines.append(f'vmovups %%ymm{acc[2*i+j]}, {64*(row+i)+32*j}(%[c])')
    return lines
# Pairwise row scheduling uses two A broadcasts; for r=6 the register
# budget is exactly 12 accumulators + 2 B + 2 A = 16.
pipeline_variants=[
    ([6,6,4], 'identity', 0, False, False),
    ([6,6,4], 'identity', 1, False, False),
    ([6,6,4], 'identity', 0, True, False),
    ([6,6,4], 'identity', 1, True, False),
    ([6,6,4], 'gray', 1, False, False),
    ([4,6,6], 'identity', 1, False, True),
    ([6,4,6], 'identity', 1, True, True),
    ([6,6,4], 'identity', 1, False, True),
]
def tile_pair(row,r,perm,order_mode,early_store,advance_b):
    assert r%2==0 and 2*r+4<=16
    br0,br1,ar0,ar1=range(2*r,2*r+4)
    lines=[]
    def bload(k,j):
        lines.append(f'vmovups {64*k+32*j}(%[b]), %%ymm{br0+j}')
    def aload(i,k):
        lines.append(f'vbroadcastss {64*(row+i)+4*k}(%[a]), %%ymm{ar0+i%2}')
    def fma(z,i,j):
        op='vmulps' if z==0 else 'vfmadd231ps'
        lines.append(f'{op} %%ymm{ar0+i%2}, %%ymm{br0+j}, %%ymm{2*i+j}')
    def store(i,j):
        lines.append(f'vmovups %%ymm{2*i+j}, {64*(row+i)+32*j}(%[c])')
    bload(perm[0],0);bload(perm[0],1)
    aload(0,perm[0]);aload(1,perm[0])
    for z,k in enumerate(perm):
        if z and not advance_b:bload(k,0);bload(k,1)
        for i in range(0,r,2):
            ops=[(i,0),(i,1),(i+1,0),(i+1,1)] if not order_mode else [(i,0),(i+1,0),(i,1),(i+1,1)]
            for a,j in ops:
                fma(z,a,j)
                if early_store and z==len(perm)-1:store(a,j)
                # Last use of B half in this contraction, prefetch next.
                if advance_b and a==r-1 and z+1<len(perm):bload(perm[z+1],j)
                # Last use of broadcast for this row: issue next pair early.
                if j==1:
                    if i+2<r:aload(a+2,k)
                    elif z+1<len(perm):aload(a%2,perm[z+1])
    if not early_store:
        for i in range(r):
            for j in range(2):store(i,j)
    return lines
# Finite register-state model: 2r accumulator registers, 2 B halves,
# 1 scalar scratch, and c live A groups. No register spills.
cache_variants=[
    ([4,4,4,4],4,0),
    ([4,4,4,4],4,1),
    ([6,6,4],1,0),
    ([6,6,4],1,1),
    ([5,5,6],3,0),
    ([5,5,6],3,1),
    ([4,4,4,4],2,0),
    ([4,4,4,4],2,1),
]
def tile_cached(row,r,cached,mode):
    cached=min(cached,16-2*r-3,r)
    assert 2*r+3+cached<=16
    br=2*r; ar=br+2; cr=ar+1
    lines=[]
    for block in range(0,16,4):
        for i in range(cached):
            lines.append(f'vbroadcastf128 {64*(row+i)+4*block}(%[a]), %%ymm{cr+i}')
        for k in range(block,block+4):
            for j in range(2):
                lines.append(f'vmovups {64*k+32*j}(%[b]), %%ymm{br+j}')
            rows=range(r) if not mode else list(range(cached,r))+list(range(cached))
            for i in rows:
                if i<cached:
                    lines.append(f'vpermilps ${85*(k%4)}, %%ymm{cr+i}, %%ymm{ar}')
                else:
                    lines.append(f'vbroadcastss {64*(row+i)+4*k}(%[a]), %%ymm{ar}')
                op='vmulps' if k==0 else 'vfmadd231ps'
                for j in range(2):
                    lines.append(f'{op} %%ymm{ar}, %%ymm{br+j}, %%ymm{2*i+j}')
    for i in range(r):
        for j in range(2):
            lines.append(f'vmovups %%ymm{2*i+j}, {64*(row+i)+32*j}(%[c])')
    return lines

# Weighted resource-cost dynamic program on remaining row count.
# Costs are hypotheses, not calibrated Zen cycle measurements.
from functools import lru_cache
def tile_cost(r,c,w):
    la=16*r-12*c;lb=32;sh=16*c;fma=32*r;st=2*r
    return max(w[0]*(la+lb),w[1]*sh,w[2]*fma,w[3]*(la+lb+sh+fma+st))+w[4]
def optimize_partition(w):
    @lru_cache(None)
    def dp(n):
        if n==0:return (0,())
        candidates=[]
        for r in range(2,min(6,n)+1):
            for c in range(min(r,13-2*r)+1):
                tail,parts=dp(n-r)
                candidates.append((tile_cost(r,c,w)+tail,((r,c),)+parts))
        return min(candidates,default=(float('inf'),()))
    return dp(16)
def select_dp():
    out=[]
    # Different modeled resource bottlenecks and per-tile overhead.
    for w in ((.5,1,.5,.25,4),(.6,1,.5,.25,4),(.7,1,.5,.25,4),(.8,1,.5,.25,4),(1,1,.5,.25,4),(.7,2,.5,.25,4),(.6,.5,.5,.25,4),(.7,1,.5,.33,8)):
        _,p=optimize_partition(w)
        for q in (p,p[::-1]):
            if q not in out:out.append(q)
    # Include the previous best partition with heterogeneous caching and
    # every cyclic row-tile ordering (different boundary effects).
    for p in (((5,3),(6,1),(5,3)),((6,1),(5,3),(5,3)),((5,2),(5,3),(6,1)),((5,3),(5,3),(6,0))):
        if p not in out:out.append(p)
    return out[:12]
dp_variants=select_dp()

def emit():
    out=['/* Generated independently by generate_fixed16.py. SPDX-License-Identifier: MIT */']
    for v,(parts,mode,pipeline) in enumerate(variants,1):
        assert sum(parts)==16 and sorted(order(mode))==list(range(16))
        out.append(f'#if FIXED16 == {v}')
        out.append('static inline __attribute__((always_inline)) void fixed16(const float *a,const float *b,float *c){')
        row=0
        for r in parts:
            out.append('  __asm__ volatile(')
            out.extend('    "'+line+'\\n\\t"' for line in tile(row,r,order(mode),pipeline))
            out.append('    : : [a] "r"(a), [b] "r"(b), [c] "r"(c)')
            out.append('    : "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');')
            row+=r
        out.extend(['}','#endif'])
    for v,(parts,mode,order_mode,early_store,advance_b) in enumerate(pipeline_variants,9):
        assert sum(parts)==16 and sorted(order(mode))==list(range(16))
        out.append(f'#if FIXED16 == {v}')
        out.append('static inline __attribute__((always_inline)) void fixed16(const float *a,const float *b,float *c){')
        row=0
        for r in parts:
            out.append('  __asm__ volatile(')
            out.extend('    "'+line+'\\n\\t"' for line in tile_pair(row,r,order(mode),order_mode,early_store,advance_b))
            out.append('    : : [a] "r"(a), [b] "r"(b), [c] "r"(c)')
            out.append('    : "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');')
            row+=r
        out.extend(['}','#endif'])
    for v,(parts,cached,mode) in enumerate(cache_variants,17):
        assert sum(parts)==16
        out.append(f'#if FIXED16 == {v}')
        out.append('static inline __attribute__((always_inline)) void fixed16(const float *a,const float *b,float *c){')
        row=0
        for r in parts:
            out.append('  __asm__ volatile(')
            out.extend('    "'+line+'\\n\\t"' for line in tile_cached(row,r,cached,mode))
            out.append('    : : [a] "r"(a), [b] "r"(b), [c] "r"(c)')
            out.append('    : "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');')
            row+=r
        out.extend(['}','#endif'])
    for v,parts in enumerate(dp_variants,25):
        assert sum(r for r,c in parts)==16
        out.append(f'#if FIXED16 == {v}')
        out.append('static inline __attribute__((always_inline)) void fixed16(const float *a,const float *b,float *c){')
        row=0
        for r,c in parts:
            out.append('  __asm__ volatile(')
            out.extend('    "'+line+'\\n\\t"' for line in tile_cached(row,r,c,1))
            out.append('    : : [a] "r"(a), [b] "r"(b), [c] "r"(c)')
            out.append('    : "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');')
            row+=r
        out.extend(['}','#endif'])
    Path('fixed16_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
