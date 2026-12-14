"""Explicit register schedules for N=8; independently generated MIT code."""
from pathlib import Path
# Full B live across row strips or four-row B groups live across all rows.
# (B group size, row subgroup size, split accumulation, load ordering)
variants=[(8,2,0,0),(8,3,0,0),(8,2,1,0),(8,2,1,1),(4,2,0,0),(4,3,0,0),(4,1,0,0),(8,3,0,1)]
def schedule(v):
    bsize,rs,split,order=variants[v-1]
    out=[]
    def emit(op,*args):out.append(op+' '+', '.join(args))
    def y(i):
        assert 0<=i<16
        return f'%%ymm{i}'
    def mem(off,p):return f'{off}(%[{p}])'
    def load_b(start,stop):
        for k in range(start,stop):emit('vmovups',mem(32*k,'b'),y(k-start))
    def group(i,r,lo,hi,allb):
        ac=8 if allb else 4+i
        # Full B: accumulators reused each row strip. Half B: persistent
        # accumulators for every row, and scratch in registers 12..15.
        a0=ac+r*(1+split) if allb else 12
        scratch=a0+r
        assert scratch<16
        for p in range(lo,hi,4):
            for t in range(r):emit('vbroadcastf128',mem(32*(i+t)+4*p,'a'),y(a0+t))
            pairs=[(k,t) for k in range(p,p+4) for t in range(r)]
            if order:pairs=[(k,t) for t in range(r) for k in range(p,p+4)]
            for k,t in pairs:
                emit('vpermilps',f'${85*(k%4)}',y(a0+t),y(scratch))
                dst=ac+t+(r if split and k>=4 else 0)
                emit('vmulps' if k==0 or (split and k==4) else 'vfmadd231ps',y(scratch),y(k if allb else k-lo),y(dst))
        if allb or hi==8:
            for t in range(r):
                if split:emit('vaddps',y(ac+t+r),y(ac+t),y(ac+t))
                emit('vmovups',y(ac+t),mem(32*(i+t),'c'))
    if bsize==8:
        load_b(0,8)
        for i in range(0,8,rs):group(i,min(rs,8-i),0,8,True)
    else:
        for lo in (0,4):
            load_b(lo,lo+4)
            for i in range(0,8,rs):group(i,min(rs,8-i),lo,lo+4,False)
    return out
def emit():
    out=['/* SPDX-License-Identifier: MIT */']
    for v in range(1,len(variants)+1):
        out.extend([f'#if RETAIN8 == {v}','static inline __attribute__((always_inline)) void retain8(const float *a,const float *b,float *c){','__asm__ volatile('])
        out.extend('    "'+line+'\\n\\t"' for line in schedule(v))
        out.append(' : : [a] "r"(a), [b] "r"(b), [c] "r"(c) : "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');}')
        out.append('#endif')
    Path('retain8_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
