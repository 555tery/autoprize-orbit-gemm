"""Exact register exchange at panel turns for K=8 (MIT)."""
from pathlib import Path
def schedule(m,n,mode):
    assert m>=1 and n%8==0
    out=[]
    def e(op,*args):out.append(op+' '+', '.join(args))
    def y(r):assert 0<=r<16;return f'%%ymm{r}'
    def b(k,p,r):e('vmovups',f'{4*(k*n+8*p)}(%[b])',y(r))
    def a(i,k,r):e('vbroadcastss',f'{4*(i*8+k)}(%[a])',y(r))
    def store(i,p,r):e('vmovups',y(r),f'{4*(i*n+8*p)}(%[c])')
    # 8 B registers and 6 accumulators, one scalar scratch.
    # For handover, last row is evaluated on its own.
    for p in range(n//8):
        rows=list(range(m)) if not p%2 else list(range(m-1,-1,-1))
        resident=list(range(8)) if p%2==0 or mode!=2 else list(range(8,16))
        free=[r for r in range(16) if r not in resident]
        start=0
        if mode==2 and p:
            # Previous endpoint A resides in this panel's B registers.
            # Read A before replacing it with corresponding B.
            acc,br=free[:2]
            for k in range(8):
                b(k,p,br)
                e('vmulps' if k==0 else 'vfmadd231ps',y(resident[k]),y(br),y(acc))
                e('vmovaps',y(br),y(resident[k]))
            store(rows[0],p,acc);start=1
        else:
            for k in range(8):b(k,p,resident[k])
        turn=mode==2 and p+1<n//8
        last=len(rows)-int(turn)
        for j in range(start,last,6):
            group=rows[j:min(j+6,last)]
            scratch=free[6]
            for k in range(8):
                for t,i in enumerate(group):
                    a(i,k,scratch)
                    e('vmulps' if k==0 else 'vfmadd231ps',y(scratch),y(resident[k]),y(free[t]))
            for t,i in enumerate(group):store(i,p,free[t])
        if turn:
            # Keep A[k] in each register of the opposite bank except
            # accumulator; use the last B register for final accumulation.
            # Accumulator occupies old B0 after k0 consumed.
            i=rows[-1]
            a(i,0,free[0])
            e('vmulps',y(free[0]),y(resident[0]),y(resident[0]))
            for k in range(1,8):
                a(i,k,free[k]);e('vfmadd231ps',y(free[k]),y(resident[k]),y(resident[0]))
            store(i,p,resident[0])
    return out
def emit():
    out=['/* SPDX-License-Identifier: MIT */']
    # Same snake, either reload A at the boundary or hand it over.
    for mode in (1,2):
        out.append(f'#if TURN8 == {mode}')
        for m,n in ((4,16),(8,16),(8,32),(16,16),(16,32),(32,16),(32,32),(16,64)):
            out.append(f'static inline __attribute__((always_inline)) void turn_{m}_{n}(const float*a,const float*b,float*c){{__asm__ volatile(')
            out.extend('    "'+line+'\\n\\t"' for line in schedule(m,n,mode))
            out.append(' : : [a] "r"(a), [b] "r"(b), [c] "r"(c) : "memory", '+', '.join(f'"ymm{i}"' for i in range(16))+');}')
        out.append('static int turn8(const float*a,const float*b,float*c,int m,int n,int k){if(k!=8)return 0;')
        for m,n in ((4,16),(8,16),(8,32),(16,16),(16,32),(32,16),(32,32),(16,64)):
            out.append(f'if(m=={m}&&n=={n}){{turn_{m}_{n}(a,b,c);return 1;}}')
        out.append('return 0;}')
        out.append('#endif')
    Path('turn8_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
