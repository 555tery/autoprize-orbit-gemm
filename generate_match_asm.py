"""Register-exact two-matching kernels, independently generated (MIT)."""
from pathlib import Path
# Streaming B for 4/3/2 rows; resident B for 2/1 rows.
variants=[(4,False,(0,1,2,3)),(4,False,(0,2,1,3)),(3,False,(0,2,1,3)),(2,False,(0,2,1,3)),(2,True,(0,1,2,3)),(2,True,(0,2,1,3)),(1,True,(0,2,1,3))]
def schedule(mode):
    group,resident,order=variants[mode-1];out=[]
    def e(op,*args):out.append(op+' '+', '.join(args))
    def y(i):
        assert 0<=i<16
        return f'%%ymm{i}'
    def mem(i,p):return f'{32*i}(%[{p}])'
    def pair(t,d,v,tmp):
        e('vmovups',mem(t,'b'),y(d))
        e('vmovups',mem(t+4,'b'),y(v))
        e('vperm2f128','$0x30',y(v),y(d),y(tmp))
        e('vperm2f128','$0x21',y(v),y(d),y(v))
        return tmp,v
    if resident:
        for t in range(4):
            e('vmovups',mem(t,'b'),y(14))
            e('vmovups',mem(t+4,'b'),y(15))
            e('vperm2f128','$0x30',y(15),y(14),y(2*t))
            e('vperm2f128','$0x21',y(15),y(14),y(2*t+1))
    for i in range(0,8,group):
        r=min(group,8-i)
        ac=8 if resident else 0
        a0=ac+2*r;scratch=a0+r
        assert scratch<16
        for row in range(r):e('vmovups',mem(i+row,'a'),y(a0+row))
        for k,t in enumerate(order):
            if resident:d,v=2*t,2*t+1
            else:
                assert scratch+3<16
                d,v=pair(t,scratch+1,scratch+2,scratch+3)
            for row in range(r):
                e('vpermilps',f'${85*t}',y(a0+row),y(scratch))
                op='vmulps' if k==0 else 'vfmadd231ps'
                e(op,y(scratch),y(d),y(ac+2*row))
                e(op,y(scratch),y(v),y(ac+2*row+1))
        for row in range(r):
            x=ac+2*row;z=x+1
            e('vperm2f128','$0x01',y(z),y(z),y(z))
            e('vaddps',y(x),y(z),y(x))
            e('vmovups',y(x),mem(i+row,'c'))
    return out
def emit():
    out=['/* SPDX-License-Identifier: MIT */']
    for v in range(1,len(variants)+1):
        out.extend([f'#if MATCH_ASM == {v}','static inline __attribute__((always_inline)) void match_asm(const float *a,const float *b,float *c){','__asm__ volatile('])
        out.extend('    "'+line+'\\n\\t"' for line in schedule(v))
        out.append(' : : [a] "r"(a), [b] "r"(b), [c] "r"(c) : "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');}')
        out.append('#endif')
    Path('match_asm_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
