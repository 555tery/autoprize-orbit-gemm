"""Exact two-stage strip-cover optimization for B-only packed leaves."""
from pathlib import Path
from functools import lru_cache
# Each tile retains either all A broadcasts or all B vectors.
def feasible(r,v):return r*v+min(r,v)+1<=16
def rowplan(n,v,policy):
    @lru_cache(None)
    def go(m):
        if not m:return (0,())
        cand=[]
        for r in range(1,min(12,m)+1):
            if not feasible(r,v):continue
            cost,tail=go(m-r)
            # Integer surrogate: loads plus per-tile loop/dispatch penalty.
            wa,wb,pen={0:(4,4,0),1:(4,4,4),3:(4,4,12),4:(8,4,4),5:(4,8,4),6:(4,16,4)}[policy]
            tile=wa*r+wb*v+pen
            cand.append((tile+cost,(r,)+tail))
        return min(cand,key=lambda x:(x[0],len(x[1]),tuple(-z for z in x[1])))
    return go(n)
def plan(n,policy):
    @lru_cache(None)
    def go(cols):
        if not cols:return (0,())
        cand=[]
        for v in range(1,min(6,cols)+1):
            score,rows=rowplan(n,v,policy)
            cost,tail=go(cols-v)
            # Penalize extra packed panels in addition to contraction loads.
            cand.append((score+cost+(policy*8 if policy<4 else 8),((v,rows),)+tail))
        return min(cand,key=lambda x:(x[0],len(x[1]),tuple(-z[0] for z in x[1])))
    return go(n//8)[1]
def verify(n,panels):
    pos=0;seen=set();loads=0
    for v,rows in panels:
        i=0
        for r in rows:
            assert feasible(r,v)
            for x in range(i,i+r):
                for y in range(pos,pos+v):
                    assert (x,y) not in seen
                    seen.add((x,y))
            i+=r;loads+=r+v
        assert i==n
        pos+=v
    assert pos==n//8 and len(seen)==n*n//8
    return loads
def tile(r,v):
    w=8*v
    z=[f'static inline __attribute__((always_inline)) void wp{r}_{v}(const float *a,const float *b,float *c,int as,int cs,int n){{']
    for i in range(r):
        for j in range(v):z.append(f'__m256 t{i}_{j}=_mm256_setzero_ps();')
    z+=['#pragma GCC unroll 2','for(int k=0;k<n;k++){']
    if r<=v:
        for i in range(r):z.append(f'__m256 a{i}=_mm256_broadcast_ss(a+(size_t){i}*as+k);')
        for j in range(v):
            z.append(f'{{__m256 b0=_mm256_load_ps(b+(size_t)k*{w}+{8*j});')
            for i in range(r):z.append(f't{i}_{j}=_mm256_fmadd_ps(a{i},b0,t{i}_{j});')
            z.append('}')
    else:
        for j in range(v):z.append(f'__m256 b{j}=_mm256_load_ps(b+(size_t)k*{w}+{8*j});')
        for i in range(r):
            z.append(f'{{__m256 a0=_mm256_broadcast_ss(a+(size_t){i}*as+k);')
            for j in range(v):z.append(f't{i}_{j}=_mm256_fmadd_ps(a0,b{j},t{i}_{j});')
            z.append('}')
    z.append('}')
    for i in range(r):
        for j in range(v):z.append(f'_mm256_storeu_ps(c+(size_t){i}*cs+{8*j},t{i}_{j});')
    z.append('}')
    return z
def emit():
    out=['/* Generated exact heterogeneous packed-B covers (MIT). */']
    plans={(n,p):plan(n,p) for n in (32,64,128,256) for p in (0,1,3,4,5,6)}
    used=sorted({(r,v) for panels in plans.values() for v,rows in panels for r in rows})
    for r,v in used:out+=tile(r,v)
    for mode,policy in enumerate((0,1,3,4,5,6),1):
        out.append(f'#if PACK_COVER == {mode}')
        out.append('static int pack_cover_leaf(const float *a,const float *b,float *c,int n,int as,int bs,int cs){')
        out.append('_Alignas(64) float bp[256*48]; switch(n){')
        for n in (32,64,128,256):
            panels=plans[n,policy]
            print('PLAN',n,policy,'loads per k',verify(n,panels),'widths',[8*v for v,_ in panels])
            out.append(f'case {n}: {{')
            j=0
            for v,rows in panels:
                w=8*v
                out.append(f'for(int k=0;k<n;k++)memcpy(bp+{w}*k,b+(size_t)k*bs+{j},{w}*sizeof(float));')
                i=0
                # Compress repeated tile heights into loops.
                from itertools import groupby
                for r,run in groupby(rows):
                    cnt=len(list(run));end=i+cnt*r
                    out.append(f'for(int i={i};i<{end};i+={r})wp{r}_{v}(a+(size_t)i*as,bp,c+(size_t)i*cs+{j},as,cs,n);')
                    i=end
                j+=w
            out.append('return 1;}')
        out+=['default:return 0;}}','#endif']
    Path('pack_cover_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
