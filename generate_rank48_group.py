"""Generate independent exact common-subexpression factoring of rank48 forms."""
from pathlib import Path
from collections import Counter
import re,ast,itertools
s=Path('challenge_gemm.c').read_text()
def read(k):
    return ast.literal_eval(re.search(r'r48_'+k+r'\[\d+\]\[\d+\]=({.*?});',s,re.S)[1].replace('{','[').replace('}',']'))
def factor(mat):
    # A token is (variable, signed integer coefficient). Canonicalize pair
    # sign so that a-b and b-a may share the same intermediate.
    rows=[[(i,c) for i,c in enumerate(row) if c] for row in mat]
    defs=[]; vectors=[[int(i==j) for j in range(16)] for i in range(16)]
    def key(a,b):
        a,b=sorted((a,b));sgn=1 if a[1]>0 else -1
        return ((a[0],a[1]*sgn),(b[0],b[1]*sgn)),sgn
    while True:
        count=Counter(key(a,b)[0] for row in rows for a,b in itertools.combinations(row,2))
        if not count:break
        pair,num=max(count.items(),key=lambda x:(x[1],x[0]))
        if num<2:break
        idx=len(vectors);defs.append(pair)
        vectors.append([sum(c*vectors[i][j] for i,c in pair) for j in range(16)])
        for row in rows:
            for a,b in itertools.combinations(row,2):
                p,sgn=key(a,b)
                if p==pair:
                    row.remove(a);row.remove(b);row.append((idx,sgn));break
    for row,target in zip(rows,mat):
        assert [sum(c*vectors[i][j] for i,c in row) for j in range(16)]==target
    return defs,rows
def expr(row):
    def t(i,c):
        return f'v{i}' if c==1 else f'_mm256_sub_ps(_mm256_setzero_ps(),v{i})' if c==-1 else f'_mm256_mul_ps(v{i},_mm256_set1_ps({c}.0f))'
    z=t(*row[0])
    for i,c in row[1:]:
        if c==-1:z=f'_mm256_sub_ps({z},v{i})'
        else:z=f'_mm256_add_ps({z},{t(i,c)})'
    return z
out=['/* Independently generated exact linear-form evaluator. */']
for g in (4,8,16):
    out.append(f'#if RANK48_GROUP == {g}')
    for side in ('u','v'):
        mat=read(side);scale=int(re.search(r'#define R48_'+side.upper()+r'S (\d+)',s)[1])
        out.append(f'static void group_{side}(float *out,const float *a,int n,int h,int start){{size_t q=(size_t)h*h;switch(start){{')
        before=after=0
        for p in range(0,48,g):
            defs,rows=factor(mat[p:p+g])
            before+=sum(sum(c!=0 for c in row)-1 for row in mat[p:p+g])
            after+=len(defs)+sum(len(row)-1 for row in rows)
            out.append(f'case {p}: for(int i=0;i<h;i++)for(int j=0;j<h;j+=8){{')
            used={x for row in rows for x,c in row}|{x for row in defs for x,c in row}
            for x in sorted(used):
                if x<16:out.append(f'__m256 v{x}=_mm256_loadu_ps(a+(size_t)({x//4}*h+i)*n+{x%4}*h+j);')
            for i,row in enumerate(defs):out.append(f'__m256 v{16+i}={expr(row)};')
            for i,row in enumerate(rows):out.append(f'_mm256_storeu_ps(out+{i}*q+(size_t)i*h+j,_mm256_mul_ps({expr(row)},_mm256_set1_ps(1.0f/{scale})));'.replace(f'out+{i}*q+(size_t)i*h+j',f'out+{i}*q+(size_t)i*h+j'))
            out.append('}break;')
        out.append('}}')
        print('GROUP',g,side,'additions',before,'->',after)
    out.append('#endif')
Path('rank48_group_generated.h').write_text('\n'.join(out)+'\n')
print('PASS: all factored forms equal original integer coefficients')
