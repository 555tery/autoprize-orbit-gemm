import re,ast,math
from pathlib import Path
s=Path('challenge_gemm.c').read_text()
def read(x):
    m=re.search(r'r48_'+x+r'\[\d+\]\[\d+\]=({.*?});',s,re.S)
    return ast.literal_eval(m[1].replace('{','[').replace('}',']'))
u,v,w=map(read,'uvw')
scale=math.prod(int(re.search(r'#define R48_'+x+r'S (\d+)',s)[1]) for x in 'UVW')
for i in range(16):
    for j in range(16):
        for k in range(16):
            assert sum(u[p][i]*v[p][j]*w[k][p] for p in range(48))==scale*int(i//4==k//4 and j%4==k%4 and i%4==j//4)
print('PASS: 4096 exact scaled tensor coefficients, scale',scale)
