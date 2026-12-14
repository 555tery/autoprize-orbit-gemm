import subprocess,statistics,json
from submit import request
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for v in [0,1,2,3,4,0]:
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',f'-DMATCH8={v}','-DSMALL_SCHEDULE=6','-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for rep in range(3):
        out=subprocess.run(['/tmp/bench','8'],capture_output=True,text=True,check=True)
        print(f'MATCH8={v} REP={rep}: {out.stdout.strip()}',flush=True)
        x=out.stdout.split();rows.append((v,float(x[x.index('candidate')+1])))
print('MEDIANS:',sorted([(statistics.median([x[1] for x in rows if x[0]==v]),v) for v in range(5)],reverse=True))
try:
    d=request('standings')
    for n,items in d['sizes'].items():
        print('STANDINGS',n,'leader',[(x['author'],x['gflops']) for x in items[:1]],'tenth',[(x['author'],x['gflops']) for x in items[9:10]],'ours',[(x['position'],x['gflops']) for x in items if x['author']=='555tery'])
except Exception as e:print('Public GET failed:',type(e).__name__)
