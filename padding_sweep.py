import json,subprocess,statistics
cfg=json.load(open('padding-sweep.json'))
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for pad,root,depth,tile,orbit in cfg['variants']:
    flags=[f'-DCACHE_PAD={pad}',f'-DCACHE_ROOT={root}',f'-DDEPTH={depth}',f'-DPACKED_TILE={tile}',f'-DORBIT={orbit}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in cfg['sizes']:
        out=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True,check=True)
        print(f'PAD={pad} ROOT={root} D={depth} TILE={tile} ORBIT={orbit} N={n}: {out.stdout.strip()}',flush=True)
        v=out.stdout.split();rows.append((float(v[v.index('candidate')+1]),n,pad,root,depth,tile,orbit))
print('RANKED:',sorted(rows,reverse=True),flush=True)
