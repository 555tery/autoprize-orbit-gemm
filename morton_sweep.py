import json,subprocess
cfg=json.load(open('morton-sweep.json'))
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for layout,depth,tile,leaf,orbit in cfg['variants']:
    flags=[f'-DMORTON_LAYOUT={layout}',f'-DDEPTH={depth}',f'-DPACKED_TILE={tile}',f'-DLEAF={leaf}',f'-DORBIT={orbit}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in cfg['sizes']:
        out=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True)
        print(f'LAYOUT={layout} D={depth} TILE={tile} LEAF={leaf} ORBIT={orbit} N={n} PASS={out.returncode==0}: {out.stdout.strip()}',flush=True)
        if out.returncode==0:
            v=out.stdout.split()
            rows.append((float(v[v.index('candidate')+1]),n,layout,depth,tile,leaf,orbit))
print('RANKED:',sorted(rows,reverse=True),flush=True)
assert rows
