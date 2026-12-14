import json, subprocess, os, sys
cfg=json.load(open('orbit-sweep.json'))
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
results=[]
for depth,tile,pattern in cfg['variants']:
    flags=[f'-DDEPTH={depth}',f'-DPACKED_TILE={tile}',f'-DORBIT_PATTERN={pattern}', '-DORBIT=7']
    subprocess.run(['cc','-O3','-march=native','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    out=subprocess.run(['/tmp/bench',str(cfg['size'])],capture_output=True,text=True)
    print(f'CONFIG depth={depth} tile={tile} pattern={pattern}: {out.stdout.strip()} pass={out.returncode==0}',flush=True)
    if out.returncode==0:
        line=out.stdout.strip().split()
        results.append((float(line[line.index('candidate')+1]),depth,tile,pattern))
print('RANKED local GFLOPS (not judge):',sorted(results,reverse=True),flush=True)
if not results:sys.exit(1)
