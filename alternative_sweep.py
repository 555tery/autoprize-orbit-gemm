import json,subprocess
config=json.load(open('alternative-sweep.json'))
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
results=[]
for alt,depth,tile in config['variants']:
    flags=[f'-DALT_BASIS={alt}',f'-DDEPTH={depth}',f'-DPACKED_TILE={tile}']
    subprocess.run(['cc','-O3','-march=native','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in config['sizes']:
        out=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True)
        print(f'ALT={alt} DEPTH={depth} TILE={tile} SIZE={n} PASS={out.returncode==0}: {out.stdout.strip()}',flush=True)
        if out.returncode==0:
            vals=out.stdout.split()
            results.append((float(vals[vals.index('candidate')+1]),n,alt,depth,tile))
print('RANKED:',sorted(results,reverse=True),flush=True)
assert results
