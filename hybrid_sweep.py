import json,subprocess,random
cfg=json.load(open('hybrid-sweep.json'))
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
# Keep the kernel ISA fixed to the judge's Zen 3 rather than using AVX512 on newer runners.
for alt,cut,fused,depth,tile in cfg['variants']:
    flags=[f'-DALT_BASIS={alt}',f'-DHYBRID_CUTOFF={cut}',f'-DAB_FUSED={fused}',f'-DDEPTH={depth}',f'-DPACKED_TILE={tile}', '-DORBIT=1']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in cfg['sizes']:
        out=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True)
        print(f'ALT={alt} CUT={cut} FUSED={fused} DEPTH={depth} TILE={tile} SIZE={n} PASS={out.returncode==0}: {out.stdout.strip()}',flush=True)
        if out.returncode==0:
            v=out.stdout.split()
            rows.append((float(v[v.index('candidate')+1]),n,alt,cut,fused,depth,tile))
print('RANKED:',sorted(rows,reverse=True),flush=True)
assert rows
