import json,subprocess
cfg=json.load(open('small-sweep.json'))
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for schedule,xor in cfg['variants']:
    flags=[f'-DSMALL_SCHEDULE={schedule}',f'-DSMALL_XOR={xor}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in cfg['sizes']:
        if n==8 and schedule>=7:continue
        out=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True)
        print(f'SCHEDULE={schedule} XOR={xor} N={n} PASS={out.returncode==0}: {out.stdout.strip()}',flush=True)
        if out.returncode==0:
            v=out.stdout.split()
            rows.append((float(v[v.index('candidate')+1]),n,schedule,xor))
print('RANKED:',sorted(rows,reverse=True),flush=True)
assert rows
