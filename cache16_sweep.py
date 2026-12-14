import subprocess
from pathlib import Path
subprocess.run(['python3','generate_fixed16.py'],check=True)
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for v in [2,17,18,19,20,21,22,23,24,2]:
    flags=[f'-DFIXED16={v}','-DSMALL_SCHEDULE=9']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for repeat in range(3):
        out=subprocess.run(['/tmp/bench','16'],capture_output=True,text=True)
        print(f'FIXED16={v} REPEAT={repeat} PASS={out.returncode==0}: {out.stdout.strip()}',flush=True)
        if out.returncode:raise SystemExit('Numerical check failed')
        vals=out.stdout.split();rows.append((v,float(vals[vals.index('candidate')+1])))
from statistics import median
print('MEDIANS:', sorted([(median([g for w,g in rows if w==v]),v) for v in [2,17,18,19,20,21,22,23,24]],reverse=True))
