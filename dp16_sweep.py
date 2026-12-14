import subprocess,statistics
from generate_fixed16 import dp_variants
subprocess.run(['python3','generate_fixed16.py'],check=True)
subprocess.run(['cc','-O2','-c','bench16_protocol.c','-o','/tmp/bench.o'],check=True)
rows=[]
for v in [2,22]+list(range(25,25+len(dp_variants)))+[2,22]:
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',f'-DFIXED16={v}','-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    out=subprocess.run(['/tmp/bench'],capture_output=True,text=True,check=True)
    for line in out.stdout.splitlines():
        print(f'FIXED16={v} {line}',flush=True)
        x=line.split();rows.append((v,int(x[0].split('=')[1]),float(x[2])))
print('RANKED by aligned performance:',sorted([(statistics.median([x[2] for x in rows if x[0]==v and x[1]==0]),v) for v in sorted(set(x[0] for x in rows))],reverse=True),flush=True)
