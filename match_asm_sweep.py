import subprocess,statistics
from generate_match_asm import variants
subprocess.run(['python3','generate_match_asm.py'],check=True)
subprocess.run(['cc','-O2','-c','bench8_protocol.c','-o','/tmp/bench.o'],check=True)
rows=[]
for mode in [0,-1,*range(1,len(variants)+1),-1,0]:
    flags=['-DSMALL_SCHEDULE=6',f'-DMATCH8={4 if mode==-1 else 0}',f'-DMATCH_ASM={max(0,mode)}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    p=subprocess.run(['/tmp/bench'],capture_output=True,text=True,check=True)
    for line in p.stdout.splitlines():
        print(f'MATCH_ASM={mode} {line}',flush=True);x=line.split();rows.append((mode,int(x[0].split('=')[1]),float(x[x.index('candidate')+1])))
print('MEDIANS:',[(m,a,statistics.median([x[2] for x in rows if x[:2]==(m,a)])) for m,a in sorted({x[:2] for x in rows})],flush=True)
