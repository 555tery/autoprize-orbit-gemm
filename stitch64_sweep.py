import subprocess,statistics
subprocess.run(['python3','generate_stitch64.py'],check=True)
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for mode in (0,-1,1,2,3,4,0,-1):
    flags=['-DSMALL_SCHEDULE=9',f'-DMIXED64={4 if mode==-1 else 0}',f'-DSTITCH64={max(mode,0)}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for rep in range(3):
        p=subprocess.run(['/tmp/bench','64'],capture_output=True,text=True,check=True)
        print(f'STITCH={mode} REP={rep}: {p.stdout.strip()}',flush=True)
        x=p.stdout.split();rows.append((mode,float(x[x.index('candidate')+1])))
print('MEDIANS:',[(m,statistics.median([v for x,v in rows if x==m])) for m in sorted({x for x,v in rows})],flush=True)
