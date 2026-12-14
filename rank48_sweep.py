import subprocess,statistics
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for d,mode in [(3,0),(3,1),(3,2),(4,0),(4,1),(4,2),(4,0)]:
    flags=[f'-DDEPTH={d}','-DLEAF=128','-DORBIT=7',f'-DRANK48={mode}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in (512,1024,2048):
        for rep in range(2):
            p=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True)
            print(f'D={d} R48={mode} N={n} RC={p.returncode}: {p.stdout.strip()} {p.stderr.strip()}',flush=True)
            if p.returncode:continue
            x=p.stdout.split();rows.append((d,mode,n,float(x[x.index('candidate')+1]),float(x[x.index('scaled')+1])))
print('MEDIANS:',[(d,m,n,statistics.median([x[3] for x in rows if x[:3]==(d,m,n)]),max(x[4] for x in rows if x[:3]==(d,m,n))) for d,m,n in sorted({x[:3] for x in rows})],flush=True)
