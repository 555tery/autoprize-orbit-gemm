import subprocess,statistics
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for depth,mode in [(3,0),(3,1),(3,2),(3,3),(4,0),(4,1),(4,2),(4,3),(4,0)]:
    flags=[f'-DDEPTH={depth}','-DLEAF=128','-DORBIT=7',f'-DSTRASSEN_C={mode}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in (512,1024,2048):
        for rep in range(2):
            p=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True,check=True)
            print(f'D={depth} STRASSEN_C={mode} N={n} REP={rep}: {p.stdout.strip()}',flush=True)
            x=p.stdout.split();rows.append((depth,mode,n,float(x[x.index('candidate')+1]),float(x[x.index('scaled')+1])))
print('MEDIANS:',[(d,m,n,statistics.median([x[3] for x in rows if x[:3]==(d,m,n)]),max(x[4] for x in rows if x[:3]==(d,m,n))) for d,m,n in sorted({x[:3] for x in rows})],flush=True)
