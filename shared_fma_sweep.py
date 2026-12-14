import subprocess,statistics
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for depth in (3,4):
    for mode in (0,1,2,0):
        flags=[f'-DDEPTH={depth}','-DORBIT=7','-DPACKED_TILE=16','-DFUSE_LEAF=6','-DFUSE_OUTPUT=1',f'-DSHARED_FMA={mode}']
        subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
        subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
        for n in (512,1024,2048):
            for rep in range(2):
                p=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True,check=True)
                print(f'D={depth} SHARED={mode} N={n} REP={rep}: {p.stdout.strip()}',flush=True)
                x=p.stdout.split();rows.append((depth,mode,n,float(x[x.index('candidate')+1])))
print('MEDIANS:',[(d,m,n,statistics.median([x[3] for x in rows if x[:3]==(d,m,n)])) for d,m,n in sorted({x[:3] for x in rows})],flush=True)
