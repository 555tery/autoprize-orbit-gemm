import subprocess,statistics
subprocess.run(['python3','generate_cover.py'],check=True)
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for mode in [0,1,2,0]:
    flags=['-DSMALL_SCHEDULE=9',f'-DMIXED64={4 if mode==1 else 0}',f'-DCOVER_DP={int(mode==2)}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in (64,128,256):
        for rep in range(3):
            out=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True,check=True)
            print(f'MODE={mode} N={n} REP={rep}: {out.stdout.strip()}',flush=True)
            x=out.stdout.split();rows.append((mode,n,float(x[x.index('candidate')+1])))
print('MEDIANS:',[(m,n,statistics.median([v for a,b,v in rows if (a,b)==(m,n)])) for m,n in sorted({(a,b) for a,b,v in rows})])
