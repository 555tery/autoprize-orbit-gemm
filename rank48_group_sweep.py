import subprocess,statistics
subprocess.run(['python3','generate_rank48_group.py'],check=True)
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for mode,g in [(0,0),(2,0),(2,4),(2,8),(2,16),(2,0),(0,0)]:
    flags=['-DDEPTH=4','-DLEAF=128','-DORBIT=7',f'-DRANK48={mode}',f'-DRANK48_GROUP={g}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in (512,1024,2048):
        for rep in range(2):
            p=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True,check=True)
            print(f'R48={mode} GROUP={g} N={n} REP={rep}: {p.stdout.strip()}',flush=True)
            x=p.stdout.split();rows.append((mode,g,n,float(x[x.index('candidate')+1])))
print('MEDIANS:',[(m,g,n,statistics.median([x[3] for x in rows if x[:3]==(m,g,n)])) for m,g,n in sorted({x[:3] for x in rows})],flush=True)
