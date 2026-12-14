import subprocess,statistics
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
configs=[(4,0,0),(5,0,0),(5,16,0),(5,64,0),(5,144,0),(5,576,0),(5,64,1),(5,144,1),(5,0,1),(4,0,0)]
for depth,threshold,orient in configs:
    flags=[f'-DDEPTH={depth}','-DLEAF=64','-DORBIT=7',f'-DBRANCH_WEIGHT={threshold}',f'-DBRANCH_ORIENT={orient}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in (1024,2048):
        for rep in range(2):
            p=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True,check=True)
            print(f'D={depth} WEIGHT={threshold} ORIENT={orient} N={n} REP={rep}: {p.stdout.strip()}',flush=True)
            x=p.stdout.split();rows.append((depth,threshold,orient,n,float(x[x.index('candidate')+1]),float(x[x.index('scaled')+1])))
print('MEDIANS:',[(d,t,o,n,statistics.median([x[4] for x in rows if x[:4]==(d,t,o,n)]),max(x[5] for x in rows if x[:4]==(d,t,o,n))) for d,t,o,n in sorted({x[:4] for x in rows})],flush=True)
