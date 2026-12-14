import subprocess,statistics
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for v in [0,1,2,3,4,5,6,0]:
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',f'-DMIXED64={v}','-DSMALL_SCHEDULE=9','-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for rep in range(3):
        out=subprocess.run(['/tmp/bench','64'],capture_output=True,text=True,check=True)
        print(f'MIXED64={v} REP={rep}: {out.stdout.strip()}',flush=True)
        x=out.stdout.split();rows.append((v,float(x[x.index('candidate')+1])))
print('MEDIANS:',sorted([(statistics.median([x[1] for x in rows if x[0]==v]),v) for v in range(7)],reverse=True))
