import subprocess,statistics
subprocess.run(['python3','generate_fixed16.py'],check=True)
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for v,rowsize,orbit in [(0,4,0),(1,2,0),(1,4,0),(1,4,1),(1,4,2),(1,4,7),(0,4,0)]:
    flags=[f'-DTINY_RANK7={v}',f'-DTINY_ROWS={rowsize}',f'-DORBIT={orbit}','-DFIXED16=2','-DSMALL_SCHEDULE=9']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in [8,16,32,64]:
        for repeat in range(2):
            out=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True)
            print(f'RANK7={v} ROWS={rowsize} ORBIT={orbit} N={n} REP={repeat} PASS={out.returncode==0}: {out.stdout.strip()}',flush=True)
            if out.returncode:raise SystemExit('Numerical check failed')
            vals=out.stdout.split()
            rows.append((v,rowsize,orbit,n,float(vals[vals.index('candidate')+1])))
print('MEDIANS:',sorted([(statistics.median([x[-1] for x in rows if x[:4]==k]),k) for k in sorted(set(x[:4] for x in rows))],reverse=True),flush=True)
