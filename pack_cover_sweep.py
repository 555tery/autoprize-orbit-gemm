import subprocess,statistics
subprocess.run(['python3','generate_pack_cover.py'],check=True)
subprocess.run(['cc','-O2','-c','bench.c','-o','/tmp/bench.o'],check=True)
rows=[]
for mode in (0,1,2,3,0):
    flags=['-DDEPTH=4','-DLEAF=128','-DORBIT=7','-DONE_PACK=2',f'-DPACK_COVER={mode}']
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for n in (64,256,1024,2048):
        for rep in range(2):
            p=subprocess.run(['/tmp/bench',str(n)],capture_output=True,text=True,check=True)
            print(f'PACK_COVER={mode} N={n} REP={rep}: {p.stdout.strip()}',flush=True)
            x=p.stdout.split();rows.append((mode,n,float(x[x.index('candidate')+1])))
print('MEDIANS:',[(m,n,statistics.median([x[2] for x in rows if x[:2]==(m,n)])) for m,n in sorted({x[:2] for x in rows})],flush=True)
