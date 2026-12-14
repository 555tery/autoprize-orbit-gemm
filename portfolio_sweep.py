import subprocess,statistics,pathlib
source=pathlib.Path('bench.c').read_text()
old='int main(int argc,char**argv){'
assert old in source
source=source.replace(old,'int original_main(int argc,char**argv){')
source+='\nint main(int argc,char**argv){openblas_set_num_threads(1);if(argc!=4)return 2;return run(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]));}\n'
pathlib.Path('/tmp/bench_rect.c').write_text(source)
subprocess.run(['cc','-O2','-c','/tmp/bench_rect.c','-o','/tmp/bench.o'],check=True)
rows=[]
shapes=[(128,3,512),(128,8,512),(63,37,91),(127,53,193),(96,16,256),(12,32,64),(37,95,129),(257,33,67),(9,17,5),(64,96,128),(193,129,257),(256,128,384),(31,65,7),(3,31,65),(13,7,5)]
for mode in (0,1,2,3,0):
    subprocess.run(['cc','-O3','-march=znver3','-ffast-math',f'-DRECT_PORTFOLIO={mode}','-DSMALL_SCHEDULE=9','-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    for shape in shapes:
        for rep in range(2):
            p=subprocess.run(['/tmp/bench',*map(str,shape)],capture_output=True,text=True,check=True)
            print(f'PORTFOLIO={mode} SHAPE={shape} REP={rep}: {p.stdout.strip()}',flush=True)
            x=p.stdout.split();rows.append((mode,shape,float(x[x.index('candidate')+1])))
print('MEDIANS:',[(m,s,statistics.median([x[2] for x in rows if x[:2]==(m,s)])) for m,s in sorted({x[:2] for x in rows})],flush=True)
