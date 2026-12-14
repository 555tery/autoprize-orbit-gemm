import os,subprocess,json,re,statistics
from pathlib import Path
cpu=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpu})
blocks=Path('/proc/cpuinfo').read_text().split('\n\n')
fields=next(dict((k.strip(),v.strip()) for k,v in (line.split(':',1) for line in b.splitlines() if ':' in line)) for b in blocks if re.search(r'^processor\s*:\s*'+str(cpu)+r'\s*$',b,re.M))
milan=fields.get('vendor_id')=='AuthenticAMD' and fields.get('cpu family')=='25' and fields.get('model')=='1' and 'EPYC' in fields.get('model name','')
label='ZEN3_MILAN' if milan else 'PROXY_ONLY'
print('ARCH',label,fields.get('model name'),flush=True)
subprocess.run(['python3','verify_pair_tail.py'],check=True)
subprocess.run(['cc','-O2','-c','bench_pair_tail.c','-o','/tmp/bench.o'],check=True)
rows=[]
for mode in (0,1,0,1):
    subprocess.run(['cc','-O3','-march='+('native' if milan else 'znver3'),'-ffast-math','-DRECT_PORTFOLIO=1','-DPHASE_RECT=2',f'-DPAIR_TAIL={mode}','-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    p=subprocess.run(['/tmp/bench'],capture_output=True,text=True,check=True)
    for line in p.stdout.splitlines():
        print(mode,label,line,flush=True)
        x=line.split();rows.append((mode,x[0],float(x[2]),float(x[4])))
print('MEDIANS',[(m,n,statistics.median(x[2] for x in rows if x[:2]==(m,n)),max(x[3] for x in rows if x[:2]==(m,n))) for m,n in sorted({x[:2] for x in rows})],flush=True)
