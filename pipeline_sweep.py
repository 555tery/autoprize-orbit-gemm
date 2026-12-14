"""Pinned-core AutoPrize-style test with explicit architecture classification."""
import os,subprocess,json,re,statistics
from pathlib import Path
cpu=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpu})
blocks=Path('/proc/cpuinfo').read_text().split('\n\n')
fields=next(dict((k.strip(),v.strip()) for k,v in (line.split(':',1) for line in b.splitlines() if ':' in line)) for b in blocks if re.search(r'^processor\s*:\s*'+str(cpu)+r'\s*$',b,re.M))
# Milan CPUID family 19h model 01h. Unknown or masked CPUID is not promoted.
milan=fields.get('vendor_id')=='AuthenticAMD' and fields.get('cpu family')=='25' and fields.get('model')=='1' and 'EPYC' in fields.get('model name','')
label='ZEN3_MILAN' if milan else 'PROXY_ONLY'
print('ARCH',label,'CPU',cpu,'MODEL',fields.get('model name'),'FAMILY',fields.get('cpu family'),'MODEL_ID',fields.get('model'),flush=True)
subprocess.run(['cc','--version'],check=True)
subprocess.run(['python3','generate_pack_cover.py'],check=True)
subprocess.run(['python3','generate_pipe_leaf.py'],check=True)
subprocess.run(['cc','-O2','-c','bench_judge.c','-o','/tmp/bench.o'],check=True)
configs=[('b_only',0,0),('same_tiles',0,1),('pipeline',0,2),('cover_equal',1,0),('pipeline_repeat',0,2),('b_only_repeat',0,0)]
rows=[]
for name,cover,pipe in configs:
    flags=['-DDEPTH=4','-DLEAF=128','-DORBIT=7','-DONE_PACK=2',f'-DPACK_COVER={cover}',f'-DPIPE_LEAF={pipe}']
    # Target flags for proxy hosts; native for identified Zen3.
    subprocess.run(['cc','-O3','-march='+('native' if milan else 'znver3'),'-ffast-math',*flags,'-c','challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    proc=subprocess.run(['/tmp/bench','64','256','1024','2048'],capture_output=True,text=True)
    if proc.returncode:
        print('FAILED',name,proc.stdout,proc.stderr,flush=True)
        raise SystemExit(proc.returncode)
    for line in proc.stdout.splitlines():
        print(name,label,line,flush=True)
        x=line.split();rows.append(dict(name=name,n=int(x[0].split('=')[1]),gflops=float(x[x.index('candidate')+1]),jitter=float(x[x.index('jitter')+1]),ratio=float(x[x.index('ratio')+1])))
out=[]
for n in (64,256,1024,2048):
    controls=[x for x in rows if x['n']==n and x['name'] in ('b_only','b_only_repeat')]
    b=statistics.median(x['gflops'] for x in controls)
    drift=abs(controls[0]['gflops']/controls[1]['gflops']-1)
    for x in rows:
        if x['n']==n:out.append(dict(**x,relative=x['gflops']/b,control_drift=drift,qualified=bool(milan and drift<=.03 and x['jitter']<=1)))
Path('pipeline-results.json').write_text(json.dumps(dict(architecture=label,cpu=cpu,rows=out),indent=2))
print('RESULTS',json.dumps(out),flush=True)
