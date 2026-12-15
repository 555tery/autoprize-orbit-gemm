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
subprocess.run(['python3','verify_hybrid_profile.py'],check=True)
subprocess.run(['cc','-O2','-c','bench_judge.c','-o','/tmp/bench.o'],check=True)
subprocess.run(['python3','packed_forms.py'],check=True)
subprocess.run(['python3','recursive_forms.py'],check=True)
# N256 only. A negative B stride denotes an inherited packed view.
src=Path('recursive_candidate.c').read_text()
anchor=' if(bs<0 && (!depth||n<LEAF))'
assert src.count(anchor)==1
Path('cut_candidate.c').write_text(src.replace(anchor,''' if(n==128 && ((CUT&1 && bs>0)||(CUT&2 && bs<0)))depth=0;
'''+anchor))
configs=[('b_only',0,0),('full',0,2),('raw_stop',1,2),('panel_stop',2,2),('one',3,2)]
configs+= [(name+'_repeat',cut,kind) for name,cut,kind in reversed(configs)]
rows=[]
for name,stable,packed in configs:
    flags=['-DDEPTH=4','-DLEAF=128','-DORBIT=7','-DONE_PACK=2',f'-DCUT={stable}']
    # Target flags for proxy hosts; native for identified Zen3.
    subprocess.run(['cc','-O3','-march='+('native' if milan else 'znver3'),'-ffast-math',*flags,'-c','cut_candidate.c' if packed==2 else 'packed_candidate.c' if packed else 'challenge_gemm.c','-o','/tmp/kernel.o'],check=True)
    subprocess.run(['cc','/tmp/bench.o','/tmp/kernel.o','-lopenblas','-lm','-o','/tmp/bench'],check=True)
    proc=subprocess.run(['/tmp/bench','256'],capture_output=True,text=True)
    if proc.returncode:
        print('FAILED',name,proc.stdout,proc.stderr,flush=True)
        raise SystemExit(proc.returncode)
    for line in proc.stdout.splitlines():
        print(name,label,line,flush=True)
        x=line.split();rows.append(dict(name=name,n=int(x[0].split('=')[1]),gflops=float(x[x.index('candidate')+1]),jitter=float(x[x.index('jitter')+1]),ratio=float(x[x.index('ratio')+1])))
out=[]
for n in (256,):
    controls=[x for x in rows if x['n']==n and x['name'] in ('b_only','b_only_repeat')]
    b=statistics.median(x['gflops'] for x in controls)
    drift=abs(controls[0]['gflops']/controls[1]['gflops']-1)
    for x in rows:
        if x['n']==n:out.append(dict(**x,relative=x['gflops']/b,control_drift=drift,qualified=bool(milan and drift<=.03 and x['jitter']<=1)))
Path('hybrid-profile-results.json').write_text(json.dumps(dict(architecture=label,cpu=cpu,rows=out),indent=2))
print('RESULTS',json.dumps(out),flush=True)

# Only numeric fields from the public standings.
try:
    import urllib.request
    with urllib.request.urlopen('https://autoprize.org/api/standings',timeout=12) as response:
        data=json.load(response)
    def numeric(x,depth=0):
        if depth>5:return None
        if isinstance(x,dict):return {k:numeric(v,depth+1) for k,v in x.items() if re.fullmatch(r'[a-zA-Z0-9_]{1,32}',k) and not isinstance(v,str)}
        if isinstance(x,list):return [numeric(v,depth+1) for v in x[:2]]
        if isinstance(x,(int,float)):return x
    print('PUBLIC NUMBERS',json.dumps(numeric(data))[:4500])
except Exception as exc:
    print('Standings unavailable',type(exc).__name__)
