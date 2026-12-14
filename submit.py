#!/usr/bin/env python3
import os, sys, json, urllib.request, urllib.error, pathlib, hashlib
def request(path,payload=None):
    req=urllib.request.Request('https://autoprize.org/api/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json','User-Agent':'orbit-gemm/1.0'})
    with urllib.request.urlopen(req,timeout=120) as response:
        return json.load(response)
def main():
    if sys.argv[1:]==['--standings']:
        for key in ('challenge','standings'):
            print(json.dumps(request(key)))
        return
    size=int(sys.argv[1]); source=pathlib.Path(sys.argv[2]); name=sys.argv[3]
    if size not in (8,16,32,64,128,256,512,1024,2048,0): raise SystemExit('Invalid size')
    author=os.environ.get('AUTOPRIZE_AUTHOR','').strip()
    contact=os.environ.get('AUTOPRIZE_CONTACT','').strip()
    if not author or not contact: raise SystemExit('Configure author and private contact first.')
    code=source.read_text()
    # Exactly one POST. Never retry on a timeout or 429.
    print('Candidate source bytes:',len(code.encode()),flush=True)
    result=request('submit',dict(author=author,contact=contact,name=name,size=size,code=code))
    def redact(obj):
        if isinstance(obj,dict): return {k:redact(v) for k,v in obj.items() if k.lower() not in ('contact','email')}
        if isinstance(obj,list): return [redact(v) for v in obj]
        if isinstance(obj,str): return obj.replace(contact,'[redacted]')
        return obj
    record=dict(size=size,name=name,sha256=hashlib.sha256(code.encode()).hexdigest(),result=redact(result))
    pathlib.Path('official-verdict.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))
if __name__=='__main__':
    try: main()
    except urllib.error.HTTPError as e:
        raise SystemExit('HTTP status '+str(e.code)+'; no automatic retry. Check public standings before retry.')
    except (urllib.error.URLError,TimeoutError,ValueError) as e:
        # No error body: it could contain the private contact.
        raise SystemExit('Request failed or outcome unknown; check official standings before any retry: '+type(e).__name__)
