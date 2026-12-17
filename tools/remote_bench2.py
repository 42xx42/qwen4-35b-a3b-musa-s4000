import json, time, urllib.request, sys
def post(prompt, max_tokens):
    body=json.dumps({"model":"qwen4-35b-a3b","prompt":prompt,"max_tokens":max_tokens,"temperature":0}).encode()
    r=urllib.request.Request('http://127.0.0.1:8000/v1/completions', data=body, headers={'Content-Type':'application/json'})
    t0=time.time()
    with urllib.request.urlopen(r, timeout=600) as f:
        d=json.loads(f.read().decode())
    dt=time.time()-t0
    u=d['usage']
    return dt, u.get('prompt_tokens'), u.get('completion_tokens'), d['choices'][0]['text'][:100]
for i,(p,m) in enumerate([("The capital of France is",32),("Write a short paragraph about artificial intelligence.",128),("Count from 1 to 50 separated by commas.",96)]):
    dt,pt,ct,txt=post(p,m)
    print(f"run{i}: prompt={pt} completion={ct} in {dt:.2f}s -> {ct/dt:.2f} tok/s | {txt!r}", flush=True)
