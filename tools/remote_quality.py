import json, time, urllib.request
def post(prompt, max_tokens, temperature=0):
    body=json.dumps({"model":"qwen4-35b-a3b","prompt":prompt,"max_tokens":max_tokens,"temperature":temperature}).encode()
    r=urllib.request.Request('http://127.0.0.1:8000/v1/completions', data=body, headers={'Content-Type':'application/json'})
    t0=time.time()
    with urllib.request.urlopen(r, timeout=600) as f:
        d=json.loads(f.read().decode())
    dt=time.time()-t0
    u=d['usage']; ct=u.get('completion_tokens',0)
    return dt, ct, d['choices'][0]['text']

cases=[
 ("fact", "The capital of France is", 32),
 ("math", "2+3=", 16),
 ("counting", "Count from 1 to 30 separated by commas:", 64),
 ("needle", "Remember this number: 7391.\n\nNow repeat the number I asked you to remember. The number is", 16),
 ("zh", "中国的首都是", 24),
 ("para", "Write a short paragraph about the ocean.", 96),
]
for name,p,m in cases:
    dt,ct,txt=post(p,m)
    print(f"[{name}] {ct} tok in {dt:.2f}s ({ct/dt:.2f} tok/s) -> {txt!r}", flush=True)
