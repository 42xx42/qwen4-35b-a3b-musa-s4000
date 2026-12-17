import json, time, urllib.request, threading

def one(i, prompt, max_tokens, results):
    body=json.dumps({"model":"qwen4-35b-a3b","prompt":prompt,"max_tokens":max_tokens,"temperature":0}).encode()
    r=urllib.request.Request('http://127.0.0.1:8000/v1/completions', data=body, headers={'Content-Type':'application/json'})
    t0=time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as f:
            d=json.loads(f.read().decode())
        dt=time.time()-t0
        results[i]=(dt, d['usage'].get('completion_tokens',0))
    except Exception as e:
        results[i]=(time.time()-t0, -1)

prompts=["Write a short paragraph about artificial intelligence.","Write a short paragraph about the ocean.","Write a short paragraph about mountains.","Write a short paragraph about music.","Write a short paragraph about astronomy.","Write a short paragraph about cooking.","Write a short paragraph about gardening.","Write a short paragraph about travel."]
def bench(n, max_tokens=96):
    res={}
    t0=time.time()
    ths=[threading.Thread(target=one, args=(i, prompts[i%8], max_tokens, res)) for i in range(n)]
    for t in ths: t.start()
    for t in ths: t.join()
    wall=time.time()-t0
    tot=sum(r[1] for r in res.values() if r[1]>0)
    print(f"n={n}: wall={wall:.2f}s total_tokens={tot} aggregate={tot/wall:.2f} tok/s per_req={[round(r[1]/r[0],1) for r in res.values()]}", flush=True)

for n in [1,2,4,8]:
    bench(n)
