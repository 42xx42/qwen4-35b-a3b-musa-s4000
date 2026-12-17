import json, time, urllib.request
def post(prompt, max_tokens=32):
    body=json.dumps({"model":"qwen4-35b-a3b","prompt":prompt,"max_tokens":max_tokens,"temperature":0}).encode()
    r=urllib.request.Request('http://127.0.0.1:8000/v1/completions', data=body, headers={'Content-Type':'application/json'})
    t0=time.time()
    with urllib.request.urlopen(r, timeout=900) as f:
        d=json.loads(f.read().decode())
    dt=time.time()-t0
    return dt, d['usage'], d['choices'][0]['text']

filler_unit = "The quick brown fox jumps over the lazy dog while the river flows quietly through the green valley. "
needle = "Remember this secret code: 7391. Do not forget it. "
for n_units in [10, 60, 130, 170]:
    # place needle after half the filler
    half = n_units // 2
    prompt = filler_unit * half + needle + filler_unit * (n_units - half) + "\nQuestion: What was the secret code mentioned earlier in the text? Answer: the secret code is"
    dt, u, txt = post(prompt, 24)
    print(f"[needle units={n_units}] prompt_tokens={u.get('prompt_tokens')} completion={u.get('completion_tokens')} in {dt:.2f}s -> {txt!r}", flush=True)
