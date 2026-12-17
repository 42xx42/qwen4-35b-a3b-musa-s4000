p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/common/qsa_cache.py'
t=open(p,encoding='utf-8',errors='ignore').read()
old="""build_qsa_metadata = (
    build_qsa_metadata_triton if HAS_TRITON else _build_qsa_metadata_torch
)"""
new="""# MUSA triton lacks tl.gather -> always use the torch fallback
build_qsa_metadata = _build_qsa_metadata_torch"""
if 'MUSA triton lacks tl.gather' in t:
    print('already patched')
elif old in t:
    t=t.replace(old,new,1); open(p,'w',encoding='utf-8').write(t); print('patched qsa_cache.py')
else:
    print('ANCHOR NOT FOUND')
