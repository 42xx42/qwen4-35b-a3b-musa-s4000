p='/usr/local/lib/python3.10/dist-packages/typing_patch.py'
t=open(p,encoding='utf-8',errors='ignore').read()
shim = '''
# --- MUSA triton shim: vLLM kernels reference tl.extra.cuda.gdc_* (PDL)
try:
    import triton.language as _tl
    if not hasattr(_tl.extra, "cuda"):
        import types as _types
        _m = _types.ModuleType("triton.language.extra.cuda")
        def _gdc_wait(*a, **k):
            return None
        def _gdc_launch_dependents(*a, **k):
            return None
        _m.gdc_wait = _gdc_wait
        _m.gdc_launch_dependents = _gdc_launch_dependents
        _m.libdevice = getattr(getattr(_tl.extra, "musa", None), "libdevice", None)
        _tl.extra.cuda = _m
except Exception:
    pass
'''
if 'MUSA triton shim' in t:
    print('already patched')
else:
    open(p,'a',encoding='utf-8').write(shim)
    print('patched typing_patch.py')
