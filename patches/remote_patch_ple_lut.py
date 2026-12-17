p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ple_layer.py'
t=open(p,encoding='utf-8',errors='ignore').read()
if '_q4_fp8_lut' in t:
    print('already patched')
else:
    helper = '''

_Q4_FP8_LUT = {}


def _q4_fp8_lut(dtype, device):
    key = (dtype, str(device))
    tbl = _Q4_FP8_LUT.get(key)
    if tbl is None:
        idx = torch.arange(256, dtype=torch.uint8)
        vals = idx.view(torch.float8_e4m3fn).to(torch.float32)
        tbl = vals.to(dtype).to(device)
        _Q4_FP8_LUT[key] = tbl
    return tbl

'''
    anchor = "class Qwen4ExpPLEFp8EmbeddingMethod("
    assert anchor in t
    t = t.replace(anchor, helper + anchor, 1)
    old = """        return embeddings.to(output_dtype) * weight_scale.to(output_dtype)"""
    new = """        # MUSA device-side fp8->bf16 cast returns garbage; use uint8 LUT gather
        u8 = embeddings.view(torch.uint8)
        lut = _q4_fp8_lut(output_dtype, embeddings.device)
        deq = lut[u8.long()]
        return deq * weight_scale.to(output_dtype)"""
    assert old in t
    t = t.replace(old, new, 1)
    open(p,'w',encoding='utf-8').write(t)
    print('patched ple dequant LUT')
