p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ple_layer.py'
t=open(p,encoding='utf-8',errors='ignore').read()
old="""    if not isinstance(quant_config, Fp8Config):
        return None"""
new="""    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig as _CTConfig,
        )
        if isinstance(quant_config, _CTConfig):
            # INT8-converted checkpoint keeps the PLE ngram embedding in fp8
            return Qwen4ExpPLEFp8EmbeddingMethod()
    except Exception:
        pass
    if not isinstance(quant_config, Fp8Config):
        return None"""
if 'INT8-converted checkpoint' in t:
    print('already patched')
elif old in t:
    t=t.replace(old,new,1); open(p,'w',encoding='utf-8').write(t); print('patched ple_layer.py')
else:
    print('ANCHOR NOT FOUND')
