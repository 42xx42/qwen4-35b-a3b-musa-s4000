p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/model.py'
t=open(p,encoding='utf-8',errors='ignore').read()
old='''    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )'''
new='''    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": None,
            "visual.": None,
        }
    )'''
if old in t:
    t=t.replace(old,new,1)
    open(p,'w',encoding='utf-8').write(t)
    print('patched model.py mapper')
elif '"model.visual."' in t:
    print('already patched')
else:
    print('ANCHOR NOT FOUND')
