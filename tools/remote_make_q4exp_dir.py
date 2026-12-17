import json, os, glob
src='/root/autodl-tmp/qwen4-fp8'
dst='/root/autodl-tmp/qwen4-vllm'
os.makedirs(dst, exist_ok=True)
# clean old symlinks
for f in glob.glob(dst+'/*'):
    if os.path.islink(f) or os.path.basename(f)!='config.json':
        os.remove(f)
cfg=json.load(open(src+'/config.json'))
cfg['model_type']='qwen4_exp'
cfg['architectures']=['Qwen4ExpForCausalLM']
json.dump(cfg, open(dst+'/config.json','w'), ensure_ascii=False)
for f in glob.glob(src+'/*'):
    b=os.path.basename(f)
    if b=='config.json': continue
    if not os.path.exists(dst+'/'+b):
        os.symlink(f, dst+'/'+b)
print('created', dst, 'files:', len(os.listdir(dst)))
print('model_type', cfg['model_type'], cfg['architectures'])
