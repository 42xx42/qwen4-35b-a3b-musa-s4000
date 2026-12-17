import json, os, time, struct, shutil, torch
from safetensors.torch import load_file, save_file

BASE='/root/autodl-tmp/qwen4-fp8'
TMPD='/root/autodl-tmp/_tmp_convert'
LOGP='/root/autodl-tmp/convert_int8.log'
DONE='/root/autodl-tmp/convert_int8.done'
os.makedirs(TMPD, exist_ok=True)
def log(*a):
    s=' '.join(str(x) for x in a)
    print(s, flush=True)
    open(LOGP,'a').write(s+'\n')

def has_scale_inv(real):
    with open(real,'rb') as fh:
        n=struct.unpack('<Q', fh.read(8))[0]
        hdr=json.loads(fh.read(n))
    return any(k.endswith('weight_scale_inv') for k in hdr)

for p in [BASE+'/config.json', BASE+'/model.safetensors.index.json', '/root/autodl-tmp/qwen4-vllm/config.json']:
    b=p+'.fp8bak'
    if not os.path.exists(b): shutil.copy2(p, b)

idx_path=BASE+'/model.safetensors.index.json'
idx=json.load(open(idx_path))
wm=idx['weight_map']
shards=sorted(set(wm.values()))
log('resume convert v2, shards=', len(shards), 'torch', torch.__version__)
t0=time.time(); total_conv=0
try:
    for si,f in enumerate(shards):
        real=os.path.realpath(os.path.join(BASE,f))
        if not has_scale_inv(real):
            log(f'shard {si+1}/{len(shards)} {f} already converted, skip')
            continue
        tensors=load_file(real)
        new_t={}; n=0
        for k in list(tensors.keys()):
            if k.endswith('weight_scale_inv'):
                continue
            if k.endswith('.weight') and (k[:-len('weight')]+'weight_scale_inv') in tensors:
                w=tensors[k]; s=tensors[k[:-len('weight')]+'weight_scale_inv']
                out_dim, in_dim = w.shape
                wf=w.to(torch.float32)
                se=s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
                if se.shape[0]!=out_dim or se.shape[1]!=in_dim:
                    se=se[:out_dim,:in_dim]
                wf.mul_(se)
                amax=wf.abs().amax(dim=1, keepdim=True).clamp_min_(1e-8)
                scale=(amax/127.0).to(torch.float32)
                q=torch.round_(wf.div_(scale)).clamp_(-127,127).to(torch.int8)
                new_t[k]=q.contiguous()
                new_t[k[:-len('weight')]+'weight_scale']=scale.contiguous()
                n+=1
            else:
                new_t[k]=tensors[k]
        tmp=os.path.join(TMPD, f)
        save_file(new_t, tmp)
        del tensors, new_t
        if os.path.dirname(real) == '/root/autodl-tmp':
            # same fs as TMPD -> atomic replace
            os.replace(tmp, real)
        else:
            # root fs: overwrite original in place (truncate frees space first)
            with open(tmp,'rb') as src, open(real,'wb') as dst:
                shutil.copyfileobj(src, dst, 16*1024*1024)
            os.remove(tmp)
        total_conv+=n
        log(f'shard {si+1}/{len(shards)} {f} conv={n} total={total_conv} elapsed={time.time()-t0:.0f}s')
    # update index
    new_wm={}
    for k,f in wm.items():
        if k.endswith('weight_scale_inv'):
            new_wm[k[:-len('weight_scale_inv')]+'weight_scale']=f
        else:
            new_wm[k]=f
    idx['weight_map']=new_wm
    json.dump(idx, open(idx_path+'.new','w'))
    os.replace(idx_path+'.new', idx_path)
    cfg=json.load(open(BASE+'/config.json.fp8bak'))
    ignore=cfg['quantization_config'].get('modules_to_not_convert', [])
    newq={
      "quant_method":"compressed-tensors",
      "format":"int-quantized",
      "quantization_status":"compressed",
      "config_groups":{"group_0":{
        "targets":["Linear"],
        "weights":{"num_bits":8,"type":"int","symmetric":True,"strategy":"channel","dynamic":False},
        "input_activations":{"num_bits":8,"type":"int","symmetric":True,"strategy":"token","dynamic":True}
      }},
      "ignore": ignore
    }
    cfg['quantization_config']=newq
    json.dump(cfg, open(BASE+'/config.json','w'), ensure_ascii=False)
    vcfg=json.load(open('/root/autodl-tmp/qwen4-vllm/config.json.fp8bak'))
    vcfg['quantization_config']=newq
    json.dump(vcfg, open('/root/autodl-tmp/qwen4-vllm/config.json','w'), ensure_ascii=False)
    open(DONE,'w').write('OK total=%d elapsed=%.0f'%(total_conv, time.time()-t0))
    log('DONE OK', total_conv)
except Exception as e:
    import traceback; traceback.print_exc()
    open(DONE,'w').write('ERR '+repr(e))
    log('ERR', repr(e))
