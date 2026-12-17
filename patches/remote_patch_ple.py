p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/common/ple.py'
t=open(p,encoding='utf-8',errors='ignore').read()
old = """    source = loaded_weight.narrow(0, overlap.source_start, overlap.row_count)
    target = destination.narrow(0, overlap.destination_start, overlap.row_count)
    with torch.no_grad():
        target.copy_(source.to(device=target.device, dtype=target.dtype))
    return overlap.row_count"""
new = """    source = loaded_weight.narrow(0, overlap.source_start, overlap.row_count)
    target = destination.narrow(0, overlap.destination_start, overlap.row_count)
    with torch.no_grad():
        src = source.to(dtype=target.dtype)
        if getattr(destination, "_vllm_is_uva_offloaded", False):
            # destination is a UVA-offloaded param (host memory viewed as
            # accelerator); copy host->host to avoid D2H into mapped memory.
            target.copy_(src)
        else:
            target.copy_(src.to(device=target.device))
    return overlap.row_count"""
if old in t:
    t=t.replace(old,new,1)
    open(p,'w',encoding='utf-8').write(t)
    print('patched ple.py')
elif 'host->host' in t:
    print('already patched')
else:
    print('ANCHOR NOT FOUND')
