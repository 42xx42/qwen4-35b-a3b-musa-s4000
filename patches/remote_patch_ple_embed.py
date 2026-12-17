p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ple_layer.py'
t=open(p,encoding='utf-8',errors='ignore').read()
old="""    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)"""
new="""    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        w = layer.weight
        if w.dtype == torch.float8_e4m3fn:
            # MUSA torch does not support index_select on float8; gather via uint8 view
            return F.embedding(input_, w.view(torch.uint8)).view(w.dtype)
        return F.embedding(input_, w)"""
if 'gather via uint8 view' in t:
    print('already patched')
elif old in t:
    t=t.replace(old,new,1); open(p,'w',encoding='utf-8').write(t); print('patched embedding()')
else:
    print('ANCHOR NOT FOUND')
