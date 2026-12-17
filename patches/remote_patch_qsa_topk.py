p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py'
t=open(p,encoding='utf-8',errors='ignore').read()
if '_qsa_topk_torch' in t:
    print('already patched')
else:
    helper = '''

def _qsa_topk_torch(logits, visible_blocks, blocks, topk, columns):
    """Torch fallback for MUSA: per-row top-k over visible columns."""
    rows = logits.shape[0]
    k = min(topk, columns)
    col = torch.arange(columns, device=logits.device)
    mask = col.unsqueeze(0) < visible_blocks.unsqueeze(1)
    masked = logits.masked_fill(~mask, float("-inf"))
    vals, idx = torch.topk(masked, k, dim=1)
    valid = torch.isfinite(vals)
    out = torch.where(valid, idx, torch.full_like(idx, -1)).to(torch.int32)
    blocks[:, :k].copy_(out)
    if k < topk:
        blocks[:, k:].fill_(-1)


def qsa_select_paged_tokens('''
    old_sig = "\n\ndef qsa_select_paged_tokens("
    assert old_sig in t
    t = t.replace(old_sig, helper, 1)
    old_call = """        use_cooperative_topk = (
            blocks.shape[0] <= 32
            and logits.stride(0) % 4 == 0
            and current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )
        topk_op = (
            torch.ops._C.cooperative_topk
            if use_cooperative_topk
            else torch.ops._C.persistent_topk
        )
        topk_op(logits, visible_blocks, blocks, topk_workspace, block_topk, columns)"""
    new_call = """        if current_platform.is_musa():
            _qsa_topk_torch(logits, visible_blocks, blocks, block_topk, columns)
        else:
            use_cooperative_topk = (
                blocks.shape[0] <= 32
                and logits.stride(0) % 4 == 0
                and current_platform.has_device_capability(90)
                and not current_platform.is_device_capability_family(120)
            )
            topk_op = (
                torch.ops._C.cooperative_topk
                if use_cooperative_topk
                else torch.ops._C.persistent_topk
            )
            topk_op(logits, visible_blocks, blocks, topk_workspace, block_topk, columns)"""
    assert old_call in t, 'call anchor not found'
    t = t.replace(old_call, new_call, 1)
    open(p,'w',encoding='utf-8').write(t)
    print('patched qsa topk')
