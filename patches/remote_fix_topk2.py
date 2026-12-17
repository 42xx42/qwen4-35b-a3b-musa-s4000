p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py'
t=open(p,encoding='utf-8').read()
start=t.find('def _qsa_topk_torch(')
end=t.find('\n\ndef qsa_select_paged_tokens(', start)
assert start>0 and end>start
new='''def _qsa_topk_torch(logits, visible_blocks, blocks, topk, columns):
    """Torch fallback for MUSA: per-row top-k over visible columns.

    Avoids torch.isfinite (not MUSA-graph capture safe); -inf masked values are
    filtered with a plain comparison instead."""
    rows = logits.shape[0]
    k = min(topk, columns)
    col = torch.arange(columns, device=logits.device)
    mask = col.unsqueeze(0) < visible_blocks.unsqueeze(1)
    masked = logits.masked_fill(~mask, float("-inf"))
    vals, idx = torch.topk(masked, k, dim=1)
    valid = vals > -1e30
    out = torch.where(valid, idx, torch.full_like(idx, -1)).to(torch.int32)
    blocks[:, :k].copy_(out)
    if k < topk:
        blocks[:, k:].fill_(-1)'''
t=t[:start]+new+t[end:]
open(p,'w',encoding='utf-8').write(t)
import ast; ast.parse(t)
print('patched topk (no isfinite)')
