p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_pre_indexer.py'
t=open(p,encoding='utf-8').read()
old = '''        base = cos_sin_ptr + pairs[None, :]
        pos_rows = (pos_t, pos_h, pos_w)
        axis_masks = (t_mask, h_mask, w_mask)
        cos = tl.zeros((TILE_T, QUARTER), dtype=cos_sin_ptr.dtype.element_ty)
        sin = tl.zeros((TILE_T, QUARTER), dtype=cos_sin_ptr.dtype.element_ty)
        for axis in tl.static_range(3):
            cos += tl.load(
                base + pos_rows[axis][:, None] * cos_sin_stride,
                mask=axis_masks[axis][None, :],
                other=0,
            )
            sin += tl.load(
                base + pos_rows[axis][:, None] * cos_sin_stride + QUARTER,
                mask=axis_masks[axis][None, :],
                other=0,
            )'''
new = '''        base = cos_sin_ptr + pairs[None, :]
        cos = tl.zeros((TILE_T, QUARTER), dtype=cos_sin_ptr.dtype.element_ty)
        sin = tl.zeros((TILE_T, QUARTER), dtype=cos_sin_ptr.dtype.element_ty)
        # Triton 3.2 (MUSA) rejects tuple indexing with a static_range var,
        # so unroll the three MRoPE axes explicitly.
        cos = cos + tl.load(
            base + pos_t[:, None] * cos_sin_stride, mask=t_mask[None, :], other=0
        )
        cos = cos + tl.load(
            base + pos_h[:, None] * cos_sin_stride, mask=h_mask[None, :], other=0
        )
        cos = cos + tl.load(
            base + pos_w[:, None] * cos_sin_stride, mask=w_mask[None, :], other=0
        )
        sin = sin + tl.load(
            base + pos_t[:, None] * cos_sin_stride + QUARTER,
            mask=t_mask[None, :],
            other=0,
        )
        sin = sin + tl.load(
            base + pos_h[:, None] * cos_sin_stride + QUARTER,
            mask=h_mask[None, :],
            other=0,
        )
        sin = sin + tl.load(
            base + pos_w[:, None] * cos_sin_stride + QUARTER,
            mask=w_mask[None, :],
            other=0,
        )'''
if 'unroll the three MRoPE axes explicitly' in t:
    print('already patched')
elif old in t:
    t=t.replace(old,new,1)
    open(p,'w',encoding='utf-8').write(t)
    print('patched qsa_pre_indexer _norm_rope')
else:
    print('ANCHOR NOT FOUND')
