p='/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/model.py'
t=open(p,encoding='utf-8').read()
if '_Q4PROF_ON' in t:
    print('already patched')
else:
    helper = '''

# ---- Q4 profiling (Q4_PROF=1) ----
import os as _q4os
import time as _q4time
_Q4PROF_ON = _q4os.environ.get("Q4_PROF", "0") == "1"
_Q4PROF = {}
_Q4PROF_STEPS = [0]


def _q4prof_sync():
    import torch as _q4torch
    if hasattr(_q4torch, "musa"):
        _q4torch.musa.synchronize()
    elif hasattr(_q4torch, "cuda"):
        _q4torch.cuda.synchronize()


def _q4prof_add(name, dt):
    _Q4PROF[name] = _Q4PROF.get(name, 0.0) + dt


def _q4prof_step():
    _Q4PROF_STEPS[0] += 1
    if _Q4PROF_STEPS[0] % 16 == 0:
        s = " ".join(f"{k}={v * 1000:.1f}ms" for k, v in sorted(_Q4PROF.items(), key=lambda kv: -kv[1]))
        print(f"[Q4PROF] steps={_Q4PROF_STEPS[0]} {s}", flush=True)
        _Q4PROF.clear()

'''
    anchor = "class Qwen4ExpDecoderLayer("
    assert anchor in t
    t = t.replace(anchor, helper + "\n" + anchor, 1)

    # layer forward start: right after signature docstring? insert timer right at attn_hc line
    old = """        attn_hc = self.attn_hyper_connection
        if self.ple is not None:"""
    new = """        _q4p = _Q4PROF_ON and hidden_states.shape[0] == 1
        _q4t = _q4time.perf_counter() if _q4p else 0.0
        if _q4p:
            _q4prof_sync()
            _q4t = _q4time.perf_counter()
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:"""
    assert old in t
    t = t.replace(old, new, 1)

    old = """            hidden_states = hidden_states + self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )
"""
    new = old + """            if _q4p:
                _q4prof_sync()
                _q4prof_add("ple", _q4time.perf_counter() - _q4t)
                _q4t = _q4time.perf_counter()
"""
    assert old in t
    t = t.replace(old, new, 1)

    old = """        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type == "full_attention":
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")
"""
    new = """        if _q4p:
            _q4prof_sync()
            _q4prof_add("hc_attn", _q4time.perf_counter() - _q4t)
            _q4t = _q4time.perf_counter()
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type == "full_attention":
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")
        if _q4p:
            _q4prof_sync()
            _q4prof_add("attn_" + self.layer_type, _q4time.perf_counter() - _q4t)
            _q4t = _q4time.perf_counter()
"""
    assert old in t
    t = t.replace(old, new, 1)

    old = """        mlp_out = self.mlp(block_input)
"""
    new = """        if _q4p:
            _q4prof_sync()
            _q4prof_add("hc_mlp", _q4time.perf_counter() - _q4t)
            _q4t = _q4time.perf_counter()
        mlp_out = self.mlp(block_input)
        if _q4p:
            _q4prof_sync()
            _q4prof_add("mlp", _q4time.perf_counter() - _q4t)
"""
    assert old in t
    t = t.replace(old, new, 1)

    # model forward: count decode steps at end of forward
    old = """        return hidden_states
"""
    # find the last occurrence in Qwen4ExpModel.forward: safer to anchor on final_mixer block
    old_anchor = """        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )"""
    new_anchor = old_anchor + """
        if _Q4PROF_ON and sample_hidden_states.shape[0] == 1:
            _q4prof_sync()
            _q4prof_step()"""
    assert old_anchor in t
    t = t.replace(old_anchor, new_anchor, 1)
    open(p,'w',encoding='utf-8').write(t)
    import ast
    ast.parse(t)
    print('patched profiling, syntax OK')
