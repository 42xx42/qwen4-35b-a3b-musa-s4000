p = "/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py"
t = open(p, encoding="utf-8").read()
if "WARPS4_PATCH" in t:
    print("already")
else:
    import shutil
    shutil.copyfile(p, p + ".bak-warps4")
    a1 = "block_n, target_splits, partial_warps = 64, 8, 2"
    a2 = "block_n, target_splits, partial_warps = 64, 4, 2"
    a3 = "block_n, target_splits, partial_warps = 64, 1, 2"
    for a in (a1, a2, a3):
        assert t.count(a) == 1, a
    t = t.replace(a1, "block_n, target_splits, partial_warps = 64, 8, 4  # WARPS4_PATCH")
    t = t.replace(a2, "block_n, target_splits, partial_warps = 64, 4, 4  # WARPS4_PATCH")
    t = t.replace(a3, "block_n, target_splits, partial_warps = 64, 1, 4  # WARPS4_PATCH")
    import ast
    ast.parse(t)
    open(p, "w", encoding="utf-8").write(t)
    print("patched warps4")
