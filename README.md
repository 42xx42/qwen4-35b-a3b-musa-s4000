# Qwen4-35B-A3B on Moore Threads MUSA (MTT S4000 48GB)

把 **Qwen4-35B-A3B-FP8**（MoE，40 层，256 专家 top-8，带 PLE n-gram 表 + QSA 稀疏注意力 + GDN 线性注意力 + HyperConnection）在单张 **MTT S4000 48GB**（MUSA 5.2.0，cap 22）上用 **vLLM-MUSA** 跑通并调优的完整记录。

> 硬件：AutoDL MTT S4000 48GB（47.9 GiB 可用），驱动 5.2.0-server
> 软件：vLLM `0.29.1.dev0+g98dff2a.d20260926`（vLLM-MUSA）、Triton 3.2（MUSA 后端）、torch_musa 2.11、TileLang（`/opt/tilelang_only`）
> 模型：`Qwen4-35B-A3B-FP8`（33 分片，56 GiB）→ 本方案转成 **INT8 channelwise**（compressed-tensors，60.3GB 含 scale），MoE 走 **TileLang INT8** 后端

## 结果一览

| 阶段 | 单流稳态 | 备注 |
|---|---|---|
| 基线（eager, offload 16, 无 GEMV） | ~5.4 tok/s | 首次跑通 |
| + MUSA INT8 小 M GEMV 内核 | ~6.9 tok/s | `VLLM_MUSA_INT8_MOE_GEMV=1`、`VLLM_MUSA_INT8_LINEAR_M1_GEMV=1` |
| + cudagraph（`mode=0` + `FULL_DECODE_ONLY`） | **11.5–13.3 tok/s** | 绕开 torch.compile 的 dynamo bug，直接捕获 eager 图 |
| + MTP 投机解码（`method=mtp`, 1 token） | **14.8–18.6 tok/s** | 接受率 ~70%（206/295） |

并发（spec=2, max-num-seqs=4, capture [1,2,4]）：n=1 13.6、n=2 聚合 19.9、n=4 聚合 17.6 tok/s。

质量抽测（greedy, temp=0）：`The capital of France is` → `Paris...`；`2+3=` → `5`；计数 1..50 正确；needle `7391` 正确；中文 `北京...`；段落连贯。
注意：QSA topk 只在上下文超过 `indexer_budget=2048` token 后才真正筛选块；长上下文已用 needle 验证：prompt 226 / 1176 / 2506 / 3266 token 全部正确答出埋入的 7391（2506/3266 真正触发块筛选 → QSA 语义正确）。

## 为什么这么折腾（关键坑）

1. **FP8 MoE 在 S4000 上跑不了**：Triton-MUSA 在 cap 22 上 FP8 `tl.dot` 的代码生成是坏的（IR 里 `__mt_tt_e4m3_to_f32` 无参数调用 + libdevice.bc 无该符号 → lld 报 `R_MTGPU_REL32_DWORD ... recompile with -fPIC`）；TileLang FP8 MoE 只支持 channelwise，checkpoint 是 128×128 blockwise。→ 把 routed experts（31488 个张量，其余线性层原本就是 BF16）逐分片转成 **INT8 channelwise**（`tools/remote_convert_int8_v2.py`），走 `TileLangInt8Experts`。
2. **MUSA 设备端 FP8→BF16 cast 是坏的**（静默出垃圾值）→ PLE n-gram 反量化改 256 项 uint8 LUT（`patches/remote_patch_ple_lut.py`）。
3. **MUSA 不支持 fp8 的 index_select / embedding** → uint8 视图查表再 view 回 fp8（`patches/remote_patch_ple_embed.py`）。
4. **`torch.ops._C` 没有 topk 算子**（`cooperative_topk` / `persistent_topk` 是 CUDA 专属）→ `_qsa_topk_torch` 用 torch.topk 回退（`patches/remote_patch_qsa_topk.py`）。
5. **Triton 3.2(MUSA) 缺 `tl.gather` / `tl.extra.cuda`** → QSA metadata 切纯 torch 路径（`patches/remote_patch_qsa.py`）；`typing_patch.py` 里加 `triton.language.extra.cuda` 空 shim（`patches/remote_patch_triton.py`）。
6. **MUSA 不支持 UVA D2H**：`--cpu-offload-gb` 下 PLE 分片加载的 `copy_` 报 `operation not permitted` → host→host 拷贝（`patches/remote_patch_ple.py`）。
7. **`--enforce-eager` 必须**（torch.compile/dynamo 在 MUSA 报 `__objclass__` bug）；但 **cudagraph 可以用 `mode=0`（不编译）直接捕获 eager**：`--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",...}'`。
8. **`torch.isfinite` 不能被 MUSA graph 捕获**（`operation not permitted when stream is capturing`）→ QSA topk 回退里改成 `vals > -1e30`（`patches/remote_fix_topk2.py`）。
9. **cudagraph 显存紧**：必须 `--cpu-offload-gb 24`（实际 offload 24.12 GiB，GPU 权重 30.64 GiB）+ `--gpu-memory-utilization 0.94~0.95` + `--kv-cache-memory 1073741824`（1 GiB），否则图捕获或 KV 分配 OOM。
10. **MTP 投机解码**：draft 模型走 MRoPE 分支时 `_norm_rope` 里 `pos_rows[axis]`（tuple + `tl.static_range`）在 Triton 3.2(MUSA) 报 `unsupported tensor index: constexpr[0]` → 把三轴显式展开（`patches/remote_patch_pre_indexer.py`）。
11. 其它：checkpoint 是多模态版，只跑语言模型 → `patches/remote_patch_q4mapper.py` 丢弃 `model.visual.*`；架构名 `Qwen4MoeForConditionalGeneration` → 用 `model_type=qwen4_exp` / `architectures=["Qwen4ExpForCausalLM"]` 的配置目录（`tools/remote_make_q4exp_dir.py` 等价物见 docs）。

## 目录结构

```
docs/PROGRESS-2026-12-15-night.md   完整过程记录（含每天的进展、命令、踩坑、数值）
patches/                            远程补丁脚本（在实例上 python3 执行，均带 anchor 检查/幂等）
tools/                              启动/压测/质量测试/权重转换/源码拉取脚本
  remote_serve_native.py            启动 vLLM（环境变量控制 OFFLOAD_GB/MAX_LEN/GEMV/EAGER/EXTRA_ARGS/SERVE_LOG）
  remote_bench2.py / remote_bench_conc.py / remote_quality.py
  remote_convert_int8_v2.py         FP8 blockwise → INT8 channelwise 逐分片转换
  s4000_conn.example.py             SSH 连接模板（不含密码）
reference/vllm_src/                 已打补丁后的关键源码快照（qwen4_exp、GDN、TileLang MoE 等）
```

## 快速复现

1. 准备（AutoDL S4000 实例，MUSA 5.2.0 镜像，vLLM-MUSA `0.29.1.dev0+g98dff2a.d20260926`）：
   - `PYTHONPATH=/opt/tilelang_only`；`libz3.so.4.15` 拷到 `/usr/lib/x86_64-linux-gnu/`
   - 权重目录 `/root/autodl-tmp/qwen4-fp8`（原 FP8），转换：`python3 tools/remote_convert_int8_v2.py`（约 10 分钟，原地改写分片 + index + config；备份 `.fp8bak`）
   - 配置目录 `/root/autodl-tmp/qwen4-vllm`：config.json 改 `model_type=qwen4_exp`、`architectures=["Qwen4ExpForCausalLM"]`，其余文件软链到 `qwen4-fp8`
2. 打补丁（按顺序）：`remote_patch_q4mapper.py`、`remote_patch_ple.py`、`remote_patch_ple_ct.py`、`remote_patch_ple_embed.py`、`remote_patch_ple_lut.py`、`remote_patch_qsa.py`、`remote_patch_qsa_topk.py`、`remote_fix_topk2.py`、`remote_patch_triton.py`、`remote_patch_pre_indexer.py`（可选 `remote_patch_prof.py` 分段计时，env `Q4_PROF=1`）
3. 启动：
```bash
EAGER=0 OFFLOAD_GB=24 MAX_LEN=2048 GEMV=1 \
EXTRA_ARGS='--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]} --max-num-seqs 4 --gpu-memory-utilization 0.94 --kv-cache-memory 1073741824 --speculative-config {"method":"mtp","num_speculative_tokens":1}' \
python3 /root/autodl-tmp/remote_serve_native.py
```
初始化约 3.5 分钟（主模型加载 ~55s + 捕获 2 图 + draft 模型加载 + draft 图捕获）。tokenizer 无 chat template，用 `/v1/completions`。

## 已验证的两个 Profile（2026-12-18 凌晨）

**Profile T（默认推荐，吞吐+长上下文）**
```bash
EAGER=0 OFFLOAD_GB=28 MAX_LEN=4096 GEMV=1 \
EXTRA_ARGS='--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]} --max-num-seqs 8 --gpu-memory-utilization 0.94 --kv-cache-memory 1073741824 --max-num-batched-tokens 512 --speculative-config {"method":"mtp","num_speculative_tokens":1}' \
python3 /root/autodl-tmp/remote_serve_native.py
```
- 实际 offload 28.05 GiB，GPU 权重 27.92 GiB；KV 10,360 tokens
- 单流 12.6~15.1 tok/s；并发 n=2 22.1 / n=4 26.9 / n=8 聚合 28.4 tok/s
- prefill：202 tok 2.5s、1152 tok 9.6s；长上下文 needle 到 3266 token 全对（>2048 触发 QSA 块筛选）

**Profile S（单流 decode 最快，但 prefill 慢 ~3 倍、并发不涨）**
```bash
EAGER=0 OFFLOAD_GB=30 MAX_LEN=4096 GEMV=1 \
EXTRA_ARGS='--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2]} --max-num-seqs 4 --gpu-memory-utilization 0.94 --kv-cache-memory 536870912 --max-num-batched-tokens 512 --cpu-offload-params ngram_embedding --speculative-config {"method":"mtp","num_speculative_tokens":1}' \
python3 /root/autodl-tmp/remote_serve_native.py
```
- 只 offload PLE n-gram 表（19.07 GiB，冷表），GPU 权重 36.89 GiB → decode 18.3~23.1 tok/s
- 但显存贴边（~200MB 余量）：prefill 202 tok 5.8s / 1152 tok 31s；capture 稍大即 OOM；启动偶发失败可降 kv-cache-memory 到 384~448MiB

**prefill 速度规律**：512 token chunk + ~2GB 以上显存余量时最快；chunk=1024 或余量不足（<300MB）时 prefill 慢 3 倍（torch_musa 分配器反复向驱动申请释放）。

## 2026-12-20：QSA prefill 提速 2.6~3.2x（warps=4）+ 300k 上下文摸底

- **prefill 慢的根因**（分段计时）：1152 token 的 prefill（chunk 512×2+120）里 QSA 10 层 full attention 占 11.2/12.6/4.0 s，MoE 0.23s、GDN 0.24s；indexer 仅 1~5ms → 几乎全部时间在 `qsa_sparse_paged_attention` Triton kernel。
- **根因之根因**：MUSA 上 Triton `tl.dot` bf16 只有 ~3.2 TFLOPS（`torch.mm` 36.5 TFLOPS），QSA kernel 默认 prefill 分支 `num_warps=2` → 270ms/512 行；独立微基准扫参 `block_n=64, splits=1, warps=4` → **55ms（4.9x）**。
- **补丁** `patches/remote_patch_qsa_warps.py`：把 `qsa_sparse_paged_attention` 三个大 M 分支的 `partial_warps` 2→4（已打到实例，reference 快照同步）。
- **实测**（Profile S，同配置）：prefill 202/1152/3242 tok：**5.25/30.2/88.1 s → 1.99/11.7/27.5 s**；decode 18.5/19.3/23.0 不变；longctx needle 226~3266 全对；decode 形状（rows=2）kernel 已 0.65ms/层，不是瓶颈。
- **KV 记账实测**：`--kv-cache-memory 512MiB` → prefix caching 开 5,059 tokens（103.6KB/token），关 6,616 tokens（81.2KB/token）。81.2KB/token ≈ 40 层 × 2 kv heads × 256 × 2 × 2B（**uniform 页：30 层 GDN 也被分了 KV 页**，实际只需 10 层 ~20.5KB/token）。→ 300k KV 实际需要 ~6-7GiB，但按现记账要 23.2GiB（关 PC）/30.4GiB（开 PC），单卡 48GB 配 28~37GiB 权重装不下。
- **结论**：4k 场景 prefill 已可用（~8.5ms/token）；300k 需要 ① KV 记账瘦身（异质页/去 GDN 假 KV 页）或 ② 大量 offload 权重/INT4 权重 或 ③ 多卡；QSA kernel 还可继续压（torch/SDPA 稠密路径 0.4ms vs 55ms，差距仍在）。

## 2026-12-21：300k 上下文单卡可行性（通过）

- 配置：`--cpu-offload-gb 52 --cpu-offload-params ngram_embedding experts`（offload 49.19GiB：ngram 19.07 + 全部专家 30.1）→ GPU 权重仅 **6.78GiB**；`--max-model-len 327680 --kv-cache-memory 8GiB --no-enable-prefix-caching --max-num-batched-tokens 512` + capture[1,2] + MTP。
- 日志：`GPU KV cache size: 358,400 tokens, Maximum concurrency for 327,680 tokens per request: 1.09x`（**23.4KB/token**，= 10 层 QSA KV 20.5KB + indexer 3KB；注意 MAX_LEN=4096 时是 81.2KB/token，差异原因待查）；启动后显存 used 28.6GiB / 47.9GiB。
- 速度（专家全在 CPU 走 PCIe）：decode **8.65/11.14/13.31 tok/s**；prefill 202→3.4s、1152→9.5s、7066→35.7s、14096→66.9s（~4.8ms/token）；needle 7066/14096 全对。
- 推算 300k prefill ≈ 24 分钟（QSA 再快 5~10x 才实用）；300k 下 decode 未实测（预计 8~13 tok/s）。
- 运维注记：AutoDL 克隆到新机后数据盘可能不会自动拷贝（数据盘 0%），可用控制台「跨实例拷贝数据」从源实例拷 `/root/autodl-tmp/*`（实测 207MB/s）。

## 待办（下一步）

1. ~~长上下文 QSA 正确性~~（已完成，见上：needle 到 3266 token 全对）。
2. ~~并发~~（已完成：spec=1 下 capture sizes 需覆盖 请求数×2；Profile T 并发 n=8 聚合 28.4 tok/s）。
3. **Profile S 的 prefill 提速（2026-12-19 复测：已排除调参可能）**：S 单流 decode 18~23 tok/s，prefill ~26ms/token（202 tok 5.2s / 1152 tok 30s / 3242 tok 88s）。复测发现：① `max-num-batched-tokens` 256 与 512 完全一致；② Profile T 原样在 047 机复测 decode 只有 8.0~8.2 tok/s、prefill 与 S 一样慢（日志中 12.6~15.1 / 2.5s / 9.6s 未复现）；③ S 空闲余量 3.7GB，T 4.0GB，prefill 不随余量变化 → 慢在 kernel/build 层，不是分配器抖动。④ S 想放开并发（capture[1,2,4,8]+kv1G+seqs8）在引擎初始化阶段 OOM 失败。**当前最终可用配置 = Profile S**（按今天实测全面优于 T）。
4. **继续压 kernel**：cudagraph 后每步 ~55–75 ms，离带宽上限（~4.3 ms/token @768GB/s、激活权重 ~3.3GB）还差 ~15x。剖析（eager, 16 步平均，每步 152ms）：mlp(MoE+shared) 62.5ms、attn_full(QSA,10层) 27ms、attn_linear(GDN,30层) 24ms、hc mix 36.5ms、ple 3.3ms。剩余空间在 MUSA 上的 MoE GEMV / QSA / GDN / hc kernel 实现。
5. 参考：社区另有一份 INT4 W4A16 方案（`flyiot/Qwen4-35B-A3B-INT4-MUSA`，单流 7.6 tok/s），其 QSA topk 回退有复读 bug；本方案未复现该复读。

## 声明

- 原始权重来自 HuggingFace；本仓库只含脚本、补丁与文档，不含权重。
- 仓库不含任何账号凭据/Token（`tools/s4000_conn.example.py` 为占位模板）。
- 依赖的 vLLM 源码为 Apache-2.0，`reference/vllm_src/` 为打补丁后的快照，仅作对照参考。
- 本仓库以 Apache-2.0 许可发布（见 `LICENSE`）。
