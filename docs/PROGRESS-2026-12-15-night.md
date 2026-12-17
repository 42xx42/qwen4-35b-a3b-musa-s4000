# S4000 Qwen4-35B-A3B-FP8-Abliterated 部署进展（2026-12-15 夜）

## 结论：vLLM 原生路径走通了 90%，卡在 S4000 的 Triton FP8 MoE 工具链 bug

## 已打通（远端实例持久化，关机保留）
1. 正确路线是 **vLLM 原生 Qwen4Exp 实现**（不是 --model-impl transformers）：
   - 新建 `/root/autodl-tmp/qwen4-vllm/`：config.json 改 `model_type=qwen4_exp`、`architectures=["Qwen4ExpForCausalLM"]`，其余 49 个文件软链到 `/root/autodl-tmp/qwen4-fp8/`
   - 启动脚本 `/root/autodl-tmp/remote_serve_native.py`（本地同文件）
2. 为走原生路径打的环境补丁：
   - `vllm/models/qwen4_exp/nvidia/model.py`：hf_to_vllm_mapper 增加丢弃 `model.visual.` / `visual.`（checkpoint 是多模态版，只跑语言模型）
   - `vllm/models/qwen4_exp/common/ple.py`：copy_ple_embedding_shard_ 对 UVA offload 参数改 host->host 拷贝（MUSA 不支持 D2H 到映射内存）
   - `typing_patch.py`（.pth 加载）：加 `triton.language.extra.cuda` shim（gdc_wait/gdc_launch_dependents 空函数；MUSA triton 无 .cuda 属性，vLLM kernel 死分支引用会触发 AttributeError）
   - `transformers/models/qwen4_moe/modeling_qwen4_moe.py`：`_supports_attention_backend = True`（transformers 路径用，可留）
3. 已验证：权重 33 分片完整加载（56GiB、GPU 34.74GiB + CPU offload 19.91GiB，78 秒加载完成）；`--enforce-eager` 绕过 torch.compile/dynamo 在 MUSA 的 `__objclass__` bug

## 当前唯一阻塞
`vllm serve /root/autodl-tmp/qwen4-vllm --max-model-len 8192 --port 8000 --served-model-name qwen4-35b-a3b --trust-remote-code --cpu-offload-gb 16 --moe-backend triton --enforce-eager`
在 profile_run 第一次 MoE forward 时编译 Triton `fused_moe_kernel` 失败：
```
ld.lld: error: relocation R_MTGPU_REL32_DWORD cannot be used against symbol '__mt_tt_e4m3_to_f32'; recompile with -fPIC
```
最小复现（本地 remote_test_fp8dot.py）：任何含 fp8 `tl.dot` 的 Triton kernel 在 S4000（capability 22）都编不过——triton_musa 后端 `allow_fp8e4nv = capability >= 31`，cap 22 时前端仍生成对 `__mt_tt_e4m3_to_f32` 的调用，而 libdevice.bc（cap<31 用的）里没有该定义 → 链接失败。改 libdevice.31.bc 的 protected→internal 无效（cap 22 不用它）。

## 下一步可尝试（按优先级）
1. **换 MoE 后端**：去掉 `--moe-backend triton` 看 auto 选什么（oracle 对 MUSA per-token/channel fp8 会选 TILELANG；但本模型是 128x128 块量化，未必）；试 `pip install tilelang`（清华镜像有 0.1.16，但大概率无 MUSA 支持）
2. **给 triton_musa 打补丁**：让 fp8 e4m3 `tl.dot` 在 cap 22 上走软件模拟（把 `__mt_tt_e4m3_to_f32` 定义塞进 libdevice.bc——从 libdevice.31.bc 抽取该函数定义或手写，并确保 non-preemptible）
3. **彻底换路径**：HF transformers 直接跑（`device_map="auto"` + CPU offload），或换有 CUDA 的卡（4090D/A100 有货的话）

## 现场
- 实例当前 running（GPU 模式，23:35 已无 vllm 进程），余额 ~¥8.9（GPU ¥1.96/h）
- 关机不计费，盘上数据保留

---

# 2026-12-16 白天：克隆到新机器 + 查明 S4000 跑不了 blockwise FP8 MoE

## 克隆（已成功）
- 用 API 克隆到 047机（machine_id f2m4ksu418，8/8 空闲，驱动 5.2.0-server），新实例 **f2m4ksu418-9249d358**
- SSH: connect.sha1.seetacloud.com:13192, pwd 见 s4000_conn.py（已更新）；旧实例 wq4wzmmxpc-0f445c24 仍 shutdown
- 克隆接口：POST /api/v1/order/instance/clone/payg，payload 见 conversation（含 copy_data_disk_after_clone=True）
- 注意：克隆后数据盘是**异步拷贝**的（实例已 running 但文件还在陆续写入，约 10 分钟），等 `unc_files.json` 校验 0 缺失再启动
- 克隆页面报"主机驱动和镜像MUSA版本不匹配"是因为选了驱动 2.7.0 的机器（013/001）；5.2.0-server 的机器兼容

## 结论：S4000 上 vllm-musa 跑不了 128x128 blockwise FP8 的 MoE
1. **Triton FP8 MoE**：S4000 capability 22，triton_musa 对 cap<31 的 fp8 支持是坏的——MLIR lowering 生成的 `__mt_tt_e4m3_to_f32` 调用**无参数**、且 libdevice.bc 里没有该定义 → lld 报 `R_MTGPU_REL32_DWORD ... recompile with -fPIC`。不是缺符号，是代码生成本身缺失（IR 里 `%450 = tail call fastcc float @__mt_tt_e4m3_to_f32()` 没传值）。
2. **TileLang FP8 MoE**：tilelang 其实装在 `/opt/tilelang_only`（需 `PYTHONPATH=/opt/tilelang_only` + 把 z3 的 libz3.so.4.15 拷到 /usr/lib/x86_64-linux-gnu）。但 TileLangFp8Experts 只支持 **channelwise** (kFp8StaticChannelSym × kFp8DynamicTokenSym)，我们的 checkpoint 是 blockwise 128×128 → `ValueError: FP8 MoE backend TILELANG does not support ... QuantKey(...GroupShape(row=128, col=128)...)`。
3. Humming/Marlin 都是 CUDA only；MUSA 只有 int8 小 M 的开关。
4. 线性层 blockwise FP8 在 MUSA 上其实是能跑的（profile_run 里 attention/GDN 跑过了才在 MoE 挂），只卡 MoE。

## 剩余选项
- A. 把 checkpoint 从 blockwise FP8 转成 compressed-tensors channelwise FP8（in-place 逐分片转换，约 30-60 分钟 CPU；精度略损；且 linear 层 channelwise 在 MUSA 上是否支持未验证）→ 能走 TileLang
- B. 换 CUDA 卡（A100 40G 无 fp8 核、需 Marlin/offload；4090D 24G 装不下 60GB）——都要重新折腾且余额只剩 ¥8.39
- C. 放弃 S4000 跑这个模型，等 vendor 修 triton_musa 或换官方支持矩阵里的卡

---

# 2026-12-16 晚：S4000 上 Qwen4-35B-A3B 跑通了（INT8 + TileLang）

## 结果
- 实例 f2m4ksu418-9249d358（047机）上 vLLM 服务正常：`health 200`
- 冒烟：`The capital of France is` → ` Paris. ...`；`1+1=` → `2 ...`；长文生成连贯
- 速度：单流 ~5.4 tok/s（128 tok / 23.5s；CPU offload 16GB + enforce-eager + QSA torch 回退，未开 int8 small-M GEMV）

## 方案（最终可用）
1. **权重转换**：原 checkpoint 只有 routed experts 是 blockwise FP8（31488 个张量，其余线性层全 BF16）。
   逐分片 in-place 转成 **INT8 channelwise**：`w_int8 = round(w_fp8 * scale_inv_expand / (row_amax/127))`，新 scale [out,1] f32 命名 `*.weight_scale`，删 `*.weight_scale_inv`；ngram embedding 的 fp8 shard + 全局 `weight_scale` 保持不动；index.json 同步改名。
   脚本：`remote_convert_int8_v2.py`（临时文件写 `/root/autodl-tmp/_tmp_convert`，根分区写回用原地覆盖；注意先删 `/root/.cache/vllm` 否则 30G 根分区会被 17G 编译缓存占满）。
2. **config.json**（qwen4-fp8 和 qwen4-vllm 两处）：`quantization_config` 改为 compressed-tensors：`format=int-quantized`，`weights: {num_bits:8,type:int,symmetric:true,strategy:channel,dynamic:false}`，`input_activations: {num_bits:8,type:int,symmetric:true,strategy:token,dynamic:true}`，`ignore=原 modules_to_not_convert`。qwen4-vllm 的 config 另保持 `model_type=qwen4_exp`、`architectures=["Qwen4ExpForCausalLM"]`。
3. **vLLM 补丁清单**（都在 /usr/local/lib/python3.10/dist-packages/vllm/ 下，已持久化在实例系统盘）：
   - `models/qwen4_exp/nvidia/ple_layer.py`：
     a) `_get_ple_embedding_quant_method` 对 CompressedTensorsConfig 也返回 `Qwen4ExpPLEFp8EmbeddingMethod`（保留 ngram embedding 的 fp8 路径）
     b) `Qwen4ExpPLEFp8EmbeddingMethod.embedding`：MUSA 不支持 fp8 index_select → 用 `w.view(torch.uint8)` 查表再 `.view(fp8)`
     c) `_dequantize_embeddings`：MUSA 设备端 fp8→bf16 cast 是坏的（出垃圾值）→ 用 256 项 uint8 LUT（CPU 生成后搬设备）
   - `models/qwen4_exp/nvidia/model.py`：hf_to_vllm_mapper 丢弃 `model.visual.`/`visual.`；另有 `_q4dbg` 调试函数（env Q4_DEBUG=0 时不打印）
   - `models/qwen4_exp/common/ple.py`：copy_ple_embedding_shard_ 对 UVA offload 参数 host->host 拷贝
   - `models/qwen4_exp/common/qsa_cache.py`：`build_qsa_metadata = _build_qsa_metadata_torch`（triton_musa 没有 tl.gather）
   - `models/qwen4_exp/nvidia/ops/qsa.py`：MUSA 下 topk 用 `_qsa_topk_torch`（torch.ops._C.cooperative_topk/persistent_topk 是 CUDA 专属）
   - `typing_patch.py`（.pth 加载）：typing 3.11 名字补齐 + `triton.language.extra.cuda` shim（gdc_wait/gdc_launch_dependents 空函数）
   - `transformers/models/qwen4_moe/modeling_qwen4_moe.py`：`_supports_attention_backend = True`
   - 系统依赖：`/opt/tilelang_only` 需 `PYTHONPATH=/opt/tilelang_only`；libz3.so.4.15 已拷到 /usr/lib/x86_64-linux-gnu
4. **启动命令**（`remote_serve_native.py`，在 /root/autodl-tmp/）：
   `PYTHONPATH=/opt/tilelang_only VLLM_CACHE_ROOT=/root/autodl-tmp/vllm_cache vllm serve /root/autodl-tmp/qwen4-vllm --max-model-len 8192 --port 8000 --served-model-name qwen4-35b-a3b --trust-remote-code --cpu-offload-gb 16 --moe-backend tilelang --enforce-eager`
   - 必须 `--enforce-eager`（torch.compile/dynamo 在 MUSA 报 `__objclass__` bug）
   - tokenizer 没有 chat template → 用 `/v1/completions`（或给 chat 请求传 chat_template）

## 注意
- 原 fp8 权重已被 in-place 转成 int8（原 config/index 有 .fp8bak 备份；若要回 fp8 需重下权重）
- 精度：二次量化（fp8→bf16→int8 channelwise），输出连贯，未做严格评测
- 可提速方向：`VLLM_MUSA_INT8_MOE_GEMV=1`、`VLLM_MUSA_INT8_LINEAR_M1_GEMV=1`（小 M 专用 int8 kernel）、减 offload、去掉 QSA torch topk 回退等

---

# 2026-12-17 调优：5.4 → 13.3 tok/s（+2.4x）

## 实例
- 新克隆实例 **blaz5eh0g2-0e6687bc**（024机，S4000，驱动 5.2.0-server）；旧实例 f2m4ksu418-9249d358（047机）和 wq4wzmmxpc-0f445c24 均 shutdown
- SSH: connect.sha1.seetacloud.com:10656（s4000_conn.py 已更新）；克隆数据盘异步拷贝约 10 分钟
- 系统盘 17G/30G（其中 9 个分片 17G 在 /root/qwen4-fp8-extra，被 qwen4-fp8 软链）；数据盘 41G/50G

## 实测结果（/v1/completions, temp=0, 单流）
| 配置 | 稳态 tok/s |
|---|---|
| 基线：eager, offload 16, 无 GEMV | ~5.4 |
| + GEMV 内核（VLLM_MUSA_INT8_MOE_GEMV=1 / VLLM_MUSA_INT8_LINEAR_M1_GEMV=1） | ~6.8–6.9 |
| + cudagraph FULL_DECODE_ONLY（mode=0 不编译） | **~12.5–13.3** |

## 可用启动配置（remote_serve_native.py 支持环境变量）
```
EAGER=0 OFFLOAD_GB=24 MAX_LEN=2048 GEMV=1 \
EXTRA_ARGS='--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]} --max-num-seqs 4 --gpu-memory-utilization 0.95 --kv-cache-memory 1073741824' \
python3 /root/autodl-tmp/remote_serve_native.py
```
- 关键：`--compilation-config` 字段名是 `mode`（0=不 torch.compile，绕开 dynamo 的 `__objclass__` bug），但 cudagraph 仍可捕获
- 必须 `--cpu-offload-gb 24`（实际 offload 24.12GiB，GPU 权重 30.64GiB）+ `--kv-cache-memory 1073741824`（1GiB），否则 OOM：offload 16/20 时图捕获或 KV 分配 OOM；offload 24 但 KV 不限额也会 OOM
- 初始化 ~31s（含捕获 3 个图 5s）

## 调优过程中发现并修掉的问题
1. **torch.isfinite 不可被 MUSA graph 捕获**（`operation not permitted when stream is capturing`）→ `_qsa_topk_torch` 中改为 `vals > -1e30`
2. MUSA 上 torch.topk/max/scatter/masked_fill/where 均可捕获（已单独验证）

## 性能剖析（Q4_PROF=1，eager 模式，16 步平均，每步 ~152ms）
- mlp（MoE+shared expert）：**62.5 ms/步**（41%）
- attn_full（QSA，10 层）：27 ms/步
- attn_linear（GDN，30 层）：24 ms/步
- hc_attn + hc_mlp（hyperconnection mix，每层 2 次）：20 + 16.5 ms/步
- ple：3.3 ms/步
→ 主因是 eager 下数千个小 kernel 的发射开销（MUSA 单次 launch 开销高），cudagraph 一次性拿回 ~2x

## 未做完 / 下一步可试
- 距离理论带宽上限（~230 tok/s FP8、~230 INT8）仍 ~17x：剩余瓶颈在 GDN/QSA/hc 的 kernel 效率与 MUSA 工具链
- 可试：offload 的模块明细（24.12GiB 里 ngram 表 ~19.9GiB 是大头，其余 ~4GiB 是什么未查）；hc/attention kernel 优化；更大 capture_sizes + max-num-seqs 提升并发吞吐
- Q4_PROF 探针仍在 model.py 里（env Q4_PROF=1 才生效，默认 0 无影响）

---

# 2026-12-17 深夜（充值后，047机 GPU 模式）：MTP 投机解码跑通，5.4 → 15~18 tok/s

## 环境
- 用 047 实例 f2m4ksu418-9249d358（端口 13192，密码见 s4000_conn.py）；先无卡模式拉源码到本地 `vllm_src/`，再切 GPU 模式（0.94 显存比例，该机启动时 free 45.48GiB 比 024 少 0.3G）
- 打上的补丁：remote_fix_topk2.py（topk 去 isfinite）、remote_patch_pre_indexer.py（_norm_rope MRoPE 分支去掉 tuple+static_range 索引）、新版 remote_serve_native.py

## 质量测试（cudagraph，非 MTP）
- fact: `Paris. The capital of France is not Lyon. Therefore...`（略怪但通顺）
- math: `5, 3+4=7...`；counting 1..18+ 正确；needle 7391 正确（短上下文）；zh `北京，...`；para 连贯
- 结论：QSA 短上下文（≤2048 token）可用；QSA topk 只有在上下文 > indexer_budget=2048 token 时才真正筛选块，需 max_model_len 4096 才能测（未做）

## MTP 投机解码（新增，+30~50%）
- 配置：`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`（模型自带 mtp 权重 1565 张量，mtp.num_hidden_layers=1）
- 首次启动失败：Triton 编译 `qsa_pre_indexer` 报 `ValueError('unsupported tensor index: constexpr[0]')`
  - 根因：draft 模型的 rotary_emb.mrope_section 非空 → IS_K_MROPE=True → `_norm_rope` 里 `pos_rows = (pos_t,pos_h,pos_w); pos_rows[axis]`（axis 来自 tl.static_range）在 Triton 3.2(MUSA) 不支持 tuple 用 constexpr 变量索引
  - 修复：remote_patch_pre_indexer.py 把三轴显式展开（6 个 tl.load 替换循环）
- spec=1：接受率 206/295=69.8%，单流 14.8~17.8 tok/s（fact 32 tok 2.19s=14.6；counting 64 tok 3.6s=17.8；para 96 tok 6.27s=15.3）
- spec=2：接受率 128/254=50.4%，单流 13.0~18.6 tok/s，与 spec=1 差不多
- 并发（spec=2，max-num-seqs=4，capture [1,2,4]）：n=1 13.6；n=2 聚合 19.9；n=4 聚合 17.6（4 并发反而不如 2，未深究）

## 当前推荐启动命令（047 已验证）
```
EAGER=0 OFFLOAD_GB=24 MAX_LEN=2048 GEMV=1 \
EXTRA_ARGS='--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]} --max-num-seqs 4 --gpu-memory-utilization 0.94 --kv-cache-memory 1073741824 --speculative-config {"method":"mtp","num_speculative_tokens":1}' \
python3 /root/autodl-tmp/remote_serve_native.py
```
- 047 启动初始化 ~3.5 分钟（主模型加载 ~55s + 图捕获 + draft 模型 + draft 图）
- 注意：047 无卡/GPU 切换会换启动模式；实例关机不丢盘

## 下一步可试
- 长上下文（max_len 4096，prompt >2048 token）测 QSA topk 真正筛选时的正确性
- 并发：max-num-seqs 8 + capture sizes 加 8；查 n=4 反而变慢的原因
- 剩余瓶颈（cudagraph 后每步 ~55-75ms，仍离带宽上限 4.3ms 差 ~15x）：kernel 效率（MoE GEMV / QSA / GDN / hc 的 MUSA Triton/TileLang 实现）

---

# 2026-12-18 凌晨（续）：长上下文验证 + 并发调优 + 选择性 offload

## ① 长上下文 QSA 正确性（已做）
- 配置：MAX_LEN=4096, --max-num-batched-tokens 512, --kv-cache-memory 512MiB（1GiB 时 prefill 1100 token 就 OOM：GDN chunked prefill 峰值内存 + MUSA 显存紧）
- needle 测试（filler 中间埋 "secret code: 7391"，问答案）：prompt 226 / 1176 / 2506 / 3266 tokens 全部正确答出 7391 ✅（2506/3266 > indexer_budget 2048，真正触发了 QSA topk 块筛选 → QSA 语义正确）
- 注：长上下文 prefill 很慢（3266 token 约 26s~89s，取决于 profile），decode 正常

## ② 并发调优（已做）
- 之前 n=4 变慢的原因：spec=1 下 decode 每步 token 数 = 请求数×2，capture_sizes [1,2,4] 只捕获到 M=2,4（覆盖 1~2 并发），4 并发走 eager 回退
- 另外 KV cache 512MiB 只有 4 个 1056-token 块（主模型+draft 各占块）→ 只能并发 2
- 修复：offload 26（实际 26.37GiB）+ kv 1GiB（10,360 tokens）+ capture [1,2,4,8]（捕获 M=2,4,8）+ max-num-seqs 8
- 结果（Profile T）：n=1 12.0 / n=2 21.6 / n=4 22.1 / n=8 聚合 26.9 tok/s（并发随 KV 放开而提升）
- 显存上限：kv 2GiB OOM；kv 1GiB 可

## ③ 显存/offload 优化（新发现，单流大提升）
- `--cpu-offload-params ngram_embedding` 选择性 offload：只把 PLE n-gram 表（19.07GiB，每 token 只查几行，冷）放 CPU，其余权重全上 GPU（36.89GiB）→ 单流从 12~14 提到 **18.3~23.1 tok/s**
- 代价：GPU 显存更紧 → 只能 capture [1,2] + kv 512MiB（并发停在 ~19 聚合）；capture [1,2,4] / [1,2,4,8] 在 capture 阶段 OOM
- Profile S 验证：质量测试全过（fact/math/counting/needle/zh/para），长上下文 needle 226/1176/2506/3266 全对（7391）
- 两个推荐 profile：
  - **Profile S（单流）**：`OFFLOAD_GB=30 MAX_LEN=4096 GEMV=1` + `--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2]} --max-num-seqs 4 --gpu-memory-utilization 0.94 --kv-cache-memory 536870912 --max-num-batched-tokens 512 --cpu-offload-params ngram_embedding --speculative-config {"method":"mtp","num_speculative_tokens":1}` → 单流 18~23 tok/s；注意启动在显存边缘（偶发 capture OOM，失败可把 kv 降到 384~448MiB 或再加一个 offload 层）
  - **Profile T（吞吐）**：`OFFLOAD_GB=26 MAX_LEN=4096 GEMV=1` + `--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]} --max-num-seqs 8 --gpu-memory-utilization 0.94 --kv-cache-memory 1073741824 --max-num-batched-tokens 512 --speculative-config {"method":"mtp","num_speculative_tokens":1}` → n=8 聚合 26.9 tok/s，单流 12~14
- 观察：Profile S 下长上下文 prefill 明显慢于 Profile T（3266 token 89s vs 26s），原因未查明（可能与 capture 尺寸/显存紧张有关，待查）

## 补充（01:00 前后）：prefill 慢的原因与 Profile T 调稳
- Profile T 用 offload 26 时显存贴边（偶发 capture OOM）；改 **OFFLOAD_GB=28**（实际 offload 28.05GiB，GPU 权重 27.92GiB）后稳定：kv 1GiB + capture [1,2,4,8] + max-num-seqs 8 + max-num-batched-tokens 512 可启动
- Profile T(offload28) 实测：单流 12.6~15.1 tok/s；prefill 202 tok 2.5s / 1152 tok 9.6s；并发 n=2 22.1 / n=4 26.9 / n=8 聚合 28.4 tok/s
- **prefill 慢与显存余量有关**：Profile S（选择性 offload，只剩 ~200MB 余量）prefill 202 tok 5.8s / 1152 tok 31s；Profile T(offload28，~2.3GB 余量) 只需 2.5s / 9.6s。T 把 max-num-batched-tokens 加到 1024 后 prefill 又变慢（202 tok 6.2s / 1152 tok 30.5s）——推测 chunk 变大后激活峰值吃掉余量，torch_musa 分配器反复向驱动申请/释放导致变慢。结论：**512 chunk + 约 2GB 以上余量** 是 prefill 快的关键
- 最终推荐（默认）：**Profile T(offload28, batched 512)**；纯单流长输出可用 Profile S（decode 19~23 tok/s 但 prefill 慢约 3 倍、并发不涨）
