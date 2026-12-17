"""启动 qwen4-vllm（INT8 compressed-tensors + TileLang MoE）。

可用环境变量覆盖：
  OFFLOAD_GB  cpu offload 大小（默认 16）
  MAX_LEN     --max-model-len（默认 4096）
  GEMV        1/0 是否开 MUSA INT8 小 M GEMV kernel（默认 1）
  EAGER       1 加 --enforce-eager（默认 1）
  SERVE_LOG   日志路径
  EXTRA_ARGS  额外 CLI 参数（空格分隔）
"""
import subprocess, time, os

BASE = "/root/autodl-tmp/qwen4-vllm"
LOG = os.environ.get("SERVE_LOG", "/root/autodl-tmp/vllm_native.log")
OFFLOAD = os.environ.get("OFFLOAD_GB", "16")
MAX_LEN = os.environ.get("MAX_LEN", "4096")
GEMV = os.environ.get("GEMV", "1")
EAGER = os.environ.get("EAGER", "1")
EXTRA = os.environ.get("EXTRA_ARGS", "").split()

subprocess.run(["pkill", "-f", "vllm serve"], check=False)
time.sleep(2)
env = os.environ.copy()
pp = env.get("PYTHONPATH", "")
env["PYTHONPATH"] = ("/opt/tilelang_only:" + pp) if pp else "/opt/tilelang_only"
env["VLLM_CACHE_ROOT"] = "/root/autodl-tmp/vllm_cache"
env["Q4_DEBUG"] = "0"
if GEMV == "1":
    env["VLLM_MUSA_INT8_MOE_GEMV"] = "1"
    env["VLLM_MUSA_INT8_LINEAR_M1_GEMV"] = "1"
out = open(LOG, "w")
cmd = ["vllm", "serve", BASE,
       "--max-model-len", MAX_LEN,
       "--port", "8000",
       "--served-model-name", "qwen4-35b-a3b",
       "--trust-remote-code",
       "--cpu-offload-gb", OFFLOAD,
       "--moe-backend", "tilelang"]
if EAGER == "1":
    cmd.append("--enforce-eager")
cmd += EXTRA
subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                 start_new_session=True, close_fds=True, env=env)
time.sleep(8)
print(subprocess.run(["pgrep", "-af", "vllm serve"], capture_output=True, text=True).stdout[:400])
