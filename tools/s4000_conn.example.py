"""AutoDL S4000 SSH 连接助手（修复 DNS 缓存与端口探测）。

用法：
    from s4000_conn import connect, run, resolve_host

    c = connect()
    out, err = run("nvidia-smi")          # 单次命令
    out, err = run("echo a; echo b")      # 多条用分号串

设计要点（来自 2026-12-14 踩坑）：
- socket.gethostbyname 在本机偶发 Errno 11001，nslookup 却正常 -> 主用 nslookup，socket 兜底
- 原 s4000_run.py 的 resolve() 缓存命中直接 return，IP 变了也不重解析 -> 缓存 IP 必须先探测端口
- 端口不通通常=实例欠费/关机，不是 DNS 问题 -> 明确区分并报出，别让用户干等
"""

import os
import re
import socket
import subprocess
import time

import paramiko

HOST = "connect.sha1.seetacloud.com"
PORT = 13192  # replace with your instance ssh port
USER = "root"
PWD = "YOUR_ROOT_PASSWORD"  # from AutoDL console
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "s4000_ip.txt")


def _port_open(ip, port=PORT, timeout=3):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def resolve_host(force=False):
    """返回当前可连通的 IP。缓存 IP 先探测端口，失效则重新解析。"""
    cached = ""
    if os.path.exists(CACHE):
        cached = open(CACHE, encoding="utf-8").read().strip()
    if cached and not force and _port_open(cached):
        return cached

    ips = []
    # 主用 nslookup（本机 socket 解析会抽风）
    try:
        raw = subprocess.run(["nslookup", HOST], capture_output=True, timeout=12).stdout
        out = raw.decode("utf-8", errors="ignore")  # 中文 Windows nslookup 输出是 GBK
        ips += re.findall(r"Address:\s*(\d+\.\d+\.\d+\.\d+)", out)
    except Exception:
        pass
    # socket 兜底
    try:
        ips += socket.gethostbyname_ex(HOST)[2]
    except Exception:
        pass

    seen = set()
    for ip in ips:
        if ip in seen or ip in ("223.5.5.5", "114.114.114.114", "8.8.8.8"):
            continue
        seen.add(ip)
        if _port_open(ip):
            open(CACHE, "w", encoding="utf-8").write(ip)
            return ip
    return None  # 解析到了但端口全不通 -> 实例多半没开机/欠费


def connect(timeout=12, retries=12):
    last = None
    for i in range(retries):
        ip = resolve_host(force=(i > 0))
        if not ip:
            last = RuntimeError(
                f"{HOST}:{PORT} 解析成功但端口不通——实例很可能欠费停机或未开机。"
                "请到 AutoDL 控制台确认实例状态并充值/开机后重试。"
            )
        else:
            try:
                c = paramiko.SSHClient()
                c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                # 无卡模式只有 0.5 核/2G，sshd 起 banner 偶尔很慢 -> 单次短超时、多轮快速重试
                c.connect(
                    ip, port=PORT, username=USER, password=PWD,
                    timeout=timeout, banner_timeout=15, auth_timeout=15,
                )
                return c
            except Exception as e:  # noqa: BLE001
                last = e
        if i < retries - 1:
            time.sleep(2)
    raise last


def run(cmd, timeout=60):
    c = connect()
    try:
        _, out, err = c.exec_command(cmd, timeout=timeout)
        return out.read().decode(errors="ignore"), err.read().decode(errors="ignore")
    finally:
        c.close()


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "hostname; mthreads-gmi 2>&1 | head -12"
    o, e = run(cmd, timeout=int(sys.argv[2]) if len(sys.argv) > 2 else 60)
    print(o[:4000])
    if e.strip():
        print("ERR:", e[:500])
