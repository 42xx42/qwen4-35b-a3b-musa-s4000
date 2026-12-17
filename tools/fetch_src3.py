import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4000_conn
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vllm_src')
REMOTE = '/usr/local/lib/python3.10/dist-packages/vllm'
items = [
    'model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py',
]
c = s4000_conn.connect(); sftp = c.open_sftp()
for it in items:
    r = REMOTE + '/' + it
    l = os.path.join(DEST, it)
    os.makedirs(os.path.dirname(l), exist_ok=True)
    sftp.get(r, l); print('get', it, os.path.getsize(l))
sftp.close(); c.close()
