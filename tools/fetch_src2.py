import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4000_conn
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vllm_src')
REMOTE = '/usr/local/lib/python3.10/dist-packages/vllm'
items = [
    'models/qwen4_exp/common/qsa_cache.py',
    'models/qwen4_exp/common/ple.py',
    'model_executor/layers/qwen_gdn_linear_attn.py',
    'model_executor/layers/attention/qwen_gdn_linear_attn.py',
]
c = s4000_conn.connect()
sftp = c.open_sftp()
for it in items:
    r = REMOTE + '/' + it
    try:
        st = sftp.stat(r)
    except IOError:
        print('MISSING', it); continue
    l = os.path.join(DEST, it)
    os.makedirs(os.path.dirname(l), exist_ok=True)
    sftp.get(r, l)
    print('get', it, st.st_size)
sftp.close(); c.close()
