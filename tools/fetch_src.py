import os, stat, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4000_conn

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vllm_src')
REMOTE = '/usr/local/lib/python3.10/dist-packages/vllm'
items = [
    'models/qwen4_exp',
    'model_executor/layers/sparse_attn_indexer.py',
    'model_executor/layers/fused_moe/experts/tilelang_moe.py',
    'model_executor/layers/fused_moe/experts/tilelang_moe_gemv.py',
    'model_executor/kernels/linear/scaled_mm/tilelang.py',
    'musa_tools/config.json',
]
c = s4000_conn.connect()
sftp = c.open_sftp()
os.makedirs(DEST, exist_ok=True)

def walk(rdir, ldir):
    os.makedirs(ldir, exist_ok=True)
    for e in sftp.listdir_attr(rdir):
        name = e.filename
        if name == '__pycache__' or name.endswith('.pyc'):
            continue
        r = rdir + '/' + name
        l = os.path.join(ldir, name)
        if stat.S_ISDIR(e.st_mode):
            walk(r, l)
        else:
            sftp.get(r, l)
            print('get', r.replace(REMOTE + '/', ''), e.st_size)

for it in items:
    r = REMOTE + '/' + it
    try:
        st = sftp.stat(r)
    except IOError:
        print('MISSING', r); continue
    if stat.S_ISDIR(st.st_mode):
        walk(r, os.path.join(DEST, it))
    else:
        l = os.path.join(DEST, it)
        os.makedirs(os.path.dirname(l), exist_ok=True)
        sftp.get(r, l)
        print('get', it, st.st_size)
sftp.close(); c.close()
print('DONE')
