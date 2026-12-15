"""Offline parity oracle only. Run using AmphionLive's mac environment."""
import sys
from pathlib import Path
mac = Path('../AmphionLive/mac').resolve()
sys.path.insert(0,str(mac))
import numpy as np
import mlx.core as mx
from amphionlive_mlx.perception import MLXPerceptionStage
from amphionlive_mlx.thinker import MLXThinkerStage,make_prompt_cache
p = mac/'models/AmphionLive-1.0-9B-MLX-4bit'
def show(name,x):
    z=np.asarray(x.astype(mx.float32)).flatten()
    print(name,z[:5],np.linalg.norm(z))
l=MLXPerceptionStage.from_model_dir(p/'encoder')
s=l.new_session()
for block in np.split((np.sin(np.arange(5120)*.075)*.15).astype('f'),4):
    a=l.step_block(s,block).encoder_frame
a=a.reshape(1,1,-1)
show('encoder',a)
m=MLXThinkerStage.from_model_dir(p)
print(m.layout.session_prompt('qa','en',[],'',True))
u=m.heads.project_user(a)
show('project',u)
y,_=m.heads.fusion(u,u,mx.ones((1,1),dtype=mx.bool_))
show('fusion',y)
ids=m.layout.encode_text('<|im_start|>user\nWhat is two plus two?<|im_end|><|im_start|>assistant\n<think></think>')
print(ids)
c=make_prompt_cache(m.lm)
h,z=m._forward_last(m._embed_ids(ids),c)
show('h',h)
show('logits',z)
print('best',mx.argmax(z).item(),'yield',m.heads.readout_yield_logits(h,a.reshape(-1),readout='real').selected_logits.item())
_,z=m._forward_last(y,c)
show('incremental',z)
print(mx.argmax(z).item())
