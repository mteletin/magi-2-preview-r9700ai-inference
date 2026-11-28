#!/bin/bash
# Two runs of our CPU sampler (64x64, 1 s, 4 steps, same prompts/seed as runs/smoke_fp32) with the initial noise perturbed by 1e-6 and 1e-4.
cd /root/magi2/engine/ref; D=$(ls -d /root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/diffusion_models)
for eps in 1e-6 1e-4; do MAGI2_NOISE_EPS=$eps ./build/magi2_sample $D /root/magi2/calib/text/sp_en_barista.safetensors /root/magi2/calib/text/sp_en_news.safetensors /root/magi2/runs/smoke_eps$eps.safetensors 64 64 1.0 4 42 fp32 > /root/magi2/logs/chaos_$eps.log 2>&1; done
python3 -I - <<'PY'
import json,struct,array,math
def load(p):
    f=open(p,"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); b=8+n; out={}
    for k in ("video","audio"):
        s,e=h[k]["data_offsets"]; f.seek(b+s); a=array.array("f"); a.frombytes(f.read(e-s)); out[k]=a
    return out
def rel(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/sum(y*y for y in b))
R="/root/magi2/runs/"; base=load(R+"smoke_fp32.safetensors"); fork=load(R+"smoke_fork.safetensors"); e6=load(R+"smoke_eps1e-6.safetensors"); e4=load(R+"smoke_eps1e-4.safetensors")
print("final latent after 4 steps, relative difference (video / audio):")
for name,a,b in (("ours vs fork pipeline",base,fork),("ours: noise +1e-6 vs unperturbed",e6,base),("ours: noise +1e-4 vs unperturbed",e4,base),("ours +1e-6 vs fork",e6,fork)):
    print(f"  {name:36s} {rel(a['video'],b['video']):.3f} / {rel(a['audio'],b['audio']):.3f}")
PY
