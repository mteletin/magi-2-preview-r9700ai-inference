# Encode prompts with the fork's MAGI-2 text encoder (Qwen3.5-27B int8 ConvRot) on CPU. One process, model loaded once.
# usage: oracle_text_encode.py <te.safetensors> <prompts.json> <negative.txt> <out_dir>
import json, os, sys, time
sys.path.insert(0, "/src/fork")
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
from comfy.cli_args import args
args.cpu = True
import comfy.sd
from safetensors.torch import save_file
te_path, prompts_path, neg_path, out_dir = sys.argv[1:5]
t0 = time.time(); clip = comfy.sd.load_clip([te_path], clip_type=comfy.sd.CLIPType.MAGI2); print("text encoder loaded %.1fs" % (time.time() - t0), flush=True)
items = json.load(open(prompts_path)) + [{"id": "negative", "cat": "negative", "text": open(neg_path).read().strip()}, {"id": "empty", "cat": "empty", "text": ""}]
for it in items:
    path = os.path.join(out_dir, it["id"] + ".safetensors")
    if os.path.exists(path): print("have", it["id"]); continue
    t1 = time.time(); tokens = clip.tokenize(it["text"]); cond = clip.encode_from_tokens(tokens)
    cond = cond.float().contiguous()
    save_file({"cond": cond}, path, metadata={"id": it["id"], "cat": it["cat"], "text": it["text"]})
    print(f"{it['id']:20s} tokens {cond.shape[1]:4d} rms {cond.pow(2).mean().sqrt():.3f} nan {torch.isnan(cond).any().item()}  {time.time()-t1:.1f}s", flush=True)
