# Per-layer dump of the fork's MAGI-2 text encoder (Qwen3.5-27B int8 ConvRot) on CPU for one prompt: embedding output,
# the residual stream after every layer, and the sub-stages of layers 0 (DeltaNet) and 3 (attention).
# usage: oracle_te_dump.py <te.safetensors> <prompt text> <out.safetensors>
import os, sys, time
sys.path.insert(0, "/src/fork")
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
from comfy.cli_args import args
args.cpu = True
import comfy.sd
from safetensors.torch import save_file
te_path, text, out_path = sys.argv[1:4]
clip = comfy.sd.load_clip([te_path], clip_type=comfy.sd.CLIPType.MAGI2)
sdm = clip.cond_stage_model.qwen35_27b; tr = sdm.transformer.model
out = {}; info = {}
def keep(name, idx=None):
    def hook(mod, inp, res):
        t = res[idx] if idx is not None else res
        if name not in info: info[name] = str(t.dtype)
        out[name] = t.detach().float().clone()
    return hook
tr.embed_tokens.register_forward_hook(keep("embed"))
for i, layer in enumerate(tr.layers):
    layer.register_forward_hook(keep("x%02d" % i, 0))
for i in (0, 3):
    l = tr.layers[i]
    l.input_layernorm.register_forward_hook(keep("L%d.in_norm" % i))
    (l.linear_attn if i == 0 else l.self_attn).register_forward_hook(keep("L%d.mix" % i, 0))
    l.mlp.register_forward_hook(keep("L%d.mlp" % i))
l0 = tr.layers[0].linear_attn
l0.in_proj_qkv.register_forward_hook(keep("L0.qkv")); l0.in_proj_z.register_forward_hook(keep("L0.z")); l0.in_proj_a.register_forward_hook(keep("L0.a")); l0.in_proj_b.register_forward_hook(keep("L0.b"))
l0.conv1d.register_forward_hook(keep("L0.conv")); l0.norm.register_forward_hook(keep("L0.gnorm")); l0.out_proj.register_forward_hook(keep("L0.out"))
l3 = tr.layers[3].self_attn
l3.q_proj.register_forward_hook(keep("L3.q")); l3.k_proj.register_forward_hook(keep("L3.k")); l3.v_proj.register_forward_hook(keep("L3.v")); l3.o_proj.register_forward_hook(keep("L3.o"))
t0 = time.time(); tokens = clip.tokenize(text); cond = clip.encode_from_tokens(tokens)
out["cond"] = cond.float().contiguous()
ids = [t[0] for t in tokens["qwen35_27b"][0]]
out["ids"] = torch.tensor(ids, dtype=torch.float32)
print("tokens", len(ids), "time %.1fs" % (time.time() - t0), "cond", tuple(cond.shape), cond.dtype)
print("dtypes", info)
print("model dtype", sdm.transformer.dtype, "weight type", type(tr.layers[0].mlp.gate_proj.weight).__name__, getattr(tr.layers[0].mlp.gate_proj, "quant_format", None))
for k in ("embed", "x00", "x03", "x61", "x63"): print(k, tuple(out[k].shape), "rms %.4f" % out[k].pow(2).mean().sqrt())
print("cond == x61:", torch.equal(out["cond"].reshape(-1), out["x61"].reshape(-1)), (out["cond"].reshape(-1) - out["x61"].reshape(-1)).abs().max().item())
save_file({k: v.contiguous() for k, v in out.items()}, out_path, metadata={"text": text})
