# Run the fork's own sampling pipeline (Guider_LTXAVDualCFG + uni_pc_flow + flow_unipc) on CPU with OUR noise and text
# embeddings, to validate our C++ sampler end to end. usage: oracle_sample.py <index.json> <our_run.safetensors> <cond.st> <neg.st> <steps> <out.st>
import os, sys, time
sys.path.insert(0, "/src/fork")
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
from comfy.cli_args import args
args.cpu = True
import comfy.sd, comfy.samplers
from comfy.nested_tensor import NestedTensor
from comfy_extras.nodes.nodes_lt import Guider_LTXAVDualCFG
from safetensors.torch import load_file, save_file
ckpt, ours, cond_p, neg_p, steps, out_p = sys.argv[1:7]; steps = int(steps)
run = load_file(ours); nv, na = run["noise.video"], run["noise.audio"]
model = comfy.sd.load_diffusion_model(ckpt)
guider = Guider_LTXAVDualCFG(model); guider.set_conds([[load_file(cond_p)["cond"], {}]], [[load_file(neg_p)["cond"], {}]]); guider.set_cfg(5.0, 7.0)
sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "flow_unipc", steps)
print("sigmas", [round(float(s), 6) for s in sigmas], flush=True)
t0 = time.time()
out = guider.sample(NestedTensor((nv, na)), NestedTensor((torch.zeros_like(nv), torch.zeros_like(na))), comfy.samplers.ksampler("uni_pc_flow"), sigmas, seed=0)
v, a = out.unbind()
print("sampled in %.1fs" % (time.time() - t0), tuple(v.shape), tuple(a.shape), flush=True)
save_file({"video": v.float().contiguous(), "audio": a.float().contiguous()}, out_p)
def rel(x, y): return float((x - y).norm() / y.norm())
print(f"OURS vs FORK: video rel {rel(run['video'], v.float()):.3e}  audio rel {rel(run['audio'], a.float()):.3e}", flush=True)
