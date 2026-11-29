# Golden oracle for the MAGI-2 turbo video decoder: the fork's TurboVAEDecoder on a crop of a real latent,
#   g.*  as it runs in production: through comfy.sd.VAE on the first visible GPU in bf16
#   f.*  the same decoder with the fp32 weights of the checkpoint, in fp32 on the CPU (the ideal arithmetic)
# and every stage's output of every temporal chunk (c0 = first chunk, ...), so that our decoder can be checked stage by stage.
# usage: oracle_turbo_decode.py <latents.safetensors> <turbo_vae.safetensors> <out.safetensors>
#   env ORACLE_CROP="t0,frames,y0,rows,x0,cols" (latent units, default 0,16,10,8,20,12), ORACLE_DETAIL=1: also the inner stages of chunk 0
import os, sys, time
sys.path.insert(0, "/src/fork")
import torch
from comfy.cli_args import args
args.cpu = False
import comfy.sd, comfy.utils, comfy.model_management as mm
from comfy.ldm.magi2 import latents as magi2_latents, turbo_vae
from comfy import latent_formats
from safetensors.torch import load_file, save_file
lat_path, turbo, out_path = sys.argv[1:4]
t0_, nf, y0, nh, x0, nw = [int(v) for v in os.environ.get("ORACLE_CROP", "0,16,10,8,20,12").split(",")]
detail = os.environ.get("ORACLE_DETAIL", "1") == "1"
lat = load_file(lat_path)["video"][:, :, t0_:t0_ + nf, y0:y0 + nh, x0:x0 + nw].contiguous().float()
sd, meta = comfy.utils.load_torch_file(turbo, return_metadata=True); vae = comfy.sd.VAE(sd=sd, metadata=meta); dec = vae.first_stage_model
fmt = latent_formats.Magi2(); dumps = {"in.latent": lat, "mean": fmt.latents_mean.flatten().float(), "std": fmt.latents_std.flatten().float()}
z = magi2_latents.video_decoder_input(vae, lat); dumps["in.z"] = z.float()   # decoder input in the VAE basis, rounded to the VAE dtype
print("latent", tuple(lat.shape), "vae dtype", vae.vae_dtype, "device", vae.device, "output dtype", vae.vae_output_dtype(), "config", turbo_vae.decoder_config(sd), flush=True)

def add_hooks(model, tag, store):
    state = {"chunk": -1}; hs = []
    def pre(mod, inp): state["chunk"] += 1
    hs.append(model.decoder.register_forward_pre_hook(pre))
    def keep(name, only_first=False):
        def f(mod, inp, out):
            if only_first and state["chunk"] != 0: return
            store["%s.c%d.%s" % (tag, state["chunk"], name)] = out.detach().float().cpu().clone()
        return f
    d = model.decoder
    hs.append(d.conv_in.register_forward_hook(keep("conv_in"))); hs.append(d.mid_block.register_forward_hook(keep("mid")))
    for i, b in enumerate(d.up_blocks): hs.append(b.register_forward_hook(keep("up%d" % i)))
    hs.append(d.conv_out.register_forward_hook(keep("conv_out")))
    if detail:
        for i, r in enumerate(d.mid_block.resnets): hs.append(r.register_forward_hook(keep("mid.res%d" % i, True)))
        hs.append(d.mid_block.resnets[0].conv1.register_forward_hook(keep("mid.res0.conv1", True)))
        for i, b in enumerate(d.up_blocks):
            if b.conv_in is not None: hs.append(b.conv_in.register_forward_hook(keep("up%d.conv_in" % i, True)))
            if b.upsamplers is not None:
                u = b.upsamplers[0]; hs.append(u.register_forward_hook(keep("up%d.upsample" % i, True)))
                if u.time_conv is not None: hs.append(u.time_conv.register_forward_hook(keep("up%d.time_conv" % i, True)))
            for k, r in enumerate(b.resnets): hs.append(r.register_forward_hook(keep("up%d.res%d" % (i, k), True)))
    return hs

# production path: bf16 on the GPU
hs = add_hooks(dec, "g", dumps); t0 = time.time()
with torch.inference_mode(): pix = vae.decode(lat, latent_format="magi2")
print("GPU bf16 decode %.1f s -> pixels %s %s" % (time.time() - t0, tuple(pix.shape), pix.dtype), flush=True); dumps["g.pixels"] = pix.float().cpu().clone()
for h in hs: h.remove()
with torch.inference_mode(): raw = dec.decode(z.to(vae.vae_dtype).to(vae.device))
dumps["g.decoded"] = raw.float().cpu().clone()

# ideal arithmetic: fp32 weights, fp32 on the CPU, same (bf16-rounded) input
cpu = turbo_vae.TurboVAEDecoder(**turbo_vae.decoder_config(sd)); missing = cpu.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False); print("fp32 model:", missing, flush=True)
cpu = cpu.float().eval(); hs = add_hooks(cpu, "f", dumps); t0 = time.time()
with torch.inference_mode(): rawf = cpu.decode(z.float().cpu())
print("CPU fp32 decode %.1f s" % (time.time() - t0), flush=True); dumps["f.decoded"] = rawf.float().clone()
d = (dumps["g.decoded"] - dumps["f.decoded"]); print("bf16 GPU vs fp32 CPU, decoded [-1,1]: rel %.4f%%, max abs %.4f, mean abs %.5f" % (100 * d.norm().item() / dumps["f.decoded"].norm().item(), d.abs().max().item(), d.abs().mean().item()))
u8 = lambda r: ((r.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).float()
du = u8(dumps["g.decoded"]) - u8(dumps["f.decoded"]); print("  as 8-bit pixels: mean abs diff %.3f levels, max %d, differing %.1f%%" % (du.abs().mean().item(), int(du.abs().max().item()), 100 * (du != 0).float().mean().item()))
save_file({k: v.contiguous() for k, v in dumps.items()}, out_path); print("saved", out_path, len(dumps), "tensors", "%.0f MB" % (sum(v.numel() for v in dumps.values()) * 4 / 1e6))
