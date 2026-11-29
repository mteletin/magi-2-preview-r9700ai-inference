# Golden oracle for the MAGI-2 audio decode: the fork's Stable Audio Open VAE decoder (fp32) on a real audio latent, then the
# pipeline's time stretch (scipy.signal.resample from the 51.2 kHz layout to 44.1 kHz).
#   c.*  decoder in fp32 on the CPU, every top-level layer's output   g.*  the production call (vae.decode(..., latent_format="magi2"), GPU)
#   w.*  the effective (weight-normalised) weights torch uses, for a few layers, to check our own weight normalisation
# usage: oracle_audio_decode.py <latents.safetensors> <stable-audio-open-1.0.safetensors> <out.safetensors>   env ORACLE_FRAMES (default all)
import os, sys, time
sys.path.insert(0, "/src/fork")
import numpy as np, torch, scipy.signal
from comfy.cli_args import args
args.cpu = False
import comfy.sd, comfy.model_management as mm
from comfy.ldm.magi2 import latents as magi2_latents
from safetensors.torch import load_file, save_file
lat = load_file(sys.argv[1])["audio"].float(); n = int(os.environ.get("ORACLE_FRAMES", "0")); lat = lat[:, :, :n] if n else lat
vae = comfy.sd.load_checkpoint_guess_config(sys.argv[2], output_vae=True, output_clip=False)[2]
print("latent", tuple(lat.shape), "vae dtype", vae.vae_dtype, "device", vae.device, type(vae.first_stage_model).__name__, flush=True)
dumps = {"in.latent": lat}
t0 = time.time()
with torch.no_grad(): wav = vae.decode(lat, latent_format="magi2")   # [B, samples, channels] at 44.1 kHz
print("production decode %.1f s -> %s %s" % (time.time() - t0, tuple(wav.shape), wav.dtype), flush=True); dumps["g.wave44"] = wav.float().cpu().clone()
v32 = vae.float32_copy()
with torch.no_grad(): raw = v32.decode(lat)   # [B, samples, channels] in the 51.2 kHz layout
dumps["g.wave51"] = raw.float().cpu().clone()
# fp32 on the CPU with hooks
dec = v32.first_stage_model.decoder.float().cpu()
def keep(name):
    def f(mod, inp, out): dumps[name] = out.detach().float().clone()
    return f
hs = [l.register_forward_hook(keep("c.layer%d" % i)) for i, l in enumerate(dec.layers)]
blk = dec.layers[1].layers; hs += [blk[0].register_forward_hook(keep("c.b1.snake")), blk[1].register_forward_hook(keep("c.b1.up")), blk[2].register_forward_hook(keep("c.b1.res0")), blk[3].register_forward_hook(keep("c.b1.res1"))]
t0 = time.time()
with torch.no_grad(): out = dec(lat.cpu())
print("CPU fp32 decoder %.1f s -> %s" % (time.time() - t0, tuple(out.shape)), flush=True); dumps["c.wave51"] = out.movedim(1, -1).contiguous()
st = [scipy.signal.resample(item.numpy(), int(item.shape[0] * magi2_latents.AUDIO_TIME_STRETCH)) for item in dumps["c.wave51"]]; dumps["c.wave44"] = torch.from_numpy(np.stack(st)).float()
for name, mod in (("w.layer0", dec.layers[0]), ("w.b1.up", blk[1]), ("w.b1.res0.conv7", blk[2].layers[1]), ("w.layer7", dec.layers[7])): dumps[name] = mod.weight.detach().float().clone()
d = dumps["g.wave51"] - dumps["c.wave51"]; print("GPU fp32 vs CPU fp32 (51.2 kHz layout): rel %.3e, max abs %.2e; wave rms %.4f peak %.3f" % (d.norm().item() / dumps["c.wave51"].norm().item(), d.abs().max().item(), dumps["c.wave51"].pow(2).mean().sqrt().item(), dumps["c.wave51"].abs().max().item()))
d = dumps["g.wave44"] - dumps["c.wave44"]; print("production 44.1 kHz vs CPU chain: rel %.3e, max abs %.2e" % (d.norm().item() / dumps["c.wave44"].norm().item(), d.abs().max().item()))
save_file({k: v.contiguous() for k, v in dumps.items()}, sys.argv[3]); print("saved", sys.argv[3], len(dumps), "tensors", "%.0f MB" % (sum(v.numel() for v in dumps.values()) * 4 / 1e6))
