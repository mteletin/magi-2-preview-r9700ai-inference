"""Error-propagation math for MAGI-2 sampling (reasoning; inputs read from the fork's code).
Schedule: flow_unipc, shift 7, 100 steps (samplers.py:651, supported_models Magi2 shift=7.0).
Guidance: two forwards per step, out = u + s (c - u), s_video = 5, s_audio = 7 (nodes_lt Guider_LTXAVDualCFG).
"""
import numpy as np
def sched(steps, shift=7.0):
    s = np.linspace(np.float32(1 - 1/1000), 0.0, steps + 1)[:-1]; s = shift*s/(1+(shift-1)*s); return np.concatenate([s, [0.0]])
print("1) Accumulation over denoising steps (Euler view: x_next = x + dsigma * v):")
print("   final error = sum_i dsigma_i * e_i.  Systematic part b -> b * sum|dsigma| ; independent part r -> r * sqrt(sum dsigma^2)")
for n in (100, 50, 25, 16, 8):
    d = -np.diff(sched(n)); tot, rnd = d.sum(), np.sqrt((d**2).sum())
    print(f"   steps {n:3d}: sum|dsigma| = {tot:.3f}  sqrt(sum dsigma^2) = {rnd:.3f}  -> independent error attenuated {tot/rnd:5.1f}x relative to systematic")
d = -np.diff(sched(100)); print(f"   largest step dsigma = {d.max():.4f} (at sigma {sched(100)[np.argmax(d)]:.3f}), smallest {d.min():.5f}; first 10 steps cover sigma 0.999->{sched(100)[10]:.3f}")
print("\n2) CFG amplification of per-forward error e (rms sigma, correlation rho between cond and uncond errors):")
print("   e_guided = e_u + s (e_c - e_u);  rms = sigma * sqrt((1-s)^2 + s^2 - 2 s (s-1)... ) computed exactly below")
print("   rho:      " + "  ".join(f"{r:5.2f}" for r in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0)))
for s in (5.0, 7.0):
    row = []
    for rho in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0):
        var = (1-s)**2 + s**2 + 2*rho*s*(1-s)
        row.append(np.sqrt(var))
    print(f"   s = {s:.0f}:    " + "  ".join(f"{a:5.2f}" for a in row) + "   (x amplification of per-forward rms error)")
print("\n3) Layer stacking within one forward (residual stream, 40 layers): systematic aligned errors add ~linearly (x40),")
print("   independent ones in quadrature (x6.3); both weighted by each branch's share of the stream norm (unmeasured).")
