# Fraction of Frobenius energy in the top-r singular directions: quantisation residual vs the weight itself.
# White noise of shape NxK puts ~r/min(N,K) of its energy in the top r directions (a bit more, Marchenko-Pastur).
import glob, os, numpy as np
for f in sorted(glob.glob("/r/*.f32")):
    tag = os.path.basename(f)[:-4]; N, K = map(int, tag.split("_")[-1].split("x"))
    a = np.fromfile(f, dtype=np.float32).reshape(N, K).astype(np.float64)
    s = np.linalg.svd(a, compute_uv=False); e = s**2 / (s**2).sum(); c = np.cumsum(e); m = min(N, K)
    g = np.linalg.svd(np.random.default_rng(0).standard_normal((N, K)), compute_uv=False)**2; cg = np.cumsum(g / g.sum())
    print(f"{tag:28s} top8 {c[7]*100:5.1f}%  top16 {c[15]*100:5.1f}%  top32 {c[31]*100:5.1f}%  top64 {c[63]*100:5.1f}%   | white-noise ref: top16 {cg[15]*100:5.1f}% top32 {cg[31]*100:5.1f}%")
