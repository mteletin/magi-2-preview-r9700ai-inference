// MAGI-2 turbo video decoder (TurboVAED: SandAI's distilled Wan 2.2 decoder), CPU reference.
// Semantics from the fork comfy/ldm/magi2/turbo_vae.py @ b7e50fb and the checkpoint vae/magi2_turbo_vae.safetensors (80 fp32 tensors):
//   conv_in 48->512 | mid: 3 residual blocks at 512 | up0: [time x2, space x2] + 3 blocks at 512 | up1: block 512->256,
//   [time x2, space x2], 2 blocks at 256 | up2: block 256->128, [space x2], 2 blocks at 128 | up3: block 128->64, 2 blocks at 64 |
//   RMS + SiLU, conv_out 64->12, unpatchify 2x2 -> 3 channels. Space x16, time x4.
//   - every convolution is 3x3x3 (1x1x1 shortcuts, 3x1x1 time convolutions, 3x3 after the nearest upsampling), zero padding in
//     space, EDGE-FRAME REPETITION in time (so a chunk is self-contained)
//   - residual block: RMS over channels (eps 1e-8) -> SiLU (ReLU when the block follows an upsampling) -> conv1 -> RMS -> SiLU ->
//     conv2, plus the input (through RMS with eps 1e-6 and a 1x1x1 convolution when the channel count changes)
//   - time doubling: a 3x1x1 convolution to 2C channels, whose two halves become frames 2f and 2f + 1; the first chunk drops
//     its first frame after each doubling
//   - a clip is decoded in chunks of 7 latent frames with one latent frame of context on each side (the first chunk has 7 + 1
//     context on the right); the 4 output frames of each context frame are cut. Chunks are independent of each other.
// Tensors are channel-last [F][H][W][C]. Modes: fp32 (the checkpoint's arithmetic) or bf16 = what the fork runs in production
// (weights rounded to bf16, every operation's result rounded to bf16), which is also what the GPU decoder does.
#pragma once
#include <omp.h>
#include <cmath>
#include <functional>
#include <string>
#include <vector>
#include "magi2.hpp"
#include "sgemm_avx2.hpp"

namespace mref::tvae {
using magi2::bf16_round;
constexpr int ZC = 48, FIRST = 7, STEP = 7, TCOMP = 4, SCOMP = 16;
// Wan 2.2 latent statistics (the fork's latent_formats.Wan22; dumped by oracle/oracle_turbo_decode.py as "mean" / "std")
inline const float kMean[ZC] = {-0.2289f, -0.00520000001f, -0.132300004f, -0.233899996f, -0.279900014f, 0.0174000002f, 0.183799997f, 0.155699998f, -0.1382f, 0.0542000011f, 0.281300008f, 0.0891000032f, 0.157000005f, -0.00980000012f, 0.0375000015f, -0.182500005f, -0.224600002f, -0.120700002f, -0.0697999969f, 0.510900021f, 0.266499996f, -0.210800007f, -0.215800002f, 0.250200003f, -0.205500007f, -0.0322000012f, 0.1109f, 0.1567f, -0.0728999972f, 0.0899000019f, -0.279900014f, -0.123000003f, -0.0313000008f, -0.164900005f, 0.0116999997f, 0.072300002f, -0.283899993f, -0.208299994f, -0.0520000011f, 0.374799997f, 0.0152000003f, 0.195700005f, 0.143299997f, -0.294400007f, 0.357300013f, -0.0548f, -0.168099999f, -0.0666999966f};
inline const float kStd[ZC] = {0.476500005f, 1.03639996f, 0.451400012f, 1.16770005f, 0.531300008f, 0.499000013f, 0.48179999f, 0.501299977f, 0.815800011f, 1.03439999f, 0.589399993f, 1.09010005f, 0.688499987f, 0.61650002f, 0.845399976f, 0.497799993f, 0.575900018f, 0.352299988f, 0.713500023f, 0.680400014f, 0.583299994f, 1.41460001f, 0.898599982f, 0.565900028f, 0.706900001f, 0.533800006f, 0.488900006f, 0.491699994f, 0.406899989f, 0.499900013f, 0.686600029f, 0.409299999f, 0.570900023f, 0.60650003f, 0.641499996f, 0.494399995f, 0.572600007f, 1.20420003f, 0.545799971f, 1.68869996f, 0.397100002f, 1.05999994f, 0.394300014f, 0.55369997f, 0.544399977f, 0.408899993f, 0.746800005f, 0.774399996f};

struct Tens { long F = 0, H = 0, W = 0, C = 0; std::vector<float> v; Tens() {} Tens(long f, long h, long w, long c) : F(f), H(h), W(w), C(c), v((size_t)f * h * w * c) {}
  float* at(long f, long y, long x) { return v.data() + ((f * H + y) * W + x) * C; } const float* at(long f, long y, long x) const { return v.data() + ((f * H + y) * W + x) * C; } long vox() const { return F * H * W; } };
inline void round_bf(Tens& t) {
#pragma omp parallel for schedule(static)
  for (long i = 0; i < (long)t.v.size(); ++i) t.v[i] = bf16_round(t.v[i]); }

// weights [Cout][K], K = ((dt * ky + dy) * kx + dx) * Cin + c
struct Conv { long Cout = 0, Cin = 0; int kt = 1, ky = 1, kx = 1; std::vector<float> w, b; PackedB P; };
inline Conv load_conv(magi2::Weights& W, const std::string& name, bool bf) { auto& t = W.ck.get(name + ".weight"); if (t.dtype != "F32") throw std::runtime_error("conv dtype " + name); Conv c; c.Cout = t.shape[0]; c.Cin = t.shape[1];
  if (t.shape.size() == 5) { c.kt = (int)t.shape[2]; c.ky = (int)t.shape[3]; c.kx = (int)t.shape[4]; } else { c.ky = (int)t.shape[2]; c.kx = (int)t.shape[3]; }
  const long taps = (long)c.kt * c.ky * c.kx, K = taps * c.Cin; const float* src = (const float*)t.data; c.w.resize((size_t)c.Cout * K);
  for (long n = 0; n < c.Cout; ++n) for (long ci = 0; ci < c.Cin; ++ci) for (long tp = 0; tp < taps; ++tp) { const float v = src[(n * c.Cin + ci) * taps + tp]; c.w[n * K + tp * c.Cin + ci] = bf ? bf16_round(v) : v; }
  c.b = W.f32(name + ".bias"); if (bf) for (auto& v : c.b) v = bf16_round(v); c.P = pack_b(c.w.data(), c.Cout, K); return c; }

// y = conv(x) + bias. Zero padding in space, edge repetition in time.
inline Tens conv(const Conv& c, const Tens& x, bool bf) { if (x.C != c.Cin) throw std::runtime_error("conv: channels"); Tens y(x.F, x.H, x.W, c.Cout); const long K = (long)c.kt * c.ky * c.kx * c.Cin; const int pt = c.kt / 2, py = c.ky / 2, px = c.kx / 2;
#pragma omp parallel
  { std::vector<float> A((size_t)x.W * K), abuf;
#pragma omp for collapse(2) schedule(dynamic, 1)
    for (long f = 0; f < x.F; ++f) for (long yy = 0; yy < x.H; ++yy) {
      for (long xx = 0; xx < x.W; ++xx) { float* a = A.data() + xx * K;
        for (int dt = -pt; dt <= pt; ++dt) for (int dy = -py; dy <= py; ++dy) for (int dx = -px; dx <= px; ++dx, a += c.Cin) { const long sf = std::min(x.F - 1, std::max(0L, f + dt)), sy = yy + dy, sx = xx + dx;
          if (sy < 0 || sy >= x.H || sx < 0 || sx >= x.W) memset(a, 0, c.Cin * sizeof(float)); else memcpy(a, x.at(sf, sy, sx), c.Cin * sizeof(float)); } }
      float* o = y.at(f, yy, 0); sgemm_packed_st(A.data(), K, x.W, c.P, o, c.Cout, false, abuf);
      for (long xx = 0; xx < x.W; ++xx) for (long n = 0; n < c.Cout; ++n) { const float v = o[xx * c.Cout + n] + c.b[n]; o[xx * c.Cout + n] = bf ? bf16_round(v) : v; } } }
  return y; }
// x * rsqrt(mean_c(x^2) + eps), then the activation: 0 none, 1 SiLU, 2 ReLU. In bf16 mode both results are rounded, as torch does.
inline Tens norm_act(const Tens& x, float eps, int act, bool bf) { Tens y(x.F, x.H, x.W, x.C);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < x.vox(); ++i) { const float* a = x.v.data() + i * x.C; float* o = y.v.data() + i * x.C; float ss = 0; for (long c = 0; c < x.C; ++c) ss += a[c] * a[c]; const float s = 1.0f / std::sqrt(ss / (float)x.C + eps);
    for (long c = 0; c < x.C; ++c) { float v = a[c] * s; if (bf) v = bf16_round(v); if (act == 1) v = v / (1.0f + std::exp(-v)); else if (act == 2) v = std::max(v, 0.0f); o[c] = bf ? bf16_round(v) : v; } }
  return y; }
struct Res { Conv c1, c2, sc; bool has_sc = false, after_up = false; };
struct UpS { Conv tconv, sconv; bool temporal = false; };
struct UpB { bool has_in = false, has_up = false; Res cin; UpS up; std::vector<Res> res; };

struct Decoder { bool bf; Conv conv_in, conv_out; std::vector<Res> mid; std::vector<UpB> up;
  std::function<void(int chunk, const std::string& name, const Tens&)> tap;   // optional: every stage's output
  int chunk = -1;
  Decoder(Checkpoint& ck, bool bf16) : bf(bf16) { magi2::Weights W(ck); auto res = [&](const std::string& p, bool au) { Res r; r.c1 = load_conv(W, p + ".conv1.conv", bf); r.c2 = load_conv(W, p + ".conv2.conv", bf); r.after_up = au;
      if (ck.has(p + ".conv_shortcut.conv.weight")) { r.sc = load_conv(W, p + ".conv_shortcut.conv", bf); r.has_sc = true; } return r; };
    conv_in = load_conv(W, "decoder.conv_in.conv", bf); conv_out = load_conv(W, "decoder.conv_out.conv", bf);
    for (int i = 0; ck.has("decoder.mid_block.resnets." + std::to_string(i) + ".conv1.conv.weight"); ++i) mid.push_back(res("decoder.mid_block.resnets." + std::to_string(i), false));
    for (int b = 0; ck.has("decoder.up_blocks." + std::to_string(b) + ".resnets.0.conv1.conv.weight"); ++b) { const std::string p = "decoder.up_blocks." + std::to_string(b); UpB u;
      u.has_up = ck.has(p + ".upsamplers.0.resample.1.weight"); if (ck.has(p + ".conv_in.conv1.conv.weight")) { u.cin = res(p + ".conv_in", false); u.has_in = true; }
      if (u.has_up) { u.up.sconv = load_conv(W, p + ".upsamplers.0.resample.1", bf); u.up.temporal = ck.has(p + ".upsamplers.0.time_conv.conv.weight"); if (u.up.temporal) u.up.tconv = load_conv(W, p + ".upsamplers.0.time_conv.conv", bf); }
      for (int i = 0; ck.has(p + ".resnets." + std::to_string(i) + ".conv1.conv.weight"); ++i) u.res.push_back(res(p + ".resnets." + std::to_string(i), u.has_up)); up.push_back(std::move(u)); } }
  void emit(const std::string& n, const Tens& t) { if (tap) tap(chunk, n, t); }
  Tens resblock(const Res& r, const Tens& x, const std::string& name) { Tens h = conv(r.c1, norm_act(x, 1e-8f, r.after_up ? 2 : 1, bf), bf); if (!name.empty()) emit(name + ".conv1", h); h = conv(r.c2, norm_act(h, 1e-8f, 1, bf), bf);
    if (r.has_sc) { const Tens s = conv(r.sc, norm_act(x, 1e-6f, 0, bf), bf); for (size_t i = 0; i < h.v.size(); ++i) { const float v = h.v[i] + s.v[i]; h.v[i] = bf ? bf16_round(v) : v; } }
    else for (size_t i = 0; i < h.v.size(); ++i) { const float v = h.v[i] + x.v[i]; h.v[i] = bf ? bf16_round(v) : v; }
    return h; }
  Tens upsample(const UpS& u, const Tens& x, bool first, const std::string& name) { Tens t;
    if (u.temporal) { const Tens y = conv(u.tconv, x, bf); emit(name + ".time_conv", y); const long C = x.C, drop = first ? 1 : 0; t = Tens(2 * x.F - drop, x.H, x.W, C);
      for (long f = 0; f < x.F; ++f) for (int s = 0; s < 2; ++s) { const long of = 2 * f + s - drop; if (of < 0) continue; for (long i = 0; i < x.H * x.W; ++i) memcpy(t.v.data() + (of * x.H * x.W + i) * C, y.v.data() + (f * x.H * x.W + i) * 2 * C + s * C, C * sizeof(float)); } }
    else t = x;
    Tens n(t.F, 2 * t.H, 2 * t.W, t.C); for (long f = 0; f < n.F; ++f) for (long yy = 0; yy < n.H; ++yy) for (long xx = 0; xx < n.W; ++xx) memcpy(n.at(f, yy, xx), t.at(f, yy / 2, xx / 2), t.C * sizeof(float));
    return conv(u.sconv, n, bf); }
  // one chunk: z [F][h][w][48] in the VAE basis -> [F'][16h][16w][3] in [-1, 1]
  Tens decode_chunk(const Tens& z, bool first) { ++chunk; Tens x = conv(conv_in, z, bf); emit("conv_in", x);
    for (size_t i = 0; i < mid.size(); ++i) { x = resblock(mid[i], x, i == 0 ? "mid.res0" : ""); emit("mid.res" + std::to_string(i), x); } emit("mid", x);
    for (size_t b = 0; b < up.size(); ++b) { const UpB& u = up[b]; const std::string p = "up" + std::to_string(b);
      if (u.has_in) { x = resblock(u.cin, x, ""); emit(p + ".conv_in", x); } if (u.has_up) { x = upsample(u.up, x, first, p); emit(p + ".upsample", x); }
      for (size_t i = 0; i < u.res.size(); ++i) { x = resblock(u.res[i], x, ""); emit(p + ".res" + std::to_string(i), x); } emit(p, x); }
    const Tens y = conv(conv_out, norm_act(x, 1e-8f, 1, bf), bf); emit("conv_out", y);
    Tens o(y.F, 2 * y.H, 2 * y.W, 3);   // channel n = c * 4 + a * 2 + b goes to pixel (2h + b, 2w + a)
    for (long f = 0; f < y.F; ++f) for (long h = 0; h < y.H; ++h) for (long w = 0; w < y.W; ++w) { const float* s = y.at(f, h, w); for (int c = 0; c < 3; ++c) for (int a = 0; a < 2; ++a) for (int b2 = 0; b2 < 2; ++b2) o.at(f, 2 * h + b2, 2 * w + a)[c] = s[c * 4 + a * 2 + b2]; }
    return o; }
  // whole clip
  Tens decode(const Tens& zin) { chunk = -1; Tens z = zin; long frames = z.F; const long pad = frames < FIRST ? FIRST - frames : ((STEP - (frames - FIRST) % STEP) % STEP);
    if (pad) { Tens p(frames + pad, z.H, z.W, z.C); memcpy(p.v.data(), z.v.data(), z.v.size() * sizeof(float)); for (long f = frames; f < frames + pad; ++f) memcpy(p.at(f, 0, 0), z.at(frames - 1, 0, 0), (size_t)z.H * z.W * z.C * sizeof(float)); z = std::move(p); frames += pad; }
    auto sub = [&](long a, long b) { Tens s(b - a, z.H, z.W, z.C); memcpy(s.v.data(), z.at(a, 0, 0), s.v.size() * sizeof(float)); return s; };
    std::vector<Tens> parts; long total = 0;
    auto keep = [&](const Tens& t, long cut0, long cut1) { Tens s(t.F - cut0 - cut1, t.H, t.W, t.C); memcpy(s.v.data(), t.at(cut0, 0, 0), s.v.size() * sizeof(float)); total += s.F; parts.push_back(std::move(s)); };
    if (frames == FIRST) keep(decode_chunk(z, true), 0, 0);
    else { keep(decode_chunk(sub(0, FIRST + 1), true), 0, TCOMP);
      for (long st = FIRST; st < frames; st += STEP) { const bool last = st + STEP == frames; keep(decode_chunk(sub(st - 1, st + STEP + (last ? 0 : 1)), false), TCOMP, last ? 0 : TCOMP); } }
    const long outF = total - pad * TCOMP; Tens o(outF, parts[0].H, parts[0].W, 3); long f0 = 0; for (auto& p : parts) { const long n = std::min(p.F, outF - f0); if (n > 0) memcpy(o.at(f0, 0, 0), p.v.data(), (size_t)n * p.H * p.W * 3 * sizeof(float)); f0 += p.F; }
    return o; } };

// model latent [48][F][h][w] (channel-major, normalised) -> decoder input [F][h][w][48]: rounded to bf16, divided by (1 / std) plus
// mean in fp32, rounded again (the fork's latent_formats.Magi2.denormalize with the VAE dtype bf16)
inline Tens decoder_input(const float* lat, long F, long H, long W) { Tens z(F, H, W, ZC); const long n = F * H * W;
  for (int c = 0; c < ZC; ++c) { const float inv = 1.0f / kStd[c]; for (long i = 0; i < n; ++i) z.v[i * ZC + c] = bf16_round(bf16_round(lat[(size_t)c * n + i]) / inv + kMean[c]); } return z; }
// [-1, 1] -> 8-bit, as the pipeline does: clamp((v + 1) / 2, 0, 1) * 255, truncated
inline uint8_t to_u8(float v) { float p = (v + 1.0f) / 2.0f; p = std::min(1.0f, std::max(0.0f, p)); return (uint8_t)(p * 255.0f); }
}  // namespace mref::tvae
