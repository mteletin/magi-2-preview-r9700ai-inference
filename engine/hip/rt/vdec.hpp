// MAGI-2 turbo video decoder on 1-4 GPUs: latent -> 8-bit RGB frames.
// The decoder works on temporal chunks of 7 latent frames (+1 context frame on each side) that are independent of each other
// (mref/turbo_vae.hpp has the semantics), so the cards simply take consecutive chunks: no data moves between cards.
// Per card: all weights resident in kernel layout (bf16, about 0.25 GB); a chunk's tensors are allocated and freed as the network
// advances (peak at 1080p: three 128-channel tensors of 36 frames at 544x960 = 14.4 GB).
// Residual block as executed: a = act(norm(x)); h = conv1(a); h = act(norm(h)) in place; out = conv2(h) + x written over x
// (or over the shortcut convolution's output). Arithmetic: see hip/vdec/vdec_k.hpp.
#pragma once
#include "engine4.hpp"
#include "../vdec/vdec_k.hpp"
#include "mref/turbo_vae.hpp"
#include <functional>
#include <memory>
namespace vdec {
using m2::VF; using m2::dalloc; using m2::down; using m2::now_ms; using m2::par_for;
struct DT { __bf16* p = nullptr; long F = 0, H = 0, W = 0, C = 0; long vox() const { return F * H * W; } size_t n() const { return (size_t)vox() * C; } };
struct DConv { int Cout = 0, Cin = 0, kt = 1, ky = 1, kx = 1, cfg = 0; __bf16* w = nullptr; float* b = nullptr; };   // cfg: 0 = BN 256, 1 = BN 128, 2 = BN 64, 3 = BN 16
struct DRes { DConv c1, c2, sc; bool has_sc = false, after_up = false; };
struct DUp { bool has_in = false, has_up = false, temporal = false; DRes cin; DConv tconv, sconv; std::vector<DRes> res; };
inline int cfg_of(int cout) { return cout >= 256 ? 0 : cout == 128 ? 1 : cout == 64 ? 2 : 3; }
inline int bn_of(int cfg) { return cfg == 0 ? 256 : cfg == 1 ? 128 : cfg == 2 ? 64 : 16; }
// host: fp32 [Cout][Cin][taps] -> bf16 kernel layout [ceil(Cout / BN)][unit][BN][64]
inline std::vector<__bf16> tile_conv(const mref::tvae::Conv& c, int cout_pad, int BN) { const long ncb = (c.Cin + 63) / 64, units = (long)c.kt * c.ky * ncb * c.kx, nb = (cout_pad + BN - 1) / BN; std::vector<__bf16> o((size_t)nb * units * BN * 64, (__bf16)0.0f);
  par_for(c.Cout, [&](long n) { for (int dt = 0; dt < c.kt; ++dt) for (int dy = 0; dy < c.ky; ++dy) for (int dx = 0; dx < c.kx; ++dx) for (long ci = 0; ci < c.Cin; ++ci) { const long u = ((long)(dt * c.ky + dy) * ncb + ci / 64) * c.kx + dx;
      o[(((size_t)(n / BN) * units + u) * BN + n % BN) * 64 + ci % 64] = (__bf16)c.w[(size_t)n * (c.kt * c.ky * c.kx * c.Cin) + (size_t)((dt * c.ky + dy) * c.kx + dx) * c.Cin + ci]; } }); return o; }

struct Card { int dev = 0; DConv conv_in, conv_out; std::vector<DRes> mid; std::vector<DUp> up; size_t resident = 0, live = 0, peak = 0; std::vector<void*> res_allocs;
  bool timing = false; std::map<std::string, double> tm; std::vector<std::string> tm_order; std::function<void(const std::string&, const DT&)> tap;
  template <class F> void st(const char* nm, F f) { if (!timing) { f(); return; } CHECK(hipDeviceSynchronize()); const double t0 = now_ms(); f(); CHECK(hipDeviceSynchronize()); if (!tm.count(nm)) tm_order.push_back(nm); tm[nm] += now_ms() - t0; }
  DConv put(const mref::tvae::Conv& c) { DConv d; d.Cout = (int)((c.Cout + 15) / 16 * 16); d.Cin = (int)c.Cin; d.kt = c.kt; d.ky = c.ky; d.kx = c.kx; d.cfg = cfg_of(d.Cout); const std::vector<__bf16> t = tile_conv(c, d.Cout, bn_of(d.cfg)); VF b(d.Cout, 0.0f); std::copy(c.b.begin(), c.b.end(), b.begin());
    d.w = m2::dup(t); d.b = m2::dup(b); res_allocs.push_back(d.w); res_allocs.push_back(d.b); resident += t.size() * 2 + b.size() * 4; return d; }
  void free_resident() { CHECK(hipDeviceSynchronize()); for (void* p : res_allocs) CHECK(hipFree(p)); res_allocs.clear(); resident = 0; }
  DT alloc(long F, long H, long W, long C) { DT t; t.F = F; t.H = H; t.W = W; t.C = C; t.p = dalloc<__bf16>(t.n() + 64); live += t.n() * 2; peak = std::max(peak, live); return t; }
  void release(DT& t) { if (!t.p) return; CHECK(hipDeviceSynchronize()); CHECK(hipFree(t.p)); live -= t.n() * 2; t.p = nullptr; }
  void conv(const DConv& c, const DT& x, DT& y, const __bf16* res, bool upm, bool ti, int drop) { vd::CArgs a{x.p, c.w, c.b, y.p, res, (int)x.F, (int)x.H, (int)x.W, (int)x.C, (int)x.F, (int)(upm ? 2 * x.H : x.H), (int)(upm ? 2 * x.W : x.W), c.Cout, c.kt, c.ky, c.kx, upm ? 1 : 0, ti ? 1 : 0, drop};
    const char* nm = c.Cout >= 512 ? "conv -> 512+" : c.Cout == 256 ? "conv -> 256" : c.Cout == 128 ? "conv -> 128" : c.Cout == 64 ? "conv -> 64" : "conv -> 12";
    st(nm, [&] { switch (c.cfg) { case 0: vd::launch_conv<4, 4, 2, 4>(a); break; case 1: vd::launch_conv<4, 4, 4, 2>(a); break; case 2: vd::launch_conv<2, 4, 8, 1>(a); break; default: vd::launch_conv<2, 1, 8, 1>(a); } }); }
  void norm_act(const DT& x, DT& y, float eps, int act) { st("norm + activation", [&] { const long waves = (x.vox() + (32 / std::min<long>(32, x.C / 8)) - 1) / (32 / std::min<long>(32, x.C / 8)); vd::norm_act<<<(unsigned)((waves + 7) / 8), 256>>>(x.p, y.p, x.vox(), (int)x.C, eps, act); }); }
  // x is consumed; the result may reuse its memory
  DT resblock(const DRes& r, DT x) { const int act1 = r.after_up ? 2 : 1; DT a, h, out;
    if (r.has_sc) { DT n = alloc(x.F, x.H, x.W, x.C); norm_act(x, n, 1e-6f, 0); out = alloc(x.F, x.H, x.W, r.sc.Cout); conv(r.sc, n, out, nullptr, false, false, 0); release(n);
      a = alloc(x.F, x.H, x.W, x.C); norm_act(x, a, 1e-8f, act1); release(x); h = alloc(a.F, a.H, a.W, r.c1.Cout); conv(r.c1, a, h, nullptr, false, false, 0); release(a); }
    else { a = alloc(x.F, x.H, x.W, x.C); norm_act(x, a, 1e-8f, act1); h = alloc(x.F, x.H, x.W, r.c1.Cout); conv(r.c1, a, h, nullptr, false, false, 0); release(a); out = x; }
    norm_act(h, h, 1e-8f, 1); conv(r.c2, h, out, out.p, false, false, 0); release(h); return out; }
  DT upsample(const DUp& u, DT x, bool first) { DT t = x;
    if (u.temporal) { const int drop = first ? 1 : 0; t = alloc(2 * x.F - drop, x.H, x.W, x.C); conv(u.tconv, x, t, nullptr, false, true, drop); release(x); }
    DT y = alloc(t.F, 2 * t.H, 2 * t.W, t.C); conv(u.sconv, t, y, nullptr, true, false, 0); release(t); return y; }
  void emit(const std::string& n, const DT& t) { if (tap) { CHECK(hipDeviceSynchronize()); tap(n, t); } }
  // z [F][h][w][48] fp32 values (already bf16-representable) -> rgb [F'][16h][16w][3]; returns F'
  long decode_chunk(const float* z, long F, long h, long w, bool first, std::vector<unsigned char>& rgb) { live = 0; DT x = alloc(F, h, w, mref::tvae::ZC);
    { std::vector<__bf16> zb((size_t)F * h * w * mref::tvae::ZC); par_for(F, [&](long f) { const size_t n = (size_t)h * w * mref::tvae::ZC; for (size_t i = f * n; i < (f + 1) * n; ++i) zb[i] = (__bf16)z[i]; }); CHECK(hipMemcpy(x.p, zb.data(), zb.size() * 2, hipMemcpyHostToDevice)); }
    DT y = alloc(F, h, w, conv_in.Cout); conv(conv_in, x, y, nullptr, false, false, 0); release(x); x = y; emit("conv_in", x);
    for (size_t i = 0; i < mid.size(); ++i) { x = resblock(mid[i], x); emit("mid.res" + std::to_string(i), x); } emit("mid", x);
    for (size_t b = 0; b < up.size(); ++b) { const DUp& u = up[b]; const std::string p = "up" + std::to_string(b);
      if (u.has_in) { x = resblock(u.cin, x); emit(p + ".conv_in", x); } if (u.has_up) { x = upsample(u, x, first); emit(p + ".upsample", x); }
      for (size_t i = 0; i < u.res.size(); ++i) { x = resblock(u.res[i], x); emit(p + ".res" + std::to_string(i), x); } emit(p, x); }
    norm_act(x, x, 1e-8f, 1); y = alloc(x.F, x.H, x.W, conv_out.Cout); conv(conv_out, x, y, nullptr, false, false, 0); release(x); emit("conv_out", y);
    const long Fo = y.F, Ho = 2 * y.H, Wo = 2 * y.W; const size_t nb = (size_t)Fo * Ho * Wo * 3; unsigned char* d = dalloc<unsigned char>(nb);
    st("unpatchify + 8-bit", [&] { vd::to_rgb8<<<(unsigned)((y.vox() * 4 + 255) / 256), 256>>>(y.p, d, (int)y.F, (int)y.H, (int)y.W); });
    rgb.resize(nb); CHECK(hipMemcpy(rgb.data(), d, nb, hipMemcpyDeviceToHost)); CHECK(hipFree(d)); release(y); return Fo; }
};

struct Decoder { std::vector<std::unique_ptr<Card>> cards; double t_last = 0;
  explicit Decoder(const std::vector<int>& devs) { for (int d : devs) { cards.push_back(std::make_unique<Card>()); cards.back()->dev = d; } }
  ~Decoder() { for (auto& k : cards) if (hipSetDevice(k->dev) == hipSuccess) k->free_resident(); }
  void build(mref::Checkpoint& ck) { mref::tvae::Decoder M(ck, false);   // fp32 weights; the device layout rounds them to bf16 (as the fork casts them)
    for (auto& kp : cards) { Card& k = *kp; CHECK(hipSetDevice(k.dev)); auto res = [&](const mref::tvae::Res& r) { DRes d; d.c1 = k.put(r.c1); d.c2 = k.put(r.c2); d.has_sc = r.has_sc; d.after_up = r.after_up; if (r.has_sc) d.sc = k.put(r.sc); return d; };
      k.conv_in = k.put(M.conv_in); k.conv_out = k.put(M.conv_out); for (auto& r : M.mid) k.mid.push_back(res(r));
      for (auto& u : M.up) { DUp d; d.has_in = u.has_in; d.has_up = u.has_up; d.temporal = u.up.temporal; if (u.has_in) d.cin = res(u.cin); if (u.has_up) { d.sconv = k.put(u.up.sconv); if (u.up.temporal) d.tconv = k.put(u.up.tconv); } for (auto& r : u.res) d.res.push_back(res(r)); k.up.push_back(std::move(d)); } } }
  // lat: model latent [48][F][h][w] (channel-major, normalised) -> rgb [F'][16h][16w][3]; returns F' = 4 (F - 1) + 1
  long decode(const float* lat, long F, long h, long w, std::vector<unsigned char>& rgb) { using namespace mref::tvae; const double t0 = now_ms();
    const Tens z0 = decoder_input(lat, F, h, w); long frames = F; const long pad = frames < FIRST ? FIRST - frames : ((STEP - (frames - FIRST) % STEP) % STEP); frames += pad;
    const size_t fsz = (size_t)h * w * ZC; VF z((size_t)frames * fsz); memcpy(z.data(), z0.v.data(), z0.v.size() * 4); for (long f = F; f < frames; ++f) memcpy(&z[f * fsz], &z0.v[(F - 1) * fsz], fsz * 4);
    struct Ch { long a, b, cut0, cut1, out0; bool first; }; std::vector<Ch> ch; long o = 0;
    if (frames == FIRST) ch.push_back({0, frames, 0, 0, 0, true});
    else { ch.push_back({0, FIRST + 1, 0, TCOMP, 0, true}); o = (FIRST + 1) * TCOMP - 3 - TCOMP;
      for (long s = FIRST; s < frames; s += STEP) { const bool last = s + STEP == frames; ch.push_back({s - 1, s + STEP + (last ? 0 : 1), TCOMP, last ? 0 : TCOMP, o, false}); o += STEP * TCOMP; } }
    const long outF = (F - 1) * TCOMP + 1, Ho = h * SCOMP, Wo = w * SCOMP; const size_t psz = (size_t)Ho * Wo * 3; rgb.assign((size_t)outF * psz, 0);
    const int R = (int)cards.size(), n = (int)ch.size(); std::vector<int> first(R + 1, 0); for (int r = 0; r < R; ++r) first[r + 1] = first[r] + n / R + (r >= R - n % R ? 1 : 0);   // the spare chunks go to the last cards
    std::vector<std::thread> th; for (int r = 0; r < R; ++r) th.emplace_back([&, r] { Card& k = *cards[r]; CHECK(hipSetDevice(k.dev)); std::vector<unsigned char> part;
        for (int i = first[r]; i < first[r + 1]; ++i) { const Ch& c = ch[i]; const long nf = k.decode_chunk(&z[c.a * fsz], c.b - c.a, h, w, c.first, part);
          const long keep = std::min(nf - c.cut0 - c.cut1, outF - c.out0); if (keep > 0) memcpy(&rgb[c.out0 * psz], &part[c.cut0 * psz], (size_t)keep * psz); } });
    for (auto& t : th) t.join(); t_last = (now_ms() - t0) / 1e3; return outF; }
};
}  // namespace vdec
