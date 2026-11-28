// Replay REAL MAGI-2 attention inputs (dumped by the CPU engine, mref::magi2 fast_attention) through the GPU kernels.
// Reference: fp32 attention on the fp32 Q/K/V. Kernels get bf16-rounded Q/K/V as they would in the engine.
// Reports, per dump file: attention statistics (sink mass, effective number of keys, mean-vector energy of Q and K, crest factors)
// and gate-weighted relative error by query modality (video / audio / text) for each kernel tier.
// usage: attn_replay <dump.bin> [more dumps...]
#include "attn_bf16_k.hpp"
#include "attn_q8_k.hpp"
#include "attn_q4_k.hpp"
#include <string>

constexpr int HD = 128;
__global__ void ref32(const float* q, const float* k, const float* v, const float* sink, float* out, float* psink, float* neff, int S, int H, float scale) {
  const int qi = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y; if (qi >= S) return;
  const long ts = (long)H * HD; float qq[HD]; for (int d = 0; d < HD; ++d) qq[d] = q[qi * ts + h * HD + d];
  float m = sink[h];
  for (int j = 0; j < S; ++j) { const float* kp = k + j * ts + h * HD; float s = 0; for (int d = 0; d < HD; ++d) s += qq[d] * kp[d]; m = fmaxf(m, s * scale); }
  float acc[HD] = {0}; double den = exp((double)sink[h] - m), ps = den * ((double)sink[h] - m);
  for (int j = 0; j < S; ++j) { const float* kp = k + j * ts + h * HD; float s = 0; for (int d = 0; d < HD; ++d) s += qq[d] * kp[d]; s = s * scale - m;
    const float p = expf(s); den += p; ps += (double)p * s; const float* vp = v + j * ts + h * HD; for (int d = 0; d < HD; ++d) acc[d] += p * vp[d]; }
  for (int d = 0; d < HD; ++d) out[qi * ts + h * HD + d] = (float)(acc[d] / den);
  psink[(long)qi * H + h] = (float)(exp((double)sink[h] - m) / den); neff[(long)qi * H + h] = (float)exp(log(den) - ps / den);
}

struct Dump { int N, H, D, g[3], layer; std::vector<float> q, k, v, gates, sinks; };
static bool load(const char* fn, Dump& d) { FILE* f = fopen(fn, "rb"); if (!f) return false; int hd[8]; if (fread(hd, 4, 8, f) != 8 || hd[0] != 0x4D324154) { fclose(f); return false; }
  d.N = hd[1]; d.H = hd[2]; d.D = hd[3]; d.g[0] = hd[4]; d.g[1] = hd[5]; d.g[2] = hd[6]; d.layer = hd[7]; const size_t n = (size_t)d.N * d.H * d.D;
  d.q.resize(n); d.k.resize(n); d.v.resize(n); d.gates.resize((size_t)d.N * d.H); d.sinks.resize(d.H);
  bool ok = fread(d.q.data(), 4, n, f) == n && fread(d.k.data(), 4, n, f) == n && fread(d.v.data(), 4, n, f) == n && fread(d.gates.data(), 4, d.gates.size(), f) == d.gates.size() && fread(d.sinks.data(), 4, d.H, f) == (size_t)d.H;
  fclose(f); return ok; }
struct Err3 { double e[3]; double worst; int worst_h; };
// gate-weighted relative error per query modality; out given as accessor
template <class F> static Err3 err(const Dump& d, const std::vector<float>& ref, F out) {
  Err3 r{}; double dd[3] = {0}, rr[3] = {0}; std::vector<double> hd(d.H, 0), hr(d.H, 0);
  for (int n = 0; n < d.N; ++n) { const int mod = n < d.g[0] ? 0 : (n < d.g[0] + d.g[1] ? 1 : 2);
    for (int h = 0; h < d.H; ++h) { const double w = 1.0 / (1.0 + std::exp(-(double)d.gates[(size_t)n * d.H + h])); double a = 0, b = 0;
      for (int x = 0; x < d.D; ++x) { const size_t i = ((size_t)n * d.H + h) * d.D + x; const double df = (double)out(i) - ref[i]; a += df * df; b += (double)ref[i] * ref[i]; }
      dd[mod] += w * w * a; rr[mod] += w * w * b; hd[h] += a; hr[h] += b; } }
  for (int i = 0; i < 3; ++i) r.e[i] = std::sqrt(dd[i] / std::max(rr[i], 1e-300));
  r.worst = 0; r.worst_h = 0; for (int h = 0; h < d.H; ++h) { double e = std::sqrt(hd[h] / std::max(hr[h], 1e-300)); if (e > r.worst) { r.worst = e; r.worst_h = h; } }
  return r; }

int main(int argc, char** argv) {
  printf("%-22s | %-17s | %-20s | %-13s | %-11s | %-23s | %-33s\n", "dump (N)", "sink mass v/a/t %", "eff. keys v/a/t", "mean-E K/Q %", "crest K/Q", "bf16 err v/a/t %", "INT8 v5 err v/a/t % (worst head)");
  for (int ai = 1; ai < argc; ++ai) { Dump d; if (!load(argv[ai], d)) { printf("%s: cannot load\n", argv[ai]); continue; }
    const int S = d.N, H = d.H, Spad = (S + 63) / 64 * 64; const long n = (long)S * H * HD, ts = (long)H * HD, bs = n; const float scale = 1.0f / sqrtf((float)HD);
    // host statistics: energy fraction of the mean vector, crest factor (absmax/rms per row)
    auto stats = [&](const std::vector<float>& x, double& meanE, double& crest) { double me = 0, cr = 0;
      for (int h = 0; h < H; ++h) { std::vector<double> mu(HD, 0); double tot = 0; for (int t = 0; t < S; ++t) { const float* p = &x[((size_t)t * H + h) * HD]; double ss = 0, am = 0; for (int i = 0; i < HD; ++i) { mu[i] += p[i]; ss += (double)p[i] * p[i]; am = std::max(am, (double)std::fabs(p[i])); } tot += ss; cr += am / std::sqrt(ss / HD + 1e-30); }
        double m2 = 0; for (int i = 0; i < HD; ++i) { mu[i] /= S; m2 += mu[i] * mu[i]; } me += m2 / (tot / S); }
      meanE = me / H; crest = cr / ((double)H * S); };
    double kE, kC, qE, qC; stats(d.k, kE, kC); stats(d.q, qE, qC);
    std::vector<__bf16> hq(n), hk(n), hv(n); for (long i = 0; i < n; ++i) { hq[i] = (__bf16)d.q[i]; hk[i] = (__bf16)d.k[i]; hv[i] = (__bf16)d.v[i]; }
    float *fq, *fk, *fv, *ds, *dref, *dps, *dne, *dl, *dsq, *dksc; __bf16 *dq, *dk, *dv, *dvt, *dout; int8_t *dq8, *dk8p, *dvt8; unsigned* dvm;
    CHECK(hipMalloc(&fq, n * 4)); CHECK(hipMalloc(&fk, n * 4)); CHECK(hipMalloc(&fv, n * 4)); CHECK(hipMalloc(&ds, H * 4)); CHECK(hipMalloc(&dref, n * 4)); CHECK(hipMalloc(&dps, (long)S * H * 4)); CHECK(hipMalloc(&dne, (long)S * H * 4));
    CHECK(hipMalloc(&dq, n * 2)); CHECK(hipMalloc(&dk, n * 2)); CHECK(hipMalloc(&dv, n * 2)); CHECK(hipMalloc(&dout, n * 2)); CHECK(hipMalloc(&dvt, (long)H * HD * Spad * 2)); CHECK(hipMalloc(&dl, (long)H * S * 4));
    CHECK(hipMalloc(&dq8, n)); CHECK(hipMalloc(&dk8p, (long)H * Spad * HD)); CHECK(hipMalloc(&dvt8, (long)H * HD * Spad)); CHECK(hipMalloc(&dsq, (long)H * S * 4)); CHECK(hipMalloc(&dksc, (long)H * (Spad / 16) * 4)); CHECK(hipMalloc(&dvm, (long)H * HD * 4));
    CHECK(hipMemcpy(fq, d.q.data(), n * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(fk, d.k.data(), n * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(fv, d.v.data(), n * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(ds, d.sinks.data(), H * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dq, hq.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dk, hk.data(), n * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dv, hv.data(), n * 2, hipMemcpyHostToDevice));
    ref32<<<dim3((S + 63) / 64, H), 64>>>(fq, fk, fv, ds, dref, dps, dne, S, H, scale); CHECK(hipDeviceSynchronize());
    std::vector<float> ref(n), ps((size_t)S * H), ne((size_t)S * H); CHECK(hipMemcpy(ref.data(), dref, n * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(ps.data(), dps, ps.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(ne.data(), dne, ne.size() * 4, hipMemcpyDeviceToHost));
    double sm[3] = {0}, nf[3] = {0}; long cnt[3] = {0}; for (int t = 0; t < S; ++t) { const int mod = t < d.g[0] ? 0 : (t < d.g[0] + d.g[1] ? 1 : 2); for (int h = 0; h < H; ++h) { sm[mod] += ps[(size_t)t * H + h]; nf[mod] += ne[(size_t)t * H + h]; ++cnt[mod]; } }
    std::vector<__bf16> out(n);
    // bf16 v2
    abf::transpose_v<<<dim3(Spad / 64, H, 1), 256>>>(dv, dvt, S, Spad, H, ts, bs);
    abf::AttnArgs2 a2{dq, dk, dvt, dout, dl, ds, bs, ts, HD, (long)H * HD * Spad, (long)HD * Spad, bs, ts, HD, S, Spad, scale};
    abf::attn_fwd_bf16_v2<<<dim3((S + abf::BM2 - 1) / abf::BM2, H, 1), abf::NT2>>>(a2); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost)); Err3 eb = err(d, ref, [&](size_t i) { return (float)out[i]; });
    // INT8 v5
    CHECK(hipMemset(dvm, 0, (long)H * HD * 4)); aq8::vmax_kernel<<<dim3(64, H, 1), HD>>>(dv, dvm, S, H, ts, bs); aq8::quant_vt_i8<<<dim3(Spad / 64, H, 1), 256>>>(dv, dvm, dvt8, S, Spad, H, ts, bs);
    Err3 e8, e8r;
    for (int rot = 0; rot < 2; ++rot) {
      aq8::quant_rows_i8<<<dim3((S + 7) / 8, H, 1), 256>>>(dq, dq8, dsq, S, H, ts, bs, rot); CHECK(hipMemset(dk8p, 0, (long)H * Spad * HD));
      aq8::quant_k_g16<<<dim3(Spad / 16, H, 1), 512>>>(dk, dk8p, dksc, S, Spad, H, ts, bs, rot);
      aq8::Args4 a4{dq8, dk8p, dsq, dksc, dvt8, dvm, ds, dout, dl, S, Spad, H, bs, ts, scale};
      aq8::attn_fwd_q8v5<<<dim3((S + aq8::BM - 1) / aq8::BM, H, 1), aq8::NT>>>(a4); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
      CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost)); (rot ? e8r : e8) = err(d, ref, [&](size_t i) { return (float)out[i]; }); }
    // v6 on the rotated INT8 inputs left by the loop above: tile skipping at several thresholds, with the kernel's own counters
    { int8_t* dvtt; unsigned* dstat; CHECK(hipMalloc(&dvtt, (long)H * HD * Spad)); CHECK(hipMalloc(&dstat, 32)); aq8::quant_vt_i8_tiled<<<dim3(Spad / 64, H, 1), 256>>>(dv, dvm, dvtt, S, Spad, H, ts, bs);
      const float skips[5] = {1e30f, 24.0f, 20.0f, 16.0f, 12.0f}; std::string nm6 = argv[ai]; nm6 = nm6.substr(nm6.find_last_of('/') + 1); nm6 = nm6.substr(0, nm6.size() - 4);
      for (int v = 0; v < 5; ++v) { CHECK(hipMemset(dstat, 0, 32)); aq8::Args6 a6{dq8, dk8p, dsq, dksc, dvtt, dvm, ds, dout, dl, S, Spad, H, bs, ts, scale, skips[v], dstat};
        aq8::attn_fwd_q8v6<1><<<dim3((S + aq8::BM - 1) / aq8::BM, H, 1), aq8::NT>>>(a6); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost)); const Err3 e6 = err(d, ref, [&](size_t i) { return (float)out[i]; }); unsigned s8[8]; CHECK(hipMemcpy(s8, dstat, 32, hipMemcpyDeviceToHost));
        if (v == 0) printf("  V6 %-15s wave-tiles with margin below -12/-16/-20/-24 (log2): %5.1f %5.1f %5.1f %5.1f %%\n", nm6.c_str(), 100.0 * s8[4] / s8[0], 100.0 * s8[5] / s8[0], 100.0 * s8[6] / s8[0], 100.0 * s8[7] / s8[0]);
        printf("  V6 %-15s skip %-4s err v/a/t %% %6.3f %6.3f %6.3f (worst head %.2f) | tiles skipped %5.1f %% | zero 16-key groups in processed tiles %5.1f %%\n", nm6.c_str(), v ? std::to_string((int)skips[v]).c_str() : "off", 100 * e6.e[0], 100 * e6.e[1], 100 * e6.e[2], 100 * e6.worst, 100.0 * s8[1] / s8[0], 100.0 * s8[2] / std::max(4 * s8[3], 1u)); }
      // v7: 128-key tiles (K padded to a multiple of 128, V^T tiled per 128 keys), rotated inputs
      { const int Sp7 = (S + 127) / 128 * 128; int8_t *dk7, *dvt7; float* dks7; CHECK(hipMalloc(&dk7, (long)H * Sp7 * HD)); CHECK(hipMalloc(&dvt7, (long)H * HD * Sp7)); CHECK(hipMalloc(&dks7, (long)H * (Sp7 / 16) * 4)); CHECK(hipMemset(dvt7, 0, (long)H * HD * Sp7));
        aq8::quant_k_g16<<<dim3(Sp7 / 16, H, 1), 512>>>(dk, dk7, dks7, S, Sp7, H, ts, bs, 1); aq8::quant_vt_i8_tiled<<<dim3((S + 63) / 64, H, 1), 256>>>(dv, dvm, dvt7, S, Sp7, H, ts, bs, 128);
        aq8::Args6 a7{dq8, dk7, dsq, dks7, dvt7, dvm, ds, dout, dl, S, Sp7, H, bs, ts, scale, 1e30f, nullptr}; aq8::attn_fwd_q8v7<<<dim3((S + aq8::BM - 1) / aq8::BM, H, 1), aq8::NT>>>(a7); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost)); const Err3 e7 = err(d, ref, [&](size_t i) { return (float)out[i]; });
        printf("  V7 %-15s err v/a/t %% %6.3f %6.3f %6.3f (worst head %.2f)   [v5 + Hadamard on the same inputs: %6.3f %6.3f %6.3f (worst %.2f)]\n", nm6.c_str(), 100 * e7.e[0], 100 * e7.e[1], 100 * e7.e[2], 100 * e7.worst, 100 * e8r.e[0], 100 * e8r.e[1], 100 * e8r.e[2], 100 * e8r.worst);
        hipFree(dk7); hipFree(dvt7); hipFree(dks7); }
      hipFree(dvtt); hipFree(dstat); }
    // INT4 QK tier: mean smoothing (per head, all tokens) with sink shift + per-key bias; without / with Hadamard rotation; also without smoothing
    std::vector<float> qbar((size_t)H * HD, 0.f), kbar((size_t)H * HD, 0.f), zero((size_t)H * HD, 0.f);
    for (int h = 0; h < H; ++h) for (int x = 0; x < HD; ++x) { double a = 0, b = 0; for (int t = 0; t < S; ++t) { a += d.q[((size_t)t * H + h) * HD + x]; b += d.k[((size_t)t * H + h) * HD + x]; } qbar[h * HD + x] = (float)(a / S); kbar[h * HD + x] = (float)(b / S); }
    float *dqb, *dkb, *dz, *dsinkq, *dksc4, *dkbias; uint8_t *dq4, *dk4; CHECK(hipMalloc(&dqb, (long)H * HD * 4)); CHECK(hipMalloc(&dkb, (long)H * HD * 4)); CHECK(hipMalloc(&dz, (long)H * HD * 4)); CHECK(hipMalloc(&dsinkq, (long)H * S * 4)); CHECK(hipMalloc(&dksc4, (long)H * Spad * 4)); CHECK(hipMalloc(&dkbias, (long)H * Spad * 4));
    CHECK(hipMalloc(&dq4, (long)H * S * 64)); CHECK(hipMalloc(&dk4, (long)H * Spad * 64));
    CHECK(hipMemcpy(dqb, qbar.data(), (long)H * HD * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dkb, kbar.data(), (long)H * HD * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dz, zero.data(), (long)H * HD * 4, hipMemcpyHostToDevice));
    Err3 e4[3]; const char* e4n[3] = {"plain", "smooth", "smooth+Hadamard"};
    for (int v = 0; v < 3; ++v) { const float* qm = v ? dqb : dz; const float* km = v ? dkb : dz; const int rot = v == 2;
      aq4::quant_q4<<<dim3((S + 7) / 8, H), 256>>>(dq, qm, km, ds, dq4, dsq, dsinkq, S, H, ts, scale, rot); aq4::quant_k4<<<dim3(Spad / 8, H), 256>>>(dk, qm, km, dk4, dksc4, dkbias, S, Spad, H, ts, scale, rot);
      aq4::Args6 a6{dq4, dk4, dsq, dsinkq, dksc4, dkbias, dvt8, dvm, ds, dout, dl, S, Spad, H, ts, scale};
      aq4::attn_fwd_q4<<<dim3((S + aq8::BM - 1) / aq8::BM, H), aq8::NT>>>(a6); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
      CHECK(hipMemcpy(out.data(), dout, n * 2, hipMemcpyDeviceToHost)); e4[v] = err(d, ref, [&](size_t i) { return (float)out[i]; }); }
    for (void* p : {(void*)dqb, (void*)dkb, (void*)dz, (void*)dsinkq, (void*)dksc4, (void*)dkbias, (void*)dq4, (void*)dk4}) hipFree(p);
    std::string nm = argv[ai]; nm = nm.substr(nm.find_last_of('/') + 1); nm = nm.substr(0, nm.size() - 4);
    printf("%-15s %6d | %5.1f %5.1f %5.1f | %6.0f %6.0f %6.0f | %5.1f %5.1f | %4.2f %4.2f | %6.3f %6.3f %6.3f | %6.2f %6.2f %6.2f (h%02d %.1f)\n", nm.c_str(), S,
           100 * sm[0] / cnt[0], 100 * sm[1] / std::max(cnt[1], 1L), 100 * sm[2] / std::max(cnt[2], 1L), nf[0] / cnt[0], nf[1] / std::max(cnt[1], 1L), nf[2] / std::max(cnt[2], 1L),
           100 * kE, 100 * qE, kC, qC, 100 * eb.e[0], 100 * eb.e[1], 100 * eb.e[2], 100 * e8.e[0], 100 * e8.e[1], 100 * e8.e[2], e8.worst_h, 100 * e8.worst);
    printf("%22s   INT8 + Hadamard-128 on Q,K: err v/a/t %% %5.2f %5.2f %5.2f (worst h%02d %.1f)\n", "", 100 * e8r.e[0], 100 * e8r.e[1], 100 * e8r.e[2], e8r.worst_h, 100 * e8r.worst);
    printf("%22s   INT4-QK err v/a/t %%:", ""); for (int v = 0; v < 3; ++v) printf("  %s %5.1f %5.1f %5.1f (worst h%02d %.0f)", e4n[v], 100 * e4[v].e[0], 100 * e4[v].e[1], 100 * e4[v].e[2], e4[v].worst_h, 100 * e4[v].worst); printf("\n");
    fflush(stdout);
    for (void* p : {(void*)fq, (void*)fk, (void*)fv, (void*)ds, (void*)dref, (void*)dps, (void*)dne, (void*)dq, (void*)dk, (void*)dv, (void*)dout, (void*)dvt, (void*)dl, (void*)dq8, (void*)dk8p, (void*)dvt8, (void*)dsq, (void*)dksc, (void*)dvm}) hipFree(p); }
  return 0; }
