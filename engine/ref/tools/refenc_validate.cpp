// MAGI-2 reference images on the CPU: Pillow-exact preparation and the Wan 2.2 image encoder.
//   refenc_validate pixels <oracle_pixels.safetensors>
//       the dump of oracle/oracle_ref_pixels.py: every Lanczos resize and every reference_pixels case must match Pillow bit for bit
//   refenc_validate check <wan2.2_vae_fp32.safetensors> <oracle_enc.safetensors> [reps]
//       the dump of oracle/oracle_wan_encode.py: prepared pixels (exact), encoder input (exact), every stage that the dump holds,
//       the mean and the normalised reference latent against the fork's fp32 run; then timing
//   refenc_validate files <dir of oracle/oracle_image_files.py>
//       every file under <dir>/files must decode to exactly the pixels in <dir>/expected.safetensors (Pillow's, with the EXIF
//       orientation applied); every file under <dir>/bad must be refused with a message
//   refenc_validate encode <wan2.2_vae_fp32.safetensors> <out.safetensors> <width> <height> <image> [...]
//       what the server does: files -> ref_latent_<k> [1][48][1][h][w] (the format of oracle/oracle_ref_encode.py)
#include <cstdio>
#include <filesystem>
#include "mref/wan_enc.hpp"
#include "mref/quant.hpp"
#include "mref/st_write.hpp"
#if __has_include("mref/imgfile.hpp")
#include "mref/imgfile.hpp"
#define HAVE_IMGFILE 1
#endif
using namespace mref;
static img::Image u8img(SafetensorsFile& f, const std::string& n) { auto& t = f.tensors.at(n); if (t.dtype != "U8" || t.shape.size() != 3 || t.shape[2] != 3) throw std::runtime_error("not an RGB u8 image: " + n); img::Image im((int)t.shape[1], (int)t.shape[0]); memcpy(im.px.data(), t.data, im.px.size()); return im; }
struct Diff { long n = 0, bad = 0; int mx = 0; };
static Diff diff(const img::Image& a, const img::Image& b) { Diff d; if (a.w != b.w || a.h != b.h) { d.bad = -1; return d; } d.n = (long)a.px.size(); for (size_t i = 0; i < a.px.size(); ++i) { const int e = std::abs((int)a.px[i] - (int)b.px[i]); if (e) { ++d.bad; d.mx = std::max(d.mx, e); } } return d; }
// ours: channel-last map; oracle: [C][H][W]
static Err cmp_map(const wenc::Map& m, SafetensorsFile& f, const std::string& key) { auto& t = f.tensors.at(key); if (t.dtype != "F32" || t.shape.size() != 3 || t.shape[0] != m.C || t.shape[1] != m.H || t.shape[2] != m.W) return Err{-1, -1, 0};
  const float* r = (const float*)t.data; std::vector<float> a((size_t)m.C * m.H * m.W); for (long c = 0; c < m.C; ++c) for (long y = 0; y < m.H; ++y) for (long x = 0; x < m.W; ++x) a[(c * m.H + y) * m.W + x] = m.at(y, x)[c]; return compare(a.data(), r, (long)a.size()); }
int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: see the header of tools/refenc_validate.cpp\n"); return 1; }
  const std::string mode = argv[1];
  if (mode == "pixels") { SafetensorsFile D(argv[2]); long rs = 0, rs_ok = 0, px = 0, px_ok = 0; int worst = 0; double t_rs = 0;
    for (auto& kv : D.tensors) { const std::string& n = kv.first; const bool is_rs = n.rfind("rs_", 0) == 0, is_px = n.rfind("px_", 0) == 0; if (!is_rs && !is_px) continue;
      const size_t u = n.find('_', 3), xp = n.find('x', u); const int k = std::stoi(n.substr(3, u - 3)), w = std::stoi(n.substr(u + 1, xp - u - 1)), h = std::stoi(n.substr(xp + 1));
      const img::Image src = u8img(D, "src_" + std::to_string(k)), ref = u8img(D, n); const double t0 = omp_get_wtime(); const img::Image got = is_rs ? img::resize_lanczos(src, w, h) : img::reference_pixels(src, w, h); t_rs += omp_get_wtime() - t0;
      const Diff d = diff(got, ref); (is_rs ? rs : px)++; if (d.bad == 0) (is_rs ? rs_ok : px_ok)++; else { worst = std::max(worst, d.mx); printf("  %-22s source %dx%d -> ours %dx%d, Pillow %dx%d: %ld of %ld values differ, max %d\n", n.c_str(), src.w, src.h, got.w, got.h, ref.w, ref.h, d.bad, d.n, d.mx); } }
    // the cases where the fork raises must raise here too
    int raised = 0; for (auto sz : {std::pair<int, int>{2400, 150}, {150, 2400}}) { try { img::reference_pixels(img::Image(sz.first, sz.second, 7), 256, 144); } catch (const std::exception&) { ++raised; } }
    printf("Lanczos resize: %ld of %ld cases identical to Pillow; reference_pixels: %ld of %ld identical; too-elongated images rejected: %d of 2; largest difference %d; %.2f s for all\n", rs_ok, rs, px_ok, px, raised, worst, t_rs);
    const bool ok = rs == rs_ok && px == px_ok && raised == 2 && rs > 0 && px > 0; printf("%s\n", ok ? "OK" : "MISMATCH"); return ok ? 0 : 2; }
  if (mode == "check" && argc >= 4) { Checkpoint ck{std::string(argv[2])}; double t0 = omp_get_wtime(); wenc::Encoder E(ck); printf("encoder loaded in %.2f s\n", omp_get_wtime() - t0);
    SafetensorsFile D(argv[3]); bool ok = true; const int width = std::stoi(D.meta.at("width")), height = std::stoi(D.meta.at("height")); const img::Image src = u8img(D, "src_u8"), ref = u8img(D, "pixels_u8");
    t0 = omp_get_wtime(); const img::Image px = img::reference_pixels(src, width, height); const double tp = omp_get_wtime() - t0; const Diff d = diff(px, ref);
    printf("pixels: %dx%d -> %dx%d for a %dx%d clip in %.3f s: %ld of %ld values differ from the fork (max %d)\n", src.w, src.h, px.w, px.h, width, height, tp, d.bad, d.n, d.mx); ok = ok && d.bad == 0;
    double worst = 0; int stages = 0;
    E.tap = [&](const std::string& name, const wenc::Map& m) { if (name == "patch") { auto& t = D.tensors.at("enc_in"); const float* r = (const float*)t.data; const long h = t.shape[1], w = t.shape[2]; long bad = 0;   // undo the patchify, compare exactly
        for (long y = 0; y < h; ++y) for (long x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) if (m.at(y / 2, x / 2)[(c * 2 + (x & 1)) * 2 + (y & 1)] != r[(c * h + y) * w + x]) ++bad;
        printf("  encoder input (signed pixels rounded to bf16, patchified): %ld of %ld values differ\n", bad, h * w * 3); ok = ok && bad == 0; return; }
      if (!D.tensors.count(name)) return; const Err e = cmp_map(m, D, name); if (name != "mu") { worst = std::max(worst, e.rel); ++stages; } printf("  %-6s [%4ld][%3ld x %3ld] rel %.3e  max abs %.2e\n", name.c_str(), m.C, m.H, m.W, e.rel, e.maxabs); ok = ok && e.rel >= 0 && e.rel < 2e-4; };
    long lh = 0, lw = 0; const std::vector<float> lat = E.encode(ref, lh, lw); auto& lt = D.tensors.at("latent"); const Err e = (long)lat.size() == (long)lt.numel() ? compare(lat.data(), (const float*)lt.data, (long)lat.size()) : Err{-1, -1, 0}; double ss = 0; for (float v : lat) ss += (double)v * v;
    printf("reference latent [48][%ld][%ld]: rel %.3e (max abs %.2e) against the fork's fp32 run; rms %.4f; worst of %d stages rel %.3e\n", lh, lw, e.rel, e.maxabs, std::sqrt(ss / lat.size()), stages, worst); ok = ok && e.rel >= 0 && e.rel < 2e-4;
    E.tap = nullptr; const int reps = argc > 4 ? atoi(argv[4]) : 3; double best = 1e9, attn = 0; std::string split; for (int i = 0; i < reps; ++i) { E.encode(ref, lh, lw); if (E.t_last < best) { best = E.t_last; attn = E.t_attn; split.clear(); for (auto& t : E.times) { char b[64]; snprintf(b, sizeof b, " %s %.3f", t.first.c_str(), t.second); split += b; } } }
    printf("encode alone: %.3f s (attention %.3f s), best of %d, %d threads;%s\n", best, attn, reps, omp_get_max_threads(), split.c_str());
    printf("%s\n", ok ? "OK" : "MISMATCH"); return ok ? 0 : 2; }
#ifdef HAVE_IMGFILE
  if (mode == "files") { const std::string dir = argv[2]; SafetensorsFile D(dir + "/expected.safetensors"); long nj = 0, np = 0, okj = 0, okp = 0, shown = 0; int worst = 0; double tj = 0, tp = 0, mpj = 0, mpp = 0;
    for (auto& kv : D.tensors) { const std::string& name = kv.first; const bool jpg = name.size() > 4 && name.substr(name.size() - 4) == ".jpg"; const img::Image ref = u8img(D, name); std::string err; img::Image got; const std::vector<uint8_t> bytes = img::read_bytes(dir + "/files/" + name);
      const double t0 = omp_get_wtime(); try { got = img::decode_image(bytes.data(), bytes.size()); } catch (const std::exception& e) { err = e.what(); } const double dt = omp_get_wtime() - t0; (jpg ? tj : tp) += dt; (jpg ? mpj : mpp) += (double)ref.w * ref.h * 1e-6; (jpg ? nj : np)++;
      const Diff d = err.empty() ? diff(got, ref) : Diff{0, -2, 0}; if (d.bad == 0) (jpg ? okj : okp)++; else { worst = std::max(worst, d.mx); if (shown++ < 40) { if (!err.empty()) printf("  %-44s refused: %s\n", name.c_str(), err.c_str()); else if (d.bad < 0) printf("  %-44s size %dx%d, expected %dx%d\n", name.c_str(), got.w, got.h, ref.w, ref.h); else printf("  %-44s %ld of %ld values differ, max %d\n", name.c_str(), d.bad, d.n, d.mx); } } }
    long nb = 0, refused = 0; for (auto& e : std::filesystem::directory_iterator(dir + "/bad")) { ++nb; const std::vector<uint8_t> bytes = img::read_bytes(e.path().string()); try { const img::Image im = img::decode_image(bytes.data(), bytes.size()); printf("  %-44s ACCEPTED (%dx%d), must be refused\n", e.path().filename().c_str(), im.w, im.h); } catch (const std::exception& ex) { ++refused; printf("  %-24s refused: %s\n", e.path().filename().c_str(), ex.what()); } }
    printf("JPEG: %ld of %ld files identical to Pillow (%.1f megapixels in %.2f s); PNG: %ld of %ld (%.1f megapixels in %.2f s); largest difference %d; must-refuse files refused: %ld of %ld\n", okj, nj, mpj, tj, okp, np, mpp, tp, worst, refused, nb);
    const bool ok = okj == nj && okp == np && refused == nb && nj > 0 && np > 0; printf("%s\n", ok ? "OK" : "MISMATCH"); return ok ? 0 : 2; }
  if (mode == "encode" && argc >= 7) { Checkpoint ck{std::string(argv[2])}; wenc::Encoder E(ck); const int width = atoi(argv[4]) / 16 * 16, height = atoi(argv[5]) / 16 * 16; StOut out;
    for (int k = 6; k < argc; ++k) { const double t0 = omp_get_wtime(); const img::Image src = img::load_file(argv[k]); const double t1 = omp_get_wtime(); const img::Image px = img::reference_pixels(src, width, height); const double t2 = omp_get_wtime(); long lh = 0, lw = 0; const std::vector<float> lat = E.encode(px, lh, lw);
      double ss = 0; for (float v : lat) ss += (double)v * v; printf("<Figure %d> %s: %dx%d -> pixels %dx%d -> latent [48][%ld][%ld] rms %.3f  (file %.3f s, resize %.3f s, encode %.3f s)\n", k - 5, argv[k], src.w, src.h, px.w, px.h, lh, lw, std::sqrt(ss / lat.size()), t1 - t0, t2 - t1, omp_get_wtime() - t2);
      out.add("ref_latent_" + std::to_string(k - 6), {1, 48, 1, lh, lw}, lat); }
    out.meta["width"] = std::to_string(width); out.meta["height"] = std::to_string(height); if (!out.save(argv[3])) { perror(argv[3]); return 1; } printf("saved %s\n", argv[3]); return 0; }
#endif
  fprintf(stderr, "usage: see the header of tools/refenc_validate.cpp\n"); return 1; }
