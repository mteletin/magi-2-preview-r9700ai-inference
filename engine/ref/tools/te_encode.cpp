// MAGI-2 text encoder on CPU (our tokenizer + Qwen3.5-27B forward).
//   te_encode validate <te.safetensors> <dump.safetensors>            per-stage comparison with oracle/oracle_te_dump.py
//   te_encode check    <te.safetensors> <tok_dir> <oracle.safetensors>...   re-encode each file's metadata text, compare "cond"
//   te_encode encode   <te.safetensors> <tok_dir> <out.safetensors> <prompt | @file> [figures=0] [hint=always|auto|never]
#include "mref/json.hpp"
#include "mref/magi2_prompt.hpp"
#include "mref/qwen35.hpp"
#include "mref/qwen_tok.hpp"
#include "mref/st_write.hpp"
#include <cstdio>
#include <map>
using namespace mref;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Cmp { double rel, cos; };
static Cmp cmp(const float* a, const float* r, long n) { double d = 0, rr = 0, aa = 0, ar = 0; for (long i = 0; i < n; ++i) { d += ((double)a[i] - r[i]) * ((double)a[i] - r[i]); rr += (double)r[i] * r[i]; aa += (double)a[i] * a[i]; ar += (double)a[i] * r[i]; }
  return {std::sqrt(d / std::max(rr, 1e-300)), ar / std::sqrt(std::max(aa * rr, 1e-300))}; }
static std::map<std::string, std::string> st_meta(const std::string& path) {  // metadata with full JSON unescaping
  FILE* f = fopen(path.c_str(), "rb"); if (!f) throw std::runtime_error("open " + path); uint64_t n; if (fread(&n, 8, 1, f) != 1) throw std::runtime_error("short file"); std::string h(n, 0); if (fread(h.data(), 1, n, f) != n) throw std::runtime_error("short header"); fclose(f);
  Js j = parse_js(h); std::map<std::string, std::string> m; if (const Js* md = j.find("__metadata__")) for (auto& kv : md->o) m[kv.first] = kv.second.s; return m; }
static void timers(const Qwen35& M, double total) { printf("time %.2f s: matrix products %.2f, delta rule %.2f, attention %.2f, norms/activations %.2f\n", total, M.t_lin, M.t_delta, M.t_attn, M.t_other); }

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: te_encode validate|check|encode ...\n"); return 2; }
  const std::string mode = argv[1]; double t0 = now(); Qwen35 M(argv[2]); printf("model mapped in %.2f s\n", now() - t0);
  if (mode == "validate") {
    SafetensorsFile D(argv[3]); auto& idt = D.tensors.at("ids"); std::vector<int> ids(idt.numel()); for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int)((const float*)idt.data)[i];
    const long T = (long)ids.size(); printf("%ld tokens\n", T); double worst = 0;
    M.tap = [&](const std::string& name, const float* v, long rows, long cols) {
      std::string key = name; if (name.size() > 2 && name.substr(name.size() - 2) == ".x") { char b[16]; snprintf(b, sizeof b, "x%02d", atoi(name.c_str() + 1)); key = b; }
      auto it = D.tensors.find(key); if (it == D.tensors.end() || name.find(".conv") != std::string::npos) return;
      if (it->second.numel() != rows * cols) { printf("%-12s size mismatch (%ld vs %ld)\n", key.c_str(), (long)it->second.numel(), rows * cols); return; }
      Cmp c = cmp(v, (const float*)it->second.data, rows * cols); int li = atoi(key.c_str() + 1); bool show = key[0] != 'x' || li < 8 || li % 8 == 7 || li >= 60;
      if (key[0] == 'x' || key == "embed") worst = std::max(worst, c.rel);
      if (show) printf("%-12s rel %.3e  cos %.8f\n", key.c_str(), c.rel, c.cos); };
    t0 = now(); auto x = M.forward(ids, 61); double tt = now() - t0;
    Cmp c = cmp(x.data(), (const float*)D.tensors.at("cond").data, (long)x.size()); printf("final (after layer 61) vs oracle cond: rel %.3e cos %.8f; worst residual-stream rel %.3e\n", c.rel, c.cos, worst); timers(M, tt); return 0; }
  QwenTok tok(argv[3]);
  if (mode == "check") {
    for (int a = 4; a < argc; ++a) { SafetensorsFile D(argv[a]); auto meta = st_meta(argv[a]); auto& ct = D.tensors.at("cond"); TokOut o = tok.encode(meta["text"]);
      const long T = ct.shape[1]; if ((long)o.ids.size() != T) { printf("%-28s TOKEN COUNT %zu vs oracle %ld\n", meta["id"].c_str(), o.ids.size(), T); continue; }
      M.t_lin = M.t_delta = M.t_attn = M.t_other = 0; t0 = now(); auto x = M.forward(o.ids, 61); double tt = now() - t0; Cmp c = cmp(x.data(), (const float*)ct.data, (long)x.size());
      printf("%-28s tokens %4ld  rel %.3e  cos %.8f  %.1f s (products %.1f, delta %.2f, attention %.2f)\n", meta["id"].c_str(), T, c.rel, c.cos, tt, M.t_lin, M.t_delta, M.t_attn); fflush(stdout); }
    return 0; }
  if (mode == "encode" && argc >= 6) {
    // [figures] = number of reference images of the job; [hint] = always (SandAI's pipeline: the first-frame hint is added whenever
    // there are references) | auto (only for one image and a prompt that does not mention "<Figure") | never
    std::string text = argv[5]; if (!text.empty() && text[0] == '@') text = m2p::strip(read_file(text.substr(1)));   // a prompt file is stripped, as SandAI's entry point and our oracle scripts do
    const int nfig = argc > 6 ? atoi(argv[6]) : 0; const std::string hint = argc > 7 ? argv[7] : "always";
    if (nfig > 0 && (hint == "always" || (hint == "auto" && nfig == 1 && text.find("<Figure") == std::string::npos))) text = magi2_reference_hint(text);
    const std::string norm = magi2_normalize_prompt(text); TokOut o = tok.encode(norm); t0 = now(); auto x = M.forward(o.ids, 61); double tt = now() - t0; const long T = (long)o.ids.size(), H = Qwen35::kHidden;
    StOut S; S.add("cond", {1, T, H}, x); S.meta["text"] = text; S.meta["normalized"] = norm; S.meta["encoder"] = "mref::Qwen35 cpu fp32";
    for (int k = 1; k <= nfig; ++k) { const std::string target = "<Figure " + std::to_string(k) + ">"; auto idx = QwenTok::token_indices(o, target); std::vector<float> v(H, 0.0f);
      for (int i : idx) for (long c = 0; c < H; ++c) v[c] += x[(long)i * H + c] / (float)idx.size();
      for (auto& f : v) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); u &= 0xFFFF0000u; memcpy(&f, &u, 4); }   // the pipeline stores this vector in bf16
      S.add("ref_token_" + std::to_string(k - 1), {H}, v); printf("%s: %zu tokens pooled%s\n", target.c_str(), idx.size(), idx.empty() ? " (not in the prompt: zero vector)" : ""); }
    if (!S.save(argv[4])) { fprintf(stderr, "cannot write %s\n", argv[4]); return 1; }
    printf("%ld tokens -> %s\n", T, argv[4]); timers(M, tt); return 0; }
  fprintf(stderr, "bad arguments\n"); return 2;
}
