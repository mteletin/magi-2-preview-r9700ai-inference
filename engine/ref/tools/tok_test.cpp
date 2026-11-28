// Tokenizer check against the fork: tok_test <tokenizer_dir> <vectors.json>  (vectors from oracle/tok_vectors.py)
#include "mref/qwen_tok.hpp"
#include <chrono>
#include <cstdio>
using namespace mref;
int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: tok_test <tokenizer_dir> <vectors.json>\n"); return 2; }
  auto t0 = std::chrono::steady_clock::now(); QwenTok tok(argv[1]);
  double load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  Js v = parse_js(read_file(argv[2])); const Js* cases = v.find("cases"); long bad = 0, ntok = 0; int shown = 0;
  t0 = std::chrono::steady_clock::now();
  for (auto& c : cases->a) { const std::string& text = c.find("text")->s; TokOut o = tok.encode(text); auto& ref = c.find("ids")->a; ntok += (long)o.ids.size();
    bool ok = o.ids.size() == ref.size(); for (size_t i = 0; ok && i < ref.size(); ++i) ok = o.ids[i] == (int)ref[i].num;
    if (!ok) { ++bad; if (shown++ < 12) { printf("MISMATCH text=[%s]\n  ours:", text.substr(0, 120).c_str()); for (size_t i = 0; i < o.ids.size() && i < 40; ++i) printf(" %d", o.ids[i]); printf("\n  ref :"); for (size_t i = 0; i < ref.size() && i < 40; ++i) printf(" %d", (int)ref[i].num); printf("\n"); } } }
  double enc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  long fbad = 0; const Js* figs = v.find("figures");
  for (auto& f : figs->a) { TokOut o = tok.encode(f.find("text")->s); auto idx = QwenTok::token_indices(o, f.find("target")->s); auto& ref = f.find("idx")->a;
    bool ok = idx.size() == ref.size(); for (size_t i = 0; ok && i < ref.size(); ++i) ok = idx[i] == (int)ref[i].num; if (!ok) { ++fbad; printf("FIGURE MISMATCH [%s] %s\n", f.find("text")->s.c_str(), f.find("target")->s.c_str()); } }
  printf("load %.2f s; %zu cases, %ld tokens in %.3f s; id mismatches %ld; figure-index cases %zu, mismatches %ld\n", load, cases->a.size(), ntok, enc, bad, figs->a.size(), fbad);
  return bad || fbad ? 1 : 0;
}
