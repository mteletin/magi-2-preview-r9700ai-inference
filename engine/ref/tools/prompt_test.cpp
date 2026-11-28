// Prompt normalisation check against the fork: prompt_test <vectors.json>  (vectors from oracle/prompt_vectors.py)
#include "mref/magi2_prompt.hpp"
using namespace mref;
int main(int argc, char** argv) {
  if (argc < 2) return 2; Js v = parse_js(read_file(argv[1])); long bad = 0, changed = 0; int shown = 0;
  for (auto& c : v.a) { const std::string& in = c.find("in")->s; const std::string& ref = c.find("out")->s; std::string got = magi2_normalize_prompt(in); changed += got != in;
    if (got != ref) { ++bad; if (shown++ < 6) { size_t d = 0; while (d < got.size() && d < ref.size() && got[d] == ref[d]) ++d; size_t a = d > 60 ? d - 60 : 0;
        printf("MISMATCH at byte %zu\n  ours: ...%s\n  ref : ...%s\n", d, got.substr(a, 160).c_str(), ref.substr(a, 160).c_str()); } } }
  long hbad = 0, hn = 0; for (auto& c : v.a) if (const Js* h = c.find("hint")) { ++hn; std::string got = magi2_reference_hint(c.find("in")->s); if (got != h->s) { ++hbad; if (shown++ < 10) printf("HINT MISMATCH\n  ours: %s\n  ref : %s\n", got.substr(0, 300).c_str(), h->s.substr(0, 300).c_str()); } }
  printf("%zu cases, %ld flattened, mismatches %ld; reference-hint cases %ld, mismatches %ld\n", v.a.size(), changed, bad, hn, hbad); return bad || hbad ? 1 : 0;
}
