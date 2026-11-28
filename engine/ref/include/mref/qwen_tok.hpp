// Qwen3.5 tokenizer as MAGI-2 uses it (fork comfy/text_encoders/magi2.py + transformers Qwen2Tokenizer, tokenizers 0.23):
//   added tokens are cut out of the raw text (leftmost, longest) -> NFC -> every CJK character isolated ->
//   Qwen pre-tokenisation regex -> byte-level BPE (vocab.json + merges.txt). No template, no BOS/EOS, cut at 7000 tokens,
//   empty prompt = one <|endoftext|>. Checked id for id against the fork on oracle/out/tok/vectors.json (tools/tok_test).
// Not covered: Unicode newer than the generated tables (unicode_tables.hpp); offsets are byte offsets in the NFC text.
#pragma once
#include "json.hpp"
#include "unicode_tables.hpp"
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace mref {
namespace uni {
template <size_t N> inline bool in_ranges(const uint32_t (&r)[N][2], uint32_t c) {
  size_t lo = 0, hi = N; while (lo < hi) { size_t m = (lo + hi) / 2; if (c > r[m][1]) lo = m + 1; else if (c < r[m][0]) hi = m; else return true; } return false; }
inline bool is_L(uint32_t c) { return c < 128 ? ((c | 32) >= 'a' && (c | 32) <= 'z') : in_ranges(kL, c); }
inline bool is_N(uint32_t c) { return c < 128 ? (c >= '0' && c <= '9') : in_ranges(kN, c); }
inline bool is_S(uint32_t c) {  // Unicode White_Space (regex \s)
  return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000; }
inline bool is_pyspace(uint32_t c) { return is_S(c) || (c >= 0x1C && c <= 0x1F); }  // Python str.isspace()
inline int ccc(uint32_t c) { if (c < 0x300) return 0; size_t lo = 0, hi = sizeof(kCcc) / sizeof(kCcc[0]);
  while (lo < hi) { size_t m = (lo + hi) / 2; if (c > kCcc[m][1]) lo = m + 1; else if (c < kCcc[m][0]) hi = m; else return (int)kCcc[m][2]; } return 0; }
inline void decompose(uint32_t c, std::vector<uint32_t>& out) {
  if (c >= 0xAC00 && c <= 0xD7A3) { uint32_t s = c - 0xAC00; out.push_back(0x1100 + s / 588); out.push_back(0x1161 + (s % 588) / 28); if (s % 28) out.push_back(0x11A7 + s % 28); return; }
  if (c >= 0xC0) { size_t lo = 0, hi = sizeof(kDec) / sizeof(kDec[0]);
    while (lo < hi) { size_t m = (lo + hi) / 2; if (kDec[m][0] < c) lo = m + 1; else hi = m; }
    if (lo < sizeof(kDec) / sizeof(kDec[0]) && kDec[lo][0] == c) { for (uint32_t i = 0; i < kDec[lo][2]; ++i) out.push_back(kDecPool[kDec[lo][1] + i]); return; } }
  out.push_back(c); }
inline uint32_t compose(uint32_t a, uint32_t b) {
  if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176) return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
  if (a >= 0xAC00 && a <= 0xD7A3 && (a - 0xAC00) % 28 == 0 && b > 0x11A7 && b < 0x11C3) return a + (b - 0x11A7);
  size_t lo = 0, hi = sizeof(kComp) / sizeof(kComp[0]);
  while (lo < hi) { size_t m = (lo + hi) / 2; if (kComp[m][0] < a || (kComp[m][0] == a && kComp[m][1] < b)) lo = m + 1; else hi = m; }
  return (lo < sizeof(kComp) / sizeof(kComp[0]) && kComp[lo][0] == a && kComp[lo][1] == b) ? kComp[lo][2] : 0; }
// UTF-8 -> code points (invalid bytes become U+FFFD, like Python's str would not allow them anyway).
inline std::vector<uint32_t> decode_utf8(const std::string& s) {
  std::vector<uint32_t> v; v.reserve(s.size()); size_t i = 0, n = s.size();
  while (i < n) { unsigned char c = s[i]; uint32_t cp; int len;
    if (c < 0x80) { cp = c; len = 1; } else if ((c & 0xE0) == 0xC0) { cp = c & 31; len = 2; } else if ((c & 0xF0) == 0xE0) { cp = c & 15; len = 3; } else if ((c & 0xF8) == 0xF0) { cp = c & 7; len = 4; } else { v.push_back(0xFFFD); ++i; continue; }
    if (i + len > n) { v.push_back(0xFFFD); ++i; continue; }
    bool ok = true; for (int k = 1; k < len; ++k) { unsigned char d = s[i + k]; if ((d & 0xC0) != 0x80) { ok = false; break; } cp = (cp << 6) | (d & 63); }
    if (!ok) { v.push_back(0xFFFD); ++i; continue; }
    v.push_back(cp); i += len; }
  return v; }
inline std::string encode_utf8(const std::vector<uint32_t>& v) { std::string s; for (auto c : v) utf8_put(s, c); return s; }
inline std::vector<uint32_t> nfc(const std::vector<uint32_t>& in) {
  bool plain = true; for (auto c : in) if (c >= 0xC0) { plain = false; break; }
  if (plain) return in;
  std::vector<uint32_t> d; d.reserve(in.size() + 8);
  for (auto c : in) decompose(c, d);
  for (size_t i = 0; i < d.size();) {  // canonical ordering: stable sort of each run of non-starters by class
    if (ccc(d[i]) == 0) { ++i; continue; }
    size_t j = i; while (j < d.size() && ccc(d[j]) != 0) ++j;
    std::stable_sort(d.begin() + i, d.begin() + j, [](uint32_t a, uint32_t b) { return ccc(a) < ccc(b); }); i = j; }
  std::vector<uint32_t> out; out.reserve(d.size()); long starter = -1; int last = -1;
  for (auto ch : d) { int cc = ccc(ch);
    if (starter >= 0 && last < cc) { uint32_t c = compose(out[starter], ch); if (c) { out[starter] = c; continue; } }
    if (cc == 0) { starter = (long)out.size(); last = -1; } else last = cc;
    out.push_back(ch); }
  return out; }
// Characters the MAGI-2 pre-tokeniser isolates. SandAI's pattern (inference/model/qwen35.py, copied by the fork) ends in
// "\U00020000-\U0002FFFF" inside a raw string; the regex engine (Oniguruma) has no \U escape, so that part means the
// letters U,0,2,F and the range '0'..'U'. Result: CJK in the BMP plus every ASCII character from '0' to 'U' (digits,
// : ; < = > ? @, capitals A..U) is its own piece, and planes 2 (U+20000..) are NOT isolated. The model was fed this.
inline bool is_cjk(uint32_t c) {
  return (c >= 0x30 && c <= 0x55) || (c >= 0x1100 && c <= 0x11FF) || (c >= 0x2E80 && c <= 0xA4CF) || (c >= 0xA840 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFE30 && c <= 0xFE4F) || (c >= 0xFF65 && c <= 0xFFDC); }
}  // namespace uni

struct TokOut { std::vector<int> ids; std::vector<std::pair<int, int>> span; std::string text; };  // span: byte range in `text` (NFC form; added tokens verbatim)

class QwenTok {
 public:
  static constexpr int kMaxTokens = 7000;
  int pad_id = -1;
  explicit QwenTok(const std::string& dir) {
    { std::string s = read_file(dir + "/vocab.json"); Js v = parse_js(s); id2tok_.resize(v.o.size());
      for (auto& kv : v.o) { std::string b = bytes_of(kv.first); int id = (int)kv.second.num; vocab_[b] = id; if (id >= (int)id2tok_.size()) id2tok_.resize(id + 1); id2tok_[id] = b; } }
    { std::string s = read_file(dir + "/merges.txt"); size_t p = 0; int rank = 0;
      while (p < s.size()) { size_t q = s.find('\n', p); if (q == std::string::npos) q = s.size(); std::string line = s.substr(p, q - p); p = q + 1;
        if (line.empty() || line.rfind("#version", 0) == 0) continue;
        size_t sp = line.find(' '); if (sp == std::string::npos) continue;
        std::string a = bytes_of(line.substr(0, sp)), b = bytes_of(line.substr(sp + 1));
        auto ia = vocab_.find(a), ib = vocab_.find(b), ic = vocab_.find(a + b);
        if (ia == vocab_.end() || ib == vocab_.end() || ic == vocab_.end()) throw std::runtime_error("merge not in vocab: " + line);
        merges_.emplace(key(ia->second, ib->second), std::make_pair(rank, ic->second)); ++rank; } }
    { Js c = parse_js(read_file(dir + "/tokenizer_config.json")); const Js* a = c.find("added_tokens_decoder"); if (!a) throw std::runtime_error("no added_tokens_decoder");
      for (auto& kv : a->o) { int id = atoi(kv.first.c_str()); const std::string& content = kv.second.find("content")->s; added_.emplace_back(content, id); if (id >= (int)id2tok_.size()) id2tok_.resize(id + 1); id2tok_[id] = content; }
      std::sort(added_.begin(), added_.end(), [](auto& x, auto& y) { return x.first.size() > y.first.size(); });  // longest first
      for (auto& t : added_) if (t.first == "<|endoftext|>") pad_id = t.second; }
    if (pad_id < 0) throw std::runtime_error("no <|endoftext|>");
  }
  size_t vocab_size() const { return id2tok_.size(); }
  const std::string& token_bytes(int id) const { return id2tok_.at(id); }

  TokOut encode(const std::string& text) const {
    TokOut out; size_t seg = 0, i = 0, n = text.size();
    while (i < n) {
      const std::pair<std::string, int>* hit = nullptr;
      if (text[i] == '<') { for (auto& t : added_) if (text.compare(i, t.first.size(), t.first) == 0) { hit = &t; break; } }
      if (!hit) { ++i; continue; }
      plain(text.substr(seg, i - seg), out);
      out.ids.push_back(hit->second); out.span.emplace_back((int)out.text.size(), (int)(out.text.size() + hit->first.size())); out.text += hit->first;
      i += hit->first.size(); seg = i; }
    plain(text.substr(seg), out);
    if (out.ids.size() > (size_t)kMaxTokens) { out.ids.resize(kMaxTokens); out.span.resize(kMaxTokens); }
    if (out.ids.empty()) { out.ids.push_back(pad_id); out.span.emplace_back(0, 0); }
    return out; }

  // Tokens overlapping the first occurrence of `target` (fork Magi2SDTokenizer.token_indices). Empty if absent.
  static std::vector<int> token_indices(const TokOut& t, const std::string& target) {
    std::vector<int> r; size_t s = t.text.find(target); if (s == std::string::npos || target.empty()) return r; size_t e = s + target.size();
    for (size_t i = 0; i < t.ids.size(); ++i) { size_t a = t.span[i].first, b = t.span[i].second; if (std::max(a, s) < std::min(b, e)) r.push_back((int)i); }
    return r; }

 private:
  static uint64_t key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }
  // byte-level alphabet of GPT-2 style vocabularies: printable Latin-1 maps to itself, the other bytes to U+0100..
  static const std::vector<int>& cp2byte() {
    static std::vector<int> m = [] { std::vector<int> t(0x144, -1); std::vector<bool> direct(256, false);
      for (int b = '!'; b <= '~'; ++b) direct[b] = true; for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true; for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
      int k = 0; for (int b = 0; b < 256; ++b) { if (direct[b]) t[b] = b; else t[256 + k++] = b; } return t; }();
    return m; }
  static std::string bytes_of(const std::string& tok) {
    auto cps = uni::decode_utf8(tok); std::string b; auto& m = cp2byte();
    for (auto c : cps) { if (c >= m.size() || m[c] < 0) throw std::runtime_error("token outside the byte-level alphabet"); b += (char)m[c]; }
    return b; }

  void bpe(const char* p, int len, int off, TokOut& out) const {
    std::string w(p, len); auto it = cache_.find(w);
    std::vector<int> ids, lens;
    if (it != cache_.end()) { ids = it->second.first; lens = it->second.second; }
    else {
      for (int i = 0; i < len; ++i) { ids.push_back(vocab_.at(std::string(1, p[i]))); lens.push_back(1); }
      while (ids.size() > 1) {
        int best = -1, brank = 1 << 30, bid = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) { auto m = merges_.find(key(ids[i], ids[i + 1])); if (m != merges_.end() && m->second.first < brank) { brank = m->second.first; bid = m->second.second; best = (int)i; } }
        if (best < 0) break;
        int a = ids[best], b = ids[best + 1]; std::vector<int> ni, nl;
        for (size_t i = 0; i < ids.size();) { if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) { ni.push_back(bid); nl.push_back(lens[i] + lens[i + 1]); i += 2; } else { ni.push_back(ids[i]); nl.push_back(lens[i]); ++i; } }
        ids.swap(ni); lens.swap(nl); }
      if (w.size() <= 64 && cache_.size() < 200000) cache_.emplace(w, std::make_pair(ids, lens)); }
    for (size_t i = 0; i < ids.size(); ++i) { out.ids.push_back(ids[i]); out.span.emplace_back(off, off + lens[i]); off += lens[i]; }
  }
  // one text span without added tokens: NFC, CJK isolation, Qwen regex, BPE
  void plain(const std::string& raw, TokOut& out) const {
    if (raw.empty()) return;
    std::vector<uint32_t> cp = uni::nfc(uni::decode_utf8(raw)); const int n = (int)cp.size();
    std::string s; std::vector<int> bo(n + 1); for (int i = 0; i < n; ++i) { bo[i] = (int)s.size(); utf8_put(s, cp[i]); } bo[n] = (int)s.size();
    const int base = (int)out.text.size(); out.text += s;
    auto piece = [&](int a, int b) { bpe(s.data() + bo[a], bo[b] - bo[a], base + bo[a], out); };
    int i = 0;
    while (i < n) {
      if (uni::is_cjk(cp[i])) { piece(i, i + 1); ++i; continue; }
      int e = i; while (e < n && !uni::is_cjk(cp[e])) ++e;
      while (i < e) { int j = match(cp.data(), i, e); piece(i, j); i = j; } }
  }
  static uint32_t fold(uint32_t c) { if (c >= 'A' && c <= 'Z') return c + 32; if (c == 0x17F) return 's'; if (c == 0x212A) return 'k'; return c; }
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+   (ordered alternation, backtracking)
  static int match(const uint32_t* cp, int i, int n) {
    using namespace uni; const uint32_t c = cp[i];
    auto L = [&](int k) { return k < n && is_L(cp[k]); }; auto NL = [&](int k) { return k < n && (cp[k] == '\r' || cp[k] == '\n'); };
    auto other = [&](int k) { return k < n && !is_S(cp[k]) && !is_L(cp[k]) && !is_N(cp[k]); };
    if (c == '\'' && i + 1 < n) { uint32_t a = fold(cp[i + 1]), b = i + 2 < n ? fold(cp[i + 2]) : 0;
      if (a == 's' || a == 't') return i + 2; if (a == 'r' && b == 'e') return i + 3; if (a == 'v' && b == 'e') return i + 3; if (a == 'm') return i + 2; if (a == 'l' && b == 'l') return i + 3; if (a == 'd') return i + 2; }
    if (c != '\r' && c != '\n' && !is_L(c) && !is_N(c) && L(i + 1)) { int j = i + 2; while (L(j)) ++j; return j; }
    if (is_L(c)) { int j = i + 1; while (L(j)) ++j; return j; }
    if (is_N(c)) return i + 1;
    { int k = (c == ' ' && other(i + 1)) ? i + 1 : i; if (other(k)) { int j = k + 1; while (other(j)) ++j; while (NL(j)) ++j; return j; } }
    int e = i; while (e < n && is_S(cp[e])) ++e;
    if (e == i) return i + 1;  // unreachable: every character is a letter, a number, white space or "other"
    for (int t = e - 1; t >= i; --t) if (cp[t] == '\r' || cp[t] == '\n') return t + 1;
    if (e == n) return e;
    if (e - i >= 2) return e - 1;
    return e; }

  std::unordered_map<std::string, int> vocab_; std::vector<std::string> id2tok_;
  std::unordered_map<uint64_t, std::pair<int, int>> merges_; std::vector<std::pair<std::string, int>> added_;
  mutable std::unordered_map<std::string, std::pair<std::vector<int>, std::vector<int>>> cache_;
};
}  // namespace mref
