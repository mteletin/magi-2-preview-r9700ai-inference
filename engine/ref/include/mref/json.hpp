// Small general JSON reader: ordered objects, full string escapes (\uXXXX incl. surrogate pairs -> UTF-8), numbers kept
// both as double and as their source text. Enough for tokenizer files, test vectors and structured prompts.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mref {
struct Js {
  enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
  bool b = false; double num = 0; std::string s;  // Str: decoded text; Num: source text
  std::vector<Js> a; std::vector<std::pair<std::string, Js>> o;
  const Js* find(const std::string& k) const { const Js* r = nullptr; for (auto& kv : o) if (kv.first == k) r = &kv.second; return r; }  // last wins, as Python
  bool is_int() const { return t == Num && s.find_first_of(".eEnN") == std::string::npos; }
};
inline void utf8_put(std::string& s, uint32_t c) {
  if (c < 0x80) s += (char)c;
  else if (c < 0x800) { s += (char)(0xC0 | (c >> 6)); s += (char)(0x80 | (c & 63)); }
  else if (c < 0x10000) { s += (char)(0xE0 | (c >> 12)); s += (char)(0x80 | ((c >> 6) & 63)); s += (char)(0x80 | (c & 63)); }
  else { s += (char)(0xF0 | (c >> 18)); s += (char)(0x80 | ((c >> 12) & 63)); s += (char)(0x80 | ((c >> 6) & 63)); s += (char)(0x80 | (c & 63)); }
}
struct JsParser {
  const char* p; const char* e;
  [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m); }
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
  uint32_t hex4() { if (e - p < 4) fail("bad \\u"); uint32_t v = 0; for (int i = 0; i < 4; ++i) { char c = *p++; v = v * 16 + (c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : (fail("bad hex"), 0)); } return v; }
  std::string str() {
    std::string s; ++p;
    while (true) {
      if (p >= e) fail("unterminated string");
      char c = *p++;
      if (c == '"') break;
      if (c != '\\') { s += c; continue; }
      if (p >= e) fail("bad escape");
      c = *p++;
      switch (c) {
        case 'n': s += '\n'; break; case 't': s += '\t'; break; case 'r': s += '\r'; break; case 'b': s += '\b'; break; case 'f': s += '\f'; break;
        case 'u': { uint32_t u = hex4();
          if (u >= 0xD800 && u < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') { const char* save = p; p += 2; uint32_t lo = hex4(); if (lo >= 0xDC00 && lo < 0xE000) u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00); else p = save; }
          utf8_put(s, u); break; }
        default: s += c; }
    }
    return s; }
  Js val() {
    ws(); if (p >= e) fail("unexpected end"); Js j;
    if (*p == '{') { j.t = Js::Obj; ++p; ws(); if (p < e && *p == '}') { ++p; return j; }
      while (true) { ws(); if (p >= e || *p != '"') fail("expected key"); auto k = str(); ws(); if (p >= e || *p != ':') fail("expected :"); ++p; j.o.emplace_back(std::move(k), val()); ws();
        if (p < e && *p == ',') { ++p; continue; } if (p < e && *p == '}') { ++p; break; } fail("expected , or }"); } }
    else if (*p == '[') { j.t = Js::Arr; ++p; ws(); if (p < e && *p == ']') { ++p; return j; }
      while (true) { j.a.push_back(val()); ws(); if (p < e && *p == ',') { ++p; continue; } if (p < e && *p == ']') { ++p; break; } fail("expected , or ]"); } }
    else if (*p == '"') { j.t = Js::Str; j.s = str(); }
    else if (e - p >= 4 && !strncmp(p, "null", 4)) { p += 4; }
    else if (e - p >= 4 && !strncmp(p, "true", 4)) { p += 4; j.t = Js::Bool; j.b = true; }
    else if (e - p >= 5 && !strncmp(p, "false", 5)) { p += 5; j.t = Js::Bool; }
    else { const char* q = p; if (q < e && *q == '-') ++q; if (q >= e || !((*q >= '0' && *q <= '9'))) fail("bad token");
      while (q < e && ((*q >= '0' && *q <= '9') || *q == '.' || *q == 'e' || *q == 'E' || *q == '+' || *q == '-')) ++q;
      j.t = Js::Num; j.s.assign(p, q); j.num = strtod(j.s.c_str(), nullptr); p = q; }
    return j; }
};
// Whole-document parse (trailing non-space text is an error, as in Python's json.loads).
inline Js parse_js(const std::string& text) { JsParser jp{text.data(), text.data() + text.size()}; Js j = jp.val(); jp.ws(); if (jp.p != jp.e) throw std::runtime_error("json: trailing data"); return j; }
// JSON text out: a string literal, and a compact dump of a parsed value (numbers keep their source text)
inline std::string jstr(const std::string& v) { std::string o = "\""; char b[8];
  for (unsigned char c : v) { switch (c) { case '"': o += "\\\""; break; case '\\': o += "\\\\"; break; case '\n': o += "\\n"; break; case '\r': o += "\\r"; break; case '\t': o += "\\t"; break;
      default: if (c < 0x20) { snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o += (char)c; } }
  return o + "\""; }
inline std::string to_json(const Js& v) {
  switch (v.t) { case Js::Null: return "null"; case Js::Bool: return v.b ? "true" : "false"; case Js::Num: return v.s.empty() ? "0" : v.s; case Js::Str: return jstr(v.s);
    case Js::Arr: { std::string o = "["; for (size_t i = 0; i < v.a.size(); ++i) { if (i) o += ","; o += to_json(v.a[i]); } return o + "]"; }
    default: { std::string o = "{"; for (size_t i = 0; i < v.o.size(); ++i) { if (i) o += ","; o += jstr(v.o[i].first) + ":" + to_json(v.o[i].second); } return o + "}"; } } }
inline std::string read_file(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb"); if (!f) throw std::runtime_error("cannot open " + path);
  std::string s; char buf[1 << 16]; size_t r; while ((r = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, r); fclose(f); return s; }
}  // namespace mref
