// Minimal safetensors writer (F32 tensors + string metadata).
#pragma once
#include <cstdio>
#include <map>
#include <string>
#include <vector>
namespace mref {
struct StOut { std::vector<std::pair<std::string, std::pair<std::vector<long>, std::vector<float>>>> t; std::map<std::string, std::string> meta;
  void add(const std::string& n, std::vector<long> shape, const std::vector<float>& v) { t.push_back({n, {shape, v}}); }
  static std::string esc(const std::string& s) { std::string o; for (char c : s) { if (c == '"' || c == '\\') o += '\\'; if (c == '\n') { o += "\\n"; continue; } o += c; } return o; }
  bool save(const std::string& path) const {
    std::string h = "{"; size_t off = 0; bool first = true;
    if (!meta.empty()) { h += "\"__metadata__\":{"; bool f2 = true; for (auto& kv : meta) { if (!f2) h += ","; f2 = false; h += "\"" + esc(kv.first) + "\":\"" + esc(kv.second) + "\""; } h += "}"; first = false; }
    for (auto& e : t) { if (!first) h += ","; first = false; size_t n = e.second.second.size() * 4; h += "\"" + esc(e.first) + "\":{\"dtype\":\"F32\",\"shape\":[";
      for (size_t i = 0; i < e.second.first.size(); ++i) h += (i ? "," : "") + std::to_string(e.second.first[i]); h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + n) + "]}"; off += n; }
    h += "}"; while (h.size() % 8) h += ' ';
    FILE* f = fopen(path.c_str(), "wb"); if (!f) return false; uint64_t hl = h.size(); fwrite(&hl, 8, 1, f); fwrite(h.data(), 1, h.size(), f);
    for (auto& e : t) fwrite(e.second.second.data(), 4, e.second.second.size(), f); fclose(f); return true; } };
}  // namespace mref
