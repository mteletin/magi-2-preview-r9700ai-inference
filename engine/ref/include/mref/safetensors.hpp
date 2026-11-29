// Minimal read-only safetensors (+ sharded index) reader via mmap. No dependencies.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace mref {

struct Json {  // tiny JSON value, enough for safetensors headers and index files
  enum T { Null, Num, Str, Arr, Obj } t = Null;
  double num = 0; std::string str; std::vector<Json> arr; std::vector<std::pair<std::string, Json>> obj;
  const Json* find(const std::string& k) const { for (auto& kv : obj) if (kv.first == k) return &kv.second; return nullptr; }
};
struct JsonParser {
  const char* p; const char* e;
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
  std::string str() {
    std::string s; ++p;
    while (p < e && *p != '"') { if (*p == '\\' && p + 1 < e) { ++p; char c = *p; s += c == 'n' ? '\n' : c == 't' ? '\t' : c; } else s += *p; ++p; }
    ++p; return s; }
  Json val() {
    ws(); Json j;
    if (*p == '{') { j.t = Json::Obj; ++p; ws(); while (*p != '}') { ws(); auto k = str(); ws(); ++p; auto v = val(); j.obj.emplace_back(k, std::move(v)); ws(); if (*p == ',') ++p; ws(); } ++p; }
    else if (*p == '[') { j.t = Json::Arr; ++p; ws(); while (*p != ']') { j.arr.push_back(val()); ws(); if (*p == ',') ++p; ws(); } ++p; }
    else if (*p == '"') { j.t = Json::Str; j.str = str(); }
    else if (!strncmp(p, "null", 4)) { p += 4; }
    else if (!strncmp(p, "true", 4)) { p += 4; j.t = Json::Num; j.num = 1; }
    else if (!strncmp(p, "false", 5)) { p += 5; j.t = Json::Num; }
    else { char* q; j.t = Json::Num; j.num = strtod(p, &q); if (q == p) throw std::runtime_error("json: bad token"); p = q; }
    return j; }
};
inline Json parse_json(const char* b, size_t n) { JsonParser jp{b, b + n}; return jp.val(); }

struct Tensor {
  std::string name, dtype; std::vector<int64_t> shape; const uint8_t* data = nullptr; size_t bytes = 0;
  int64_t numel() const { int64_t n = 1; for (auto s : shape) n *= s; return n; }
};

class SafetensorsFile {
 public:
  explicit SafetensorsFile(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY); if (fd_ < 0) throw std::runtime_error("open " + path);
    struct stat st; fstat(fd_, &st); size_ = st.st_size;
    map_ = (const uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (map_ == MAP_FAILED) throw std::runtime_error("mmap " + path);
    uint64_t n; memcpy(&n, map_, 8);
    Json h = parse_json((const char*)map_ + 8, n);
    const uint8_t* base = map_ + 8 + n;
    for (auto& kv : h.obj) {
      if (kv.first == "__metadata__") { for (auto& m : kv.second.obj) meta[m.first] = m.second.str; continue; }
      Tensor t; t.name = kv.first; t.dtype = kv.second.find("dtype")->str;
      for (auto& d : kv.second.find("shape")->arr) t.shape.push_back((int64_t)d.num);
      auto& o = kv.second.find("data_offsets")->arr; size_t a = (size_t)o[0].num, b = (size_t)o[1].num;
      t.data = base + a; t.bytes = b - a; tensors[t.name] = t; }
  }
  ~SafetensorsFile() { if (map_ && map_ != MAP_FAILED) munmap((void*)map_, size_); if (fd_ >= 0) ::close(fd_); }
  SafetensorsFile(const SafetensorsFile&) = delete; SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  std::map<std::string, Tensor> tensors; std::map<std::string, std::string> meta;
 private:
  int fd_ = -1; size_t size_ = 0; const uint8_t* map_ = nullptr;
};

// A sharded checkpoint: <dir>/<prefix>.safetensors.index.json + shard files. Shards open lazily.
class Checkpoint {
 public:
  Checkpoint(const std::string& dir, const std::string& index_json) : dir_(dir) {
    FILE* f = fopen((dir + "/" + index_json).c_str(), "rb"); if (!f) throw std::runtime_error("index not found");
    std::string s; char buf[65536]; size_t r; while ((r = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, r); fclose(f);
    Json j = parse_json(s.data(), s.size());
    for (auto& kv : j.find("weight_map")->obj) map_[kv.first] = kv.second.str;
  }
  // one unsharded .safetensors file as a checkpoint
  explicit Checkpoint(const std::string& file) {
    const size_t sl = file.rfind('/'); dir_ = sl == std::string::npos ? "." : file.substr(0, sl); const std::string base = sl == std::string::npos ? file : file.substr(sl + 1);
    auto sf = std::make_unique<SafetensorsFile>(file); for (auto& kv : sf->tensors) map_[kv.first] = base; meta = sf->meta; files_[base] = std::move(sf);
  }
  std::map<std::string, std::string> meta;   // header metadata (single-file checkpoints)
  bool has(const std::string& n) const { return map_.count(n) > 0; }
  const Tensor& get(const std::string& n) {
    auto it = map_.find(n); if (it == map_.end()) throw std::runtime_error("no tensor " + n);
    auto& sf = files_[it->second]; if (!sf) sf = std::make_unique<SafetensorsFile>(dir_ + "/" + it->second);
    return sf->tensors.at(n); }
  std::vector<std::string> names() const { std::vector<std::string> v; for (auto& kv : map_) v.push_back(kv.first); return v; }
 private:
  std::string dir_; std::map<std::string, std::string> map_; std::map<std::string, std::unique_ptr<SafetensorsFile>> files_;
};
}  // namespace mref
