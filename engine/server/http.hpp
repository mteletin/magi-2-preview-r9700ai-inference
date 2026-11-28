// Minimal HTTP/1.1 + WebSocket server for the MAGI-2 daemon: POSIX sockets, one thread per connection, no dependencies.
// Covers what the job API needs: keep-alive, Content-Length and chunked request bodies, "Expect: 100-continue",
// multipart/form-data uploads, file responses, and RFC 6455 text frames server -> client (with ping/close handling).
// It is meant for a trusted LAN; it has size limits but no TLS and no authentication of its own.
#pragma once
#include <arpa/inet.h>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace srv {
inline std::string lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }
inline std::string url_decode(const std::string& s) { std::string o; for (size_t i = 0; i < s.size(); ++i) { if (s[i] == '+') o += ' '; else if (s[i] == '%' && i + 2 < s.size() && isxdigit((unsigned char)s[i + 1]) && isxdigit((unsigned char)s[i + 2])) { o += (char)strtol(s.substr(i + 1, 2).c_str(), nullptr, 16); i += 2; } else o += s[i]; } return o; }
inline std::string sha1(const std::string& in) {   // raw 20 bytes
  uint32_t h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0}; std::string m = in; const uint64_t bits = (uint64_t)in.size() * 8; m += (char)0x80; while (m.size() % 64 != 56) m += (char)0; for (int i = 7; i >= 0; --i) m += (char)(bits >> (i * 8));
  auto rol = [](uint32_t v, int n) { return (v << n) | (v >> (32 - n)); };
  for (size_t o = 0; o < m.size(); o += 64) { uint32_t w[80]; for (int i = 0; i < 16; ++i) w[i] = ((uint32_t)(uint8_t)m[o + 4 * i] << 24) | ((uint32_t)(uint8_t)m[o + 4 * i + 1] << 16) | ((uint32_t)(uint8_t)m[o + 4 * i + 2] << 8) | (uint8_t)m[o + 4 * i + 3];
    for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; ++i) { uint32_t f, k; if (i < 20) { f = (b & c) | (~b & d); k = 0x5A827999; } else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1; } else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDC; } else { f = b ^ c ^ d; k = 0xCA62C1D6; }
      const uint32_t t = rol(a, 5) + f + e + k + w[i]; e = d; d = c; c = rol(b, 30); b = a; a = t; }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; }
  std::string out; for (int i = 0; i < 5; ++i) for (int j = 3; j >= 0; --j) out += (char)(h[i] >> (j * 8)); return out; }
inline std::string b64(const std::string& in) { static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; std::string o;
  for (size_t i = 0; i < in.size(); i += 3) { const uint32_t n = ((uint8_t)in[i] << 16) | (i + 1 < in.size() ? (uint8_t)in[i + 1] << 8 : 0) | (i + 2 < in.size() ? (uint8_t)in[i + 2] : 0);
    o += T[n >> 18]; o += T[(n >> 12) & 63]; o += i + 1 < in.size() ? T[(n >> 6) & 63] : '='; o += i + 2 < in.size() ? T[n & 63] : '='; } return o; }

struct Part { std::string name, filename, data; };
struct Request {
  std::string method, path, body, remote; std::map<std::string, std::string> hdr, q;   // header names lower-cased, query decoded
  std::string header(const std::string& k) const { auto it = hdr.find(k); return it == hdr.end() ? "" : it->second; }
  std::string param(const std::string& k, const std::string& def = "") const { auto it = q.find(k); return it == q.end() ? def : it->second; }
  std::vector<Part> multipart() const { std::vector<Part> parts; const std::string ct = header("content-type"); size_t b = ct.find("boundary="); if (b == std::string::npos) return parts;
    std::string bd = ct.substr(b + 9); if (!bd.empty() && bd[0] == '"') bd = bd.substr(1, bd.find('"', 1) - 1); else bd = bd.substr(0, bd.find(';')); const std::string delim = "--" + bd;
    size_t p = body.find(delim); while (p != std::string::npos) { p += delim.size(); if (body.compare(p, 2, "--") == 0) break; p = body.find("\r\n", p); if (p == std::string::npos) break; p += 2;
      const size_t he = body.find("\r\n\r\n", p); if (he == std::string::npos) break; const std::string head = body.substr(p, he - p); const size_t next = body.find("\r\n" + delim, he + 4); if (next == std::string::npos) break;
      Part part; auto field = [&](const char* key) { std::string k = std::string(key) + "=\""; size_t a = head.find(k); if (a == std::string::npos) return std::string(); a += k.size(); return head.substr(a, head.find('"', a) - a); };
      part.name = field(" name"); part.filename = field("filename"); part.data = body.substr(he + 4, next - he - 4); parts.push_back(std::move(part)); p = next + 2; }
    return parts; }
};
struct Response { int status = 200; std::string type = "application/json", body, file;
  void json(int st, const std::string& b) { status = st; type = "application/json"; body = b; }
  void error(int st, const std::string& msg) { std::string m; for (char c : msg) { if (c == '"' || c == '\\') m += '\\'; if ((unsigned char)c >= 0x20) m += c; } json(st, "{\"error\":\"" + m + "\"}"); } };

struct WsConn { int fd; std::mutex m; std::atomic<bool> open{true}; std::string client;
  bool frame(int opcode, const std::string& payload) { std::lock_guard<std::mutex> l(m); if (!open) return false; std::string f; f += (char)(0x80 | opcode); const size_t n = payload.size();
    if (n < 126) f += (char)n; else if (n < 65536) { f += (char)126; f += (char)(n >> 8); f += (char)n; } else { f += (char)127; for (int i = 7; i >= 0; --i) f += (char)((uint64_t)n >> (i * 8)); }
    f += payload; size_t o = 0; while (o < f.size()) { const ssize_t w = ::send(fd, f.data() + o, f.size() - o, MSG_NOSIGNAL); if (w <= 0) { open = false; return false; } o += (size_t)w; } return true; }
  bool send_text(const std::string& s) { return frame(1, s); } };

class Server {
 public:
  using Handler = std::function<void(const Request&, Response&)>;
  // exact path, or a prefix when `prefix` is set (the handler sees the full path)
  void on(const std::string& method, const std::string& path, Handler h, bool prefix = false) { routes_.push_back({method, path, prefix, std::move(h)}); }
  std::function<void(const Request&, std::shared_ptr<WsConn>)> ws_open; std::function<void(std::shared_ptr<WsConn>)> ws_close; std::string ws_path = "/ws";
  size_t max_body = 256u << 20;

  bool serve(int port) { signal(SIGPIPE, SIG_IGN); lfd_ = ::socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(lfd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_ANY); a.sin_port = htons((uint16_t)port);
    if (::bind(lfd_, (sockaddr*)&a, sizeof a) != 0 || ::listen(lfd_, 64) != 0) { perror("bind/listen"); return false; }
    while (!stop_) { sockaddr_in c{}; socklen_t cl = sizeof c; const int fd = ::accept(lfd_, (sockaddr*)&c, &cl); if (fd < 0) { if (stop_) break; continue; }
      if (active_ >= 256) { ::close(fd); continue; }
      char ip[64]; inet_ntop(AF_INET, &c.sin_addr, ip, sizeof ip); ++active_; std::thread([this, fd, r = std::string(ip)] { handle(fd, r); ::close(fd); --active_; }).detach(); }
    return true; }
  void stop() { stop_ = true; if (lfd_ >= 0) { ::shutdown(lfd_, SHUT_RDWR); ::close(lfd_); } }

 private:
  struct Route { std::string method, path; bool prefix; Handler h; };
  std::vector<Route> routes_; int lfd_ = -1; std::atomic<bool> stop_{false}; std::atomic<int> active_{0};
  struct Rd { int fd; std::string buf;
    bool fill() { char t[65536]; const ssize_t n = ::recv(fd, t, sizeof t, 0); if (n <= 0) return false; buf.append(t, (size_t)n); return true; }
    bool until(const char* d, std::string& out, size_t limit) { size_t p; while ((p = buf.find(d)) == std::string::npos) { if (buf.size() > limit || !fill()) return false; } out = buf.substr(0, p); buf.erase(0, p + strlen(d)); return true; }
    bool exact(size_t n, std::string& out) { while (buf.size() < n) if (!fill()) return false; out.append(buf, 0, n); buf.erase(0, n); return true; } };
  static bool send_all(int fd, const char* p, size_t n) { while (n) { const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL); if (w <= 0) return false; p += w; n -= (size_t)w; } return true; }
  static const char* reason(int s) { switch (s) { case 200: return "OK"; case 202: return "Accepted"; case 400: return "Bad Request"; case 401: return "Unauthorized"; case 404: return "Not Found"; case 405: return "Method Not Allowed"; case 409: return "Conflict"; case 413: return "Payload Too Large"; case 429: return "Too Many Requests"; case 500: return "Internal Server Error"; case 503: return "Service Unavailable"; default: return "Status"; } }
  static const char* mime(const std::string& f) { auto ends = [&](const char* e) { const size_t n = strlen(e); return f.size() >= n && lower(f.substr(f.size() - n)) == e; };
    return ends(".mp4") ? "video/mp4" : ends(".wav") ? "audio/wav" : ends(".png") ? "image/png" : (ends(".jpg") || ends(".jpeg")) ? "image/jpeg" : ends(".webp") ? "image/webp" : ends(".json") ? "application/json" : "application/octet-stream"; }

  void handle(int fd, const std::string& remote) {
    int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); timeval rt{120, 0}, wt{600, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof rt); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wt, sizeof wt);
    Rd rd{fd, {}};
    while (true) { std::string head; if (!rd.until("\r\n\r\n", head, 65536)) return;
      Request rq; rq.remote = remote; size_t le = head.find("\r\n"); const std::string line = head.substr(0, le); const size_t s1 = line.find(' '), s2 = line.rfind(' '); if (s1 == std::string::npos || s2 <= s1) return;
      rq.method = line.substr(0, s1); std::string target = line.substr(s1 + 1, s2 - s1 - 1); const bool http10 = line.substr(s2 + 1) == "HTTP/1.0";
      const size_t qm = target.find('?'); rq.path = url_decode(target.substr(0, qm));
      if (qm != std::string::npos) { std::string qs = target.substr(qm + 1); size_t p = 0; while (p <= qs.size()) { size_t e = qs.find('&', p); if (e == std::string::npos) e = qs.size(); const std::string kv = qs.substr(p, e - p); const size_t eq = kv.find('='); if (!kv.empty()) rq.q[url_decode(kv.substr(0, eq))] = eq == std::string::npos ? "" : url_decode(kv.substr(eq + 1)); p = e + 1; } }
      while (le != std::string::npos) { const size_t s = le + 2; le = head.find("\r\n", s); const std::string h = head.substr(s, le == std::string::npos ? std::string::npos : le - s); const size_t c = h.find(':'); if (c == std::string::npos) continue; size_t v = c + 1; while (v < h.size() && h[v] == ' ') ++v; rq.hdr[lower(h.substr(0, c))] = h.substr(v); }
      // WebSocket upgrade
      if (lower(rq.header("upgrade")) == "websocket" && rq.path == ws_path) { const std::string acc = b64(sha1(rq.header("sec-websocket-key") + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"));
        const std::string rs = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + acc + "\r\n\r\n"; if (!send_all(fd, rs.data(), rs.size())) return;
        timeval none{0, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &none, sizeof none); auto ws = std::make_shared<WsConn>(); ws->fd = fd; if (ws_open) ws_open(rq, ws);
        while (true) { std::string h2; if (!rd.exact(2, h2)) break; const int op = h2[0] & 0x0F; const bool masked = h2[1] & 0x80; uint64_t n = h2[1] & 0x7F; std::string ext;
          if (n == 126) { if (!rd.exact(2, ext)) break; n = ((uint8_t)ext[0] << 8) | (uint8_t)ext[1]; } else if (n == 127) { if (!rd.exact(8, ext)) break; n = 0; for (int i = 0; i < 8; ++i) n = (n << 8) | (uint8_t)ext[i]; }
          if (n > (1u << 20)) break; std::string mask, pl; if (masked && !rd.exact(4, mask)) break; if (!rd.exact((size_t)n, pl)) break; if (masked) for (size_t i = 0; i < pl.size(); ++i) pl[i] ^= mask[i & 3];
          if (op == 8) { ws->frame(8, ""); break; } if (op == 9) ws->frame(10, pl); }
        ws->open = false; if (ws_close) ws_close(ws); return; }
      // body
      if (lower(rq.header("expect")) == "100-continue") { const char* c = "HTTP/1.1 100 Continue\r\n\r\n"; if (!send_all(fd, c, strlen(c))) return; }
      bool too_big = false;
      if (lower(rq.header("transfer-encoding")).find("chunked") != std::string::npos) { while (true) { std::string sz; if (!rd.until("\r\n", sz, 1024)) return; const size_t n = strtoul(sz.c_str(), nullptr, 16); if (n == 0) { std::string t; while (rd.until("\r\n", t, 8192) && !t.empty()) {} break; }
          if (rq.body.size() + n > max_body) { too_big = true; break; } if (!rd.exact(n, rq.body)) return; std::string crlf; if (!rd.exact(2, crlf)) return; } }
      else if (!rq.header("content-length").empty()) { const size_t n = strtoull(rq.header("content-length").c_str(), nullptr, 10); if (n > max_body) too_big = true; else if (!rd.exact(n, rq.body)) return; }
      Response rs; bool found = false;
      if (too_big) rs.error(413, "request body too large");
      else { for (auto& r : routes_) if (r.method == rq.method && (r.prefix ? rq.path.compare(0, r.path.size(), r.path) == 0 : rq.path == r.path)) { found = true; try { r.h(rq, rs); } catch (const std::exception& e) { rs = Response(); rs.error(500, e.what()); } break; }
        if (!found) rs.error(404, "no such endpoint"); }
      const bool close = too_big || http10 || lower(rq.header("connection")) == "close";
      if (!rs.file.empty()) { const int f = ::open(rs.file.c_str(), O_RDONLY); struct stat st; if (f < 0 || fstat(f, &st) != 0 || !S_ISREG(st.st_mode)) { if (f >= 0) ::close(f); rs = Response(); rs.error(404, "file not found"); }
        else { const std::string h = "HTTP/1.1 200 OK\r\nContent-Type: " + std::string(mime(rs.file)) + "\r\nContent-Length: " + std::to_string((long long)st.st_size) + "\r\nConnection: " + (close ? "close" : "keep-alive") + "\r\n\r\n";
          bool ok = send_all(fd, h.data(), h.size()); std::vector<char> buf(1 << 20); ssize_t n; while (ok && (n = ::read(f, buf.data(), buf.size())) > 0) ok = send_all(fd, buf.data(), (size_t)n); ::close(f); if (!ok || close) return; continue; } }
      const std::string h = "HTTP/1.1 " + std::to_string(rs.status) + " " + reason(rs.status) + "\r\nContent-Type: " + rs.type + "\r\nContent-Length: " + std::to_string(rs.body.size()) + "\r\nConnection: " + (close ? "close" : "keep-alive") + "\r\n\r\n";
      if (!send_all(fd, h.data(), h.size()) || !send_all(fd, rs.body.data(), rs.body.size()) || close) return; }
  }
};
}  // namespace srv
