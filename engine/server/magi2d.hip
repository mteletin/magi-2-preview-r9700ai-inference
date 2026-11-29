// magi2d - the MAGI-2 job server for this box (4 GPUs = one worker).
//
// One process keeps everything resident and runs one job at a time:
//   prompt -> text features (our Qwen3.5 encoder, CPU) -> [reference images -> latents (our Wan 2.2 image encoder, CPU)] ->
//   100 sampler steps on the four GPUs (engine4) -> latents -> [refiner: 1080p latents, 5 steps on the four GPUs] ->
//   frames (our decoder, four GPUs) + waveform (our decoder, CPU) -> MP4 (written here).
// Two API surfaces on one port, over the same scheduler:
//   * native  /api/v1/...   jobs with a user id and free-form metadata, a queue with per-user round robin (users are
//                           interleaved, one job per user per round), job listing, cancel, status.
//   * ComfyUI subset        exactly the calls the Mobvision dispatcher makes (docs/api-contract-mobvision.md): /prompt, /queue,
//                           /ws progress, /history, /view, /upload/image, /interrupt, /mobvision/cleanup, /gpu_temps.
//                           A prompt posted while another job runs is queued, as in ComfyUI.
// The decoders are native too: video on the four GPUs (hip/rt/vdec.hpp), audio on the CPU in fp32 while the video decodes
// (mref/audio_vae.hpp + resample.hpp). The MP4 is written here as well (encode.hpp: our container writer and colour conversion,
// x264 and FFmpeg's AAC encoder linked statically). Reference images are read here too: our PNG and JPEG decoders, Pillow's
// Lanczos arithmetic and the Wan 2.2 image encoder in fp32 on the CPU (mref/imgfile.hpp, image.hpp, wan_enc.hpp).
// Linking (build.sh): the parallel loops are `#pragma omp`, served by our own thread run-time (engine/rt/threads.cpp) instead of
// the OpenMP library; the C++ runtime is static. The binary needs libc, libm and the ROCm runtime; scripts/build_runtime_image.sh
// makes the 277 MB image with exactly those libraries.
// No Python runs in the default configuration. vae_worker.py (the fork's PyTorch / Pillow / PyAV paths in a child process) is
// started only when an option asks for one of the earlier paths (--ref-encoder torch, --video-decoder torch, --audio-decoder
// torch, --muxer pyav); that needs the magi2-oracle image.
//
// usage: magi2d --ckpt <diffusion_models dir> --te <qwen3.5 int8 .safetensors> --wan-vae <f> --turbo-vae <f> --audio-vae <f>
//               [--refiner <refiner .safetensors>] [--port 8192] [--root /root/magi2/server] [--gpus 0,1,2,3] [--vae-gpu 3] [--tok <dir>] [--neg-file <txt>]
//               [--token-file <path>] [--python <exe>] [--worker <vae_worker.py>] [--ref-encoder native|torch] [--video-decoder native|torch] [--audio-decoder native|torch] [--muxer native|pyav] [--aac-kbps 256] [--crf 23] [--shm /dev/shm]
// test switches (environment): MAGI2D_DUMP_REFS=<dir> writes the reference rows the engine receives for each job; MAGI2_VAE_CPU=1 makes the side-process compute on the CPU.
#include "../hip/rt/engine4.hpp"
#include "../hip/rt/sampler.hpp"
#include "../hip/rt/refine.hpp"
#include "../hip/rt/vdec.hpp"
#include "encode.hpp"
#include "http.hpp"
#include "mref/audio_vae.hpp"
#include "mref/imgfile.hpp"
#include "mref/wan_enc.hpp"
#include "mref/json.hpp"
#include "mref/magi2_prompt.hpp"
#include "mref/qwen35.hpp"
#include "mref/qwen_tok.hpp"
#include "mref/resample.hpp"
#include "mref/st_write.hpp"
#include <climits>
#include <cmath>
#include <cstdarg>
#include <deque>
#include <dirent.h>
#include <poll.h>
#include <random>
#include <sys/wait.h>
using namespace m2;
using mref::Js; using mref::jstr;

// ---------------------------------------------------------------------------------------------------- small helpers
static double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
static void logf(const char* fmt, ...) { char ts[32]; time_t t = time(nullptr); strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t)); fprintf(stdout, "%s magi2d: ", ts); va_list ap; va_start(ap, fmt); vfprintf(stdout, fmt, ap); va_end(ap); fputc('\n', stdout); fflush(stdout); }
static std::string uuid4() { static std::mutex m; static std::mt19937_64 rg(std::random_device{}() ^ (uint64_t)(wall() * 1e6)); std::lock_guard<std::mutex> l(m); uint64_t a = rg(), b = rg(); a = (a & 0xFFFFFFFFFFFF0FFFull) | 0x4000ull; b = (b & 0x3FFFFFFFFFFFFFFFull) | 0x8000000000000000ull;
  char s[40]; snprintf(s, sizeof s, "%08x-%04x-%04x-%04x-%012llx", (unsigned)(a >> 32), (unsigned)((a >> 16) & 0xFFFF), (unsigned)(a & 0xFFFF), (unsigned)(b >> 48), (unsigned long long)(b & 0xFFFFFFFFFFFFull)); return s; }
static bool is_file(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode); }
static bool is_dir(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode); }
static void mkdirs(const std::string& p) { for (size_t i = 1; i <= p.size(); ++i) if (i == p.size() || p[i] == '/') mkdir(p.substr(0, i).c_str(), 0755); }
static std::string slurp(const std::string& p) { FILE* f = fopen(p.c_str(), "rb"); if (!f) return ""; std::string s; char b[65536]; size_t r; while ((r = fread(b, 1, sizeof b, f)) > 0) s.append(b, r); fclose(f); return s; }
static std::string trim(std::string s) { while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back(); size_t a = 0; while (a < s.size() && isspace((unsigned char)s[a])) ++a; return s.substr(a); }
static bool write_atomic(const std::string& p, const std::string& data) { const std::string t = p + ".tmp"; FILE* f = fopen(t.c_str(), "wb"); if (!f) return false; const bool ok = fwrite(data.data(), 1, data.size(), f) == data.size(); fclose(f); return ok && rename(t.c_str(), p.c_str()) == 0; }
// A relative path made of plain components: no "..", no empty or hidden components, no control characters or backslashes.
static bool safe_rel(const std::string& p) { if (p.empty() || p[0] == '/' || p.size() > 512) return false; size_t s = 0;
  while (s <= p.size()) { size_t e = p.find('/', s); if (e == std::string::npos) e = p.size(); const std::string c = p.substr(s, e - s); if (c.empty() || c[0] == '.') return false; for (unsigned char ch : c) if (ch < 0x20 || ch == '\\' || ch == 0x7F) return false; s = e + 1; } return true; }
static bool is_hex32(const std::string& s) { if (s.size() != 32) return false; for (char c : s) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false; return true; }
static std::string num(double v, int dec = 3) { char b[64]; snprintf(b, sizeof b, "%.*f", dec, v); return b; }

// ---------------------------------------------------------------------------------------------------- configuration
struct Cfg { int port = 8192, devs[NR] = {0, 1, 2, 3}, vae_gpu = 3, max_queue = 64, max_per_user = 16, keep_history = 500; std::string gpus = "0,1,2,3";
  std::string root = "/root/magi2/server", ckpt, te, tok = "/root/magi2/engine/assets/qwen35_tokenizer", neg_file = "/root/magi2/oracle/negative_prompt.txt", token_file = "/root/comfy/custom_nodes/.mobvision_token",
              python = "/opt/venv/bin/python3", worker = "/root/magi2/engine/server/vae_worker.py", wan_vae, turbo_vae, audio_vae, fork = "/src/fork", refiner, ref_encoder = "native", video_decoder = "native", audio_decoder = "native", muxer = "native", shm = "/dev/shm"; int aac_kbps = 256, crf = 23;
  bool needs_worker() const { return ref_encoder != "native" || video_decoder != "native" || audio_decoder != "native" || muxer != "native"; } };   // the Python side-process
static Cfg cfg;
static const char* kVersion = "magi2d 0.8";
static const long kMaxClipRows = 57344, kMaxVideoRows = 70000;   // clip alone (896x512, 10 s) and clip + reference rows (a 896x512 reference has 1,792)
static const long kMaxRefineRows = 514080;   // refined clip: 1920x1088 for 10 s (63 x 68 x 120 latent positions)

// ---------------------------------------------------------------------------------------------------- text encoder (CPU)
struct TextOut { VF feats; long T = 0; std::vector<VF> fig; std::vector<std::string> warn; std::string text; };
struct TextEnc { mref::Qwen35 M; mref::QwenTok tok; std::mutex m;
  TextEnc(const std::string& te, const std::string& tokdir) : M(te), tok(tokdir) {}
  // nfig reference images; hint: always (SandAI's pipeline) | auto | never. See docs/api-contract-mobvision.md.
  TextOut encode(std::string text, int nfig, const std::string& hint) { std::lock_guard<std::mutex> l(m); TextOut o;
    bool add = nfig > 0 && (hint == "always" || (hint == "auto" && nfig == 1 && text.find("<Figure") == std::string::npos));
    if (nfig > 0 && hint == "auto" && !add && text.find("<Figure 1>") == std::string::npos) add = true;   // Figure 1 must be addressed or it conditions nothing
    if (add) text = mref::magi2_reference_hint(text);
    o.text = mref::magi2_normalize_prompt(text); mref::TokOut t = tok.encode(o.text); o.T = (long)t.ids.size(); o.feats = M.forward(t.ids, 61); const long H = mref::Qwen35::kHidden;
    for (int k = 1; k <= nfig; ++k) { const std::string target = "<Figure " + std::to_string(k) + ">"; auto idx = mref::QwenTok::token_indices(t, target); VF v(H, 0.0f);
      for (int i : idx) for (long c = 0; c < H; ++c) v[c] += o.feats[(long)i * H + c] / (float)idx.size();
      for (auto& f : v) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); u &= 0xFFFF0000u; memcpy(&f, &u, 4); }   // stored in bf16 by the pipeline
      if (idx.empty()) o.warn.push_back("image " + std::to_string(k) + " is not addressed: the prompt has no \"" + target + "\", so this image does not condition the clip");
      o.fig.push_back(std::move(v)); }
    return o; } };

// ---------------------------------------------------------------------------------------------------- VAE side-process
struct VaeWorker { pid_t pid = -1; int to = -1, from = -1; std::mutex m; std::string rbuf;
  // fork + exec with everything prepared beforehand (the parent is multi-threaded once the engine runs)
  void start() { std::vector<std::string> env; for (char** e = environ; *e; ++e) if (strncmp(*e, "HIP_VISIBLE_DEVICES=", 20) && strncmp(*e, "MAGI2_", 6)) env.push_back(*e);
    env.push_back("HIP_VISIBLE_DEVICES=" + std::to_string(cfg.vae_gpu)); env.push_back("MAGI2_WAN_VAE=" + cfg.wan_vae); env.push_back("MAGI2_TURBO_VAE=" + cfg.turbo_vae); env.push_back("MAGI2_AUDIO_VAE=" + cfg.audio_vae); env.push_back("MAGI2_FORK=" + cfg.fork); if (const char* v = getenv("MAGI2_VAE_CPU")) env.push_back(std::string("MAGI2_VAE_CPU=") + v);   // "1": the side-process computes on the CPU
    std::vector<char*> envp; for (auto& s : env) envp.push_back((char*)s.c_str()); envp.push_back(nullptr); char* argv[] = {(char*)cfg.python.c_str(), (char*)cfg.worker.c_str(), nullptr};
    int in[2], out[2]; if (pipe(in) || pipe(out)) throw std::runtime_error("pipe failed");
    pid = fork(); if (pid < 0) throw std::runtime_error("fork failed");
    if (pid == 0) { dup2(in[0], 0); dup2(out[1], 1); close(in[0]); close(in[1]); close(out[0]); close(out[1]); execve(argv[0], argv, envp.data()); _exit(127); }
    close(in[0]); close(out[1]); to = in[1]; from = out[0]; rbuf.clear(); }
  void stop() { if (pid > 0) { if (to >= 0) close(to); if (from >= 0) close(from); kill(pid, SIGTERM); waitpid(pid, nullptr, 0); pid = -1; to = from = -1; } }
  bool alive() { if (pid <= 0) return false; int st; if (waitpid(pid, &st, WNOHANG) == pid) { pid = -1; close(to); close(from); to = from = -1; return false; } return true; }
  // one request, one reply line; throws with the worker's error text
  Js call(const std::string& json, int timeout_s) { std::lock_guard<std::mutex> l(m); if (!alive()) { logf("VAE worker is not running, starting it"); start(); }
    const std::string line = json + "\n"; size_t o = 0; while (o < line.size()) { const ssize_t w = write(to, line.data() + o, line.size() - o); if (w <= 0) throw std::runtime_error("VAE worker: write failed"); o += (size_t)w; }
    const double t_end = wall() + timeout_s; size_t nl;
    while ((nl = rbuf.find('\n')) == std::string::npos) { pollfd pf{from, POLLIN, 0}; const int rem = (int)((t_end - wall()) * 1000); if (rem <= 0 || poll(&pf, 1, rem) <= 0) { stop(); throw std::runtime_error("VAE worker: no answer in time"); }
      char b[4096]; const ssize_t r = read(from, b, sizeof b); if (r <= 0) { stop(); throw std::runtime_error("VAE worker exited"); } rbuf.append(b, (size_t)r); }
    const std::string reply = rbuf.substr(0, nl); rbuf.erase(0, nl + 1); Js j = mref::parse_js(reply); const Js* ok = j.find("ok");
    if (!ok || !ok->b) { const Js* e = j.find("error"); throw std::runtime_error("VAE stage failed: " + (e ? e->s : reply)); } return j; } };

// ---------------------------------------------------------------------------------------------------- jobs and scheduling
struct Job { std::string id, user, client, graph, meta = "{}", save_node = "16", sampler_node = "12";
  std::string prompt, negative, hint = "auto", prefix; bool has_negative = false; std::vector<std::string> images; uint64_t seed = 0; int steps = 100; long W = 896, H = 512; double seconds = 10; long number = 0;
  bool refine = false; long RW = 0, RH = 0; int rsteps = rf::REFINE_STEPS; double rcfg = rf::REFINE_CFG; std::string source, src_latents; double s_refine = 0, s_vdec = 0, s_adec = 0, s_enc = 0;   // source: the finished job whose saved latents are refined (no sampling)
  enum St { Queued, Running, Done, Failed, Cancelled } st = Queued; std::atomic<int> step{0}; std::atomic<bool> cancel{false}; std::string stage = "queued", error, out_sub, out_file; std::vector<std::string> warn;
  double t_submit = 0, t_start = 0, t_end = 0, s_text = 0, s_ref = 0, s_sample = 0, s_decode = 0;
  int total_steps() const { return (source.empty() ? steps : 0) + (refine ? rsteps : 0); } };   // what "step" counts up to: sampler steps, then refiner steps
using JobP = std::shared_ptr<Job>;
static const char* st_name(Job::St s) { switch (s) { case Job::Queued: return "queued"; case Job::Running: return "running"; case Job::Done: return "done"; case Job::Failed: return "failed"; default: return "cancelled"; } }
struct Sched { std::mutex m; std::condition_variable cv; std::vector<JobP> queued; JobP running; std::map<std::string, JobP> hist; std::deque<std::string> order; std::map<std::string, long> served; long counter = 0, serve_seq = 0; bool stopping = false;
  // Fairness: the next job belongs to the user who was served least recently (a user who has never run goes first); within a
  // user, first in first out. With several users waiting this is a round robin, one job per user per round, and a newcomer
  // does not wait behind someone else's backlog.
  static JobP pick(std::vector<JobP>& q, std::map<std::string, long>& sv, long& seq) { auto best = q.end(); long bs = 0;
    for (auto it = q.begin(); it != q.end(); ++it) { auto f = sv.find((*it)->user); const long s = f == sv.end() ? 0 : f->second; if (best == q.end() || s < bs || (s == bs && (*it)->number < (*best)->number)) { best = it; bs = s; } }
    if (best == q.end()) return nullptr; JobP j = *best; q.erase(best); sv[j->user] = ++seq; return j; }
  std::vector<JobP> schedule_order() { auto q = queued; auto sv = served; long seq = serve_seq; std::vector<JobP> o; while (JobP j = pick(q, sv, seq)) o.push_back(j); return o; }   // call with m held
  JobP find(const std::string& id) { if (running && running->id == id) return running; for (auto& j : queued) if (j->id == id) return j; auto it = hist.find(id); return it == hist.end() ? nullptr : it->second; } };
static Sched S;
static std::atomic<int> g_ready{0};   // 0 loading, 1 ready, -1 failed to start
static std::string g_ready_msg = "the engine is loading";

static std::string jarr(const std::vector<std::string>& v) { std::string o = "["; for (size_t i = 0; i < v.size(); ++i) o += (i ? "," : "") + jstr(v[i]); return o + "]"; }
// the graph the ComfyUI surface echoes; jobs from the native API get an equivalent one
static std::string graph_of(const Job& j) { if (!j.graph.empty()) return j.graph;
  std::string in = "\"prompt\":" + jstr(j.prompt) + ",\"seed\":" + std::to_string(j.seed) + ",\"steps\":" + std::to_string(j.steps) + ",\"width\":" + std::to_string(j.W) + ",\"height\":" + std::to_string(j.H) + ",\"seconds\":" + num(j.seconds, 2) + ",\"reference_hint\":" + jstr(j.hint);
  if (j.has_negative) in += ",\"negative_prompt\":" + jstr(j.negative); if (!j.images.empty()) in += ",\"images\":" + jarr(j.images);
  if (j.refine) in += ",\"refine\":true,\"refine_width\":" + std::to_string(j.RW) + ",\"refine_height\":" + std::to_string(j.RH) + ",\"refine_steps\":" + std::to_string(j.rsteps) + ",\"refine_cfg\":" + num(j.rcfg, 2);
  return "{\"12\":{\"class_type\":\"Magi2Sampler\",\"inputs\":{" + in + "}},\"16\":{\"class_type\":\"SaveVideo\",\"inputs\":{\"filename_prefix\":" + jstr(j.prefix) + ",\"format\":\"mp4\",\"codec\":\"h264\"}}}"; }
static std::string queue_item(const Job& j) { return "[" + std::to_string(j.number) + "," + jstr(j.id) + "," + graph_of(j) + ",{\"client_id\":" + jstr(j.client) + ",\"user_id\":" + jstr(j.user) + "},[" + jstr(j.save_node) + "]]"; }
static std::string output_json(const Job& j) { return "{\"filename\":" + jstr(j.out_file) + ",\"subfolder\":" + jstr(j.out_sub) + ",\"type\":\"output\"}"; }
static std::string job_json(const Job& j, long position = -1) {
  std::string o = "{\"id\":" + jstr(j.id) + ",\"number\":" + std::to_string(j.number) + ",\"user_id\":" + jstr(j.user) + ",\"client_id\":" + jstr(j.client) + ",\"state\":\"" + st_name(j.st) + "\",\"stage\":" + jstr(j.stage) +
    ",\"step\":" + std::to_string(j.step.load()) + ",\"steps\":" + std::to_string(j.total_steps()) + ",\"position\":" + (position < 0 ? std::string("null") : std::to_string(position)) +
    ",\"submitted_at\":" + num(j.t_submit) + ",\"started_at\":" + (j.t_start ? num(j.t_start) : "null") + ",\"finished_at\":" + (j.t_end ? num(j.t_end) : "null") +
    ",\"params\":{\"prompt\":" + jstr(j.prompt) + ",\"negative_prompt\":" + (j.has_negative ? jstr(j.negative) : "null") + ",\"images\":" + jarr(j.images) + ",\"reference_hint\":" + jstr(j.hint) + ",\"seed\":" + std::to_string(j.seed) +
    ",\"steps\":" + std::to_string(j.steps) + ",\"width\":" + std::to_string(j.W) + ",\"height\":" + std::to_string(j.H) + ",\"seconds\":" + num(j.seconds, 2) + ",\"filename_prefix\":" + jstr(j.prefix) +
    ",\"refine\":" + (j.refine ? "true" : "false") + ",\"refine_width\":" + std::to_string(j.RW) + ",\"refine_height\":" + std::to_string(j.RH) + ",\"refine_steps\":" + std::to_string(j.rsteps) + ",\"refine_cfg\":" + num(j.rcfg, 2) + ",\"source_job\":" + (j.source.empty() ? "null" : jstr(j.source)) + "}" +
    ",\"meta\":" + j.meta + ",\"output\":" + (j.st == Job::Done ? output_json(j) : "null") + ",\"error\":" + (j.error.empty() ? "null" : jstr(j.error)) + ",\"warnings\":" + jarr(j.warn) +
    ",\"timings\":{\"text_s\":" + num(j.s_text, 1) + ",\"reference_s\":" + num(j.s_ref, 1) + ",\"sample_s\":" + num(j.s_sample, 1) + ",\"refine_s\":" + num(j.s_refine, 1) + ",\"decode_s\":" + num(j.s_decode, 1) + ",\"video_decode_s\":" + num(j.s_vdec, 1) + ",\"audio_decode_s\":" + num(j.s_adec, 1) + ",\"encode_s\":" + num(j.s_enc, 1) + "}" +
    ",\"graph\":" + (j.graph.empty() ? "null" : j.graph) + ",\"save_node\":" + jstr(j.save_node) + "}"; return o; }
static std::string history_entry(const Job& j) {
  std::string msgs = "[]", outs = "{}"; const bool ok = j.st == Job::Done;
  if (ok) outs = "{" + jstr(j.save_node) + ":{\"videos\":[" + output_json(j) + "]}}";
  else if (j.st == Job::Cancelled) msgs = "[[\"execution_interrupted\",{\"prompt_id\":" + jstr(j.id) + ",\"node_id\":" + jstr(j.sampler_node) + ",\"node_type\":\"Magi2Sampler\"}]]";
  else msgs = "[[\"execution_error\",{\"prompt_id\":" + jstr(j.id) + ",\"node_id\":" + jstr(j.sampler_node) + ",\"node_type\":\"Magi2Sampler\",\"exception_type\":\"RuntimeError\",\"exception_message\":" + jstr(j.error) + "}]]";
  return "{\"prompt\":" + queue_item(j) + ",\"outputs\":" + outs + ",\"status\":{\"status_str\":\"" + (ok ? "success" : "error") + "\",\"completed\":" + (ok ? "true" : "false") + ",\"messages\":" + msgs + "},\"meta\":{},\"magi2\":" + job_json(j) + "}"; }
static void persist_history() {   // call with S.m held
  std::string o = "{\"counter\":" + std::to_string(S.counter) + ",\"jobs\":["; bool first = true; for (auto& id : S.order) { auto it = S.hist.find(id); if (it == S.hist.end()) continue; o += (first ? "" : ",") + job_json(*it->second); first = false; }
  if (!write_atomic(cfg.root + "/state/history.json", o + "]}")) logf("WARNING: could not write the history file"); }
static void load_history() { const std::string s = slurp(cfg.root + "/state/history.json"); if (s.empty()) return;
  try { Js j = mref::parse_js(s); if (const Js* c = j.find("counter")) S.counter = (long)c->num; const Js* jobs = j.find("jobs"); if (!jobs) return;
    for (auto& e : jobs->a) { auto g = [&](const char* k) { const Js* v = e.find(k); return v && v->t == Js::Str ? v->s : std::string(); }; auto jp = std::make_shared<Job>(); Job& b = *jp; const Js* p = e.find("params"); if (!p) continue;
      auto ps = [&](const char* k) { const Js* v = p->find(k); return v && v->t == Js::Str ? v->s : std::string(); }; auto pn = [&](const char* k) { const Js* v = p->find(k); return v ? v->num : 0.0; };
      b.id = g("id"); b.user = g("user_id"); b.client = g("client_id"); b.stage = g("stage"); b.error = g("error"); b.save_node = g("save_node"); const std::string st = g("state"); b.st = st == "done" ? Job::Done : st == "cancelled" ? Job::Cancelled : Job::Failed;
      b.number = (long)e.find("number")->num; b.t_submit = e.find("submitted_at")->num; if (const Js* v = e.find("started_at")) b.t_start = v->num; if (const Js* v = e.find("finished_at")) b.t_end = v->num; b.step = (int)e.find("step")->num;
      b.prompt = ps("prompt"); if (const Js* v = p->find("negative_prompt"); v && v->t == Js::Str) { b.negative = v->s; b.has_negative = true; } b.hint = ps("reference_hint"); b.prefix = ps("filename_prefix"); if (const Js* v = p->find("seed")) b.seed = strtoull(v->s.c_str(), nullptr, 10);
      b.steps = (int)pn("steps"); b.W = (long)pn("width"); b.H = (long)pn("height"); b.seconds = pn("seconds");
      if (const Js* v = p->find("refine"); v && v->t == Js::Bool) b.refine = v->b; if (p->find("refine_width")) { b.RW = (long)pn("refine_width"); b.RH = (long)pn("refine_height"); b.rsteps = (int)pn("refine_steps"); b.rcfg = pn("refine_cfg"); } b.source = ps("source_job"); if (const Js* v = p->find("images")) for (auto& i : v->a) b.images.push_back(i.s);
      if (const Js* v = e.find("meta")) b.meta = mref::to_json(*v); if (const Js* v = e.find("graph"); v && v->t == Js::Obj) b.graph = mref::to_json(*v); if (const Js* v = e.find("warnings")) for (auto& w : v->a) b.warn.push_back(w.s);
      if (const Js* v = e.find("output"); v && v->t == Js::Obj) { b.out_file = v->find("filename")->s; b.out_sub = v->find("subfolder")->s; }
      if (const Js* v = e.find("timings")) { b.s_text = v->find("text_s")->num; b.s_ref = v->find("reference_s")->num; b.s_sample = v->find("sample_s")->num; b.s_decode = v->find("decode_s")->num; if (const Js* r = v->find("refine_s")) b.s_refine = r->num; if (const Js* r = v->find("video_decode_s")) b.s_vdec = r->num; if (const Js* r = v->find("audio_decode_s")) b.s_adec = r->num; if (const Js* r = v->find("encode_s")) b.s_enc = r->num; }
      if (b.id.empty()) continue; S.hist[b.id] = jp; S.order.push_back(b.id); }
    logf("history: %zu finished jobs restored", S.order.size()); } catch (const std::exception& ex) { logf("WARNING: history file unreadable (%s); starting empty", ex.what()); } }

// ---------------------------------------------------------------------------------------------------- WebSocket clients
struct Hub { std::mutex m; std::vector<std::shared_ptr<srv::WsConn>> conns;
  void add(std::shared_ptr<srv::WsConn> c) { std::lock_guard<std::mutex> l(m); conns.push_back(c); }
  void drop(std::shared_ptr<srv::WsConn> c) { std::lock_guard<std::mutex> l(m); conns.erase(std::remove(conns.begin(), conns.end(), c), conns.end()); }
  void send(const std::string& client, const std::string& text) { std::vector<std::shared_ptr<srv::WsConn>> to; { std::lock_guard<std::mutex> l(m); for (auto& c : conns) if (c->client == client) to.push_back(c); } for (auto& c : to) c->send_text(text); } };
static Hub hub;

// ---------------------------------------------------------------------------------------------------- request -> job
struct Bad : std::runtime_error { using std::runtime_error::runtime_error; };
static const Js* need(const Js& o, const char* k, Js::T t, const char* what) { const Js* v = o.find(k); if (!v || v->t != t) throw Bad(std::string("\"") + k + "\" is required and must be " + what); return v; }
static long as_long(const Js& v, const char* k) { if (v.t != Js::Num || v.num != std::floor(v.num) || std::fabs(v.num) > 1e9) throw Bad(std::string("\"") + k + "\" must be a whole number"); return (long)v.num; }
// Refiner options (job submission, or the body of a "refine this finished job" call, where refine is implied). The default size is
// the model's 1080p tier scaled from the preview size: long side x 15/7, short side x 17/8 (896x512 -> 1920x1088).
static void fill_refine(Job& j, const Js& in, bool implied) {
  j.refine = implied; if (const Js* v = in.find("refine"); v && v->t != Js::Null) { if (v->t != Js::Bool) throw Bad("\"refine\" must be true or false"); j.refine = v->b || implied; }
  auto r16 = [](double v) { return (long)std::lround(v / 16.0) * 16; }; const bool land = j.W >= j.H; j.RW = r16(j.W * (land ? 15.0 / 7 : 17.0 / 8)); j.RH = r16(j.H * (land ? 17.0 / 8 : 15.0 / 7));
  if (const Js* v = in.find("refine_width"); v && v->t != Js::Null) j.RW = as_long(*v, "refine_width"); if (const Js* v = in.find("refine_height"); v && v->t != Js::Null) j.RH = as_long(*v, "refine_height");
  if (const Js* v = in.find("refine_steps"); v && v->t != Js::Null) j.rsteps = (int)as_long(*v, "refine_steps");
  if (const Js* v = in.find("refine_cfg"); v && v->t != Js::Null) { if (v->t != Js::Num) throw Bad("\"refine_cfg\" must be a number"); j.rcfg = v->num; }
  if (!j.refine) return;
  if (cfg.refiner.empty()) throw Bad("this worker has no refiner model configured");
  if (j.rsteps < 1 || j.rsteps > 20) throw Bad("\"refine_steps\" must be between 1 and 20"); if (!(j.rcfg >= 1.0 && j.rcfg <= 10.0)) throw Bad("\"refine_cfg\" must be between 1 and 10 (1 = no guidance, half the time)");
  if (j.RW < j.W || j.RH < j.H || j.RW % 16 || j.RH % 16) throw Bad("\"refine_width\" and \"refine_height\" must be multiples of 16, not smaller than the preview");
  const long Tl = (std::lround(j.seconds * 25.0) - 1) / 8 + 1, rows = (2 * Tl - 1) * (j.RH / 16) * (j.RW / 16);
  if (rows > kMaxRefineRows) throw Bad("the refined clip is too large for this worker: " + std::to_string(rows) + " video tokens, the limit is " + std::to_string(kMaxRefineRows) + " (1920x1088 for 10 s)"); }
// inputs of the sampler node (ComfyUI graph) or the body of a native submission
static void fill_params(Job& j, const Js& in) {
  j.prompt = need(in, "prompt", Js::Str, "a string")->s;
  if (const Js* v = in.find("negative_prompt"); v && v->t != Js::Null) { if (v->t != Js::Str) throw Bad("\"negative_prompt\" must be a string"); j.negative = v->s; j.has_negative = true; }
  if (const Js* v = in.find("seed")) { if (v->t != Js::Num || !v->is_int() || v->s[0] == '-') throw Bad("\"seed\" must be a non-negative whole number"); j.seed = strtoull(v->s.c_str(), nullptr, 10); if (j.seed > (1ull << 53) - 1) throw Bad("\"seed\" must be at most 2^53-1"); }
  if (const Js* v = in.find("steps")) j.steps = (int)as_long(*v, "steps"); if (const Js* v = in.find("width")) j.W = as_long(*v, "width"); if (const Js* v = in.find("height")) j.H = as_long(*v, "height");
  if (const Js* v = in.find("seconds")) { if (v->t != Js::Num) throw Bad("\"seconds\" must be a number"); j.seconds = v->num; }
  if (const Js* v = in.find("reference_hint"); v && v->t != Js::Null) { if (v->t != Js::Str || (v->s != "auto" && v->s != "always" && v->s != "never")) throw Bad("\"reference_hint\" must be auto, always or never"); j.hint = v->s; }
  if (const Js* v = in.find("images"); v && v->t != Js::Null) { if (v->t != Js::Arr) throw Bad("\"images\" must be a list of uploaded file paths"); for (auto& e : v->a) { if (e.t != Js::Str || !safe_rel(e.s)) throw Bad("every entry of \"images\" must be a relative path of an uploaded file");
      if (!is_file(cfg.root + "/input/" + e.s)) throw Bad("image not found on the worker: " + e.s + " (upload it with POST /upload/image first)"); j.images.push_back(e.s); } }
  fill_refine(j, in, false);
  if (j.steps < 1 || j.steps > 200) throw Bad("\"steps\" must be between 1 and 200");
  if (j.W < 64 || j.H < 64 || j.W % 16 || j.H % 16) throw Bad("\"width\" and \"height\" must be multiples of 16, at least 64");
  if (!(j.seconds >= 0.32 && j.seconds <= 10.0)) throw Bad("\"seconds\" must be between 0.32 and 10 (the model is trained on 10 s clips)");
  if (j.prompt.size() > 100000 || j.negative.size() > 100000) throw Bad("the prompt is too long");
  if (j.images.size() > 8) throw Bad("at most 8 reference images");
  // every image must be addressed by its "<Figure k>" in the prompt, or it conditions nothing and the render is wasted. Figure 1 is
  // covered by the hint sentence unless the request turned the hint off.
  for (size_t k = 1; k <= j.images.size(); ++k) { const std::string tok = "<Figure " + std::to_string(k) + ">"; if (j.prompt.find(tok) == std::string::npos && !(k == 1 && j.hint != "never"))
      throw Bad("image " + std::to_string(k) + " is not addressed: the prompt has no \"" + tok + "\" (" + std::to_string(j.images.size()) + " images were given; write " + tok + " where the prompt refers to that image)"); }
  const long Tl = (std::lround(j.seconds * 25.0) - 1) / 8 + 1, rows = Tl * (j.H / 16) * (j.W / 16);
  if (rows > kMaxClipRows) throw Bad("too large for this worker: " + std::to_string(rows) + " video tokens, the limit is " + std::to_string(kMaxClipRows) + " (896x512 for 10 s)"); }
static void check_prefix(const std::string& p) { if (!safe_rel(p)) throw Bad("\"filename_prefix\" must be a plain relative path"); for (unsigned char c : p) if (!(isalnum(c) || c == '_' || c == '-' || c == '/' || c == '.')) throw Bad("\"filename_prefix\" may only contain letters, digits, _ - . and /"); }

// ---------------------------------------------------------------------------------------------------- the pipeline
static std::unique_ptr<Engine4> E4; static std::unique_ptr<TextEnc> TE; static VaeWorker VAE; static std::unique_ptr<mref::wenc::Encoder> RE; static VF g_neg; static long g_neg_T = 0;
static std::unique_ptr<mref::avae::Decoder> AD;   // native audio decoder (CPU, fp32); null = the fork's decoder in the side-process
static std::unique_ptr<vdec::Decoder> VD;   // native video decoder (resident, 0.2 GB per card); null = the fork's decoder in the side-process
static std::unique_ptr<mref::Checkpoint> g_rck;   // refiner checkpoint (mapped at start when configured; its weights go to the cards only while a job refines)

template <class F> static void upd(F f) { std::lock_guard<std::mutex> l(S.m); f(); }   // job fields the API reads are written under the scheduler lock
static void run_job(Job& j) {
  const long Tl = (std::lround(j.seconds * 25.0) - 1) / 8 + 1, La = std::lround(j.seconds * 25.0), Hh = j.H / 16, Ww = j.W / 16, Nv = Tl * Hh * Ww, nvid = 48 * Nv, naud = 64 * La, NX = nvid + naud;
  // 1. text
  double t0 = now_ms(); upd([&] { j.stage = "text"; }); TextOut c = TE->encode(j.prompt, (int)j.images.size(), j.hint); upd([&] { for (auto& w : c.warn) j.warn.push_back(w); });
  VF cond = std::move(c.feats), neg; long Tn; if (j.has_negative) { TextOut n = TE->encode(j.negative, 0, "never"); neg = std::move(n.feats); Tn = n.T; } else { neg = g_neg; Tn = g_neg_T; }
  upd([&] { j.s_text = (now_ms() - t0) / 1000; }); if (j.cancel) return;
  const bool sample = j.source.empty(); const int base_steps = sample ? j.steps : 0; VF x; const long Tc = c.T;
  auto progress = [&](int value) { j.step = value; if (!j.client.empty()) hub.send(j.client, "{\"type\":\"progress\",\"data\":{\"value\":" + std::to_string(value) + ",\"max\":" + std::to_string(j.total_steps()) + ",\"prompt_id\":" + jstr(j.id) + ",\"node\":" + jstr(j.sampler_node) + "}}"); };
  if (sample) {
  // 2. reference images
  Layout lc{Tl, Hh, Ww, La, c.T}, lu{Tl, Hh, Ww, La, Tn}; VF ref_rows;
  if (!j.images.empty()) { t0 = now_ms(); upd([&] { j.stage = "reference"; }); const std::string out = cfg.root + "/work/" + j.id + ".refs.safetensors"; std::vector<std::string> abs; for (auto& i : j.images) abs.push_back(cfg.root + "/input/" + i);
    auto add_ref = [&](size_t k, const float* d, long h, long w) { const long n = h * w; const size_t o = ref_rows.size(); ref_rows.resize(o + n * 48);   // [48][h][w] -> rows of 48
      for (long i = 0; i < n; ++i) for (int ch = 0; ch < 48; ++ch) ref_rows[o + i * 48 + ch] = d[ch * n + i]; lc.refs.emplace_back(h, w); cond.insert(cond.end(), c.fig[k].begin(), c.fig[k].end()); neg.insert(neg.end(), c.fig[k].begin(), c.fig[k].end()); };
    if (RE) { for (size_t k = 0; k < j.images.size(); ++k) { mref::img::Image px;   // file -> upright RGB -> letterboxed to the clip's long edge, multiples of 32 -> latent
        try { px = mref::img::reference_pixels(mref::img::load_file(abs[k]), (int)(j.W - j.W % 16), (int)(j.H - j.H % 16)); } catch (const std::exception& e) { throw std::runtime_error("reference image " + j.images[k] + ": " + e.what()); }
        long h = 0, w = 0; const std::vector<float> lat = RE->encode(px, h, w); add_ref(k, lat.data(), h, w); if (j.cancel) return; } }
    else { VAE.call("{\"op\":\"encode_refs\",\"images\":" + jarr(abs) + ",\"width\":" + std::to_string(j.W) + ",\"height\":" + std::to_string(j.H) + ",\"out\":" + jstr(out) + "}", 300);
      mref::SafetensorsFile RF(out); for (size_t k = 0; k < j.images.size(); ++k) { auto& t = RF.tensors.at("ref_latent_" + std::to_string(k)); const long h = t.shape[t.shape.size() - 2], w = t.shape[t.shape.size() - 1];
        if (t.numel() != 48 * h * w || t.dtype != "F32") throw std::runtime_error("unexpected reference latent"); add_ref(k, (const float*)t.data, h, w); } }
    if (const char* dd = getenv("MAGI2D_DUMP_REFS")) { mref::StOut o; o.add("ref_rows", {(long)(ref_rows.size() / 48), 48}, ref_rows); o.save(std::string(dd) + "/" + j.id + ".refs.safetensors"); }   // test hook: what the engine receives
    lu.refs = lc.refs; unlink(out.c_str()); upd([&] { j.s_ref = (now_ms() - t0) / 1000; }); if (j.cancel) return;
    if (lc.groups().n[0] > kMaxVideoRows) throw std::runtime_error("the reference images add too many rows for this worker: " + std::to_string(lc.groups().n[0]) + " video rows, the limit is " + std::to_string(kMaxVideoRows)); }
  // 3. sampling on the four GPUs (fresh per-job buffers: prompt length, references and size change the layout)
  t0 = now_ms(); upd([&] { j.stage = "sample"; }); E4->clear_layouts(); E4->set_layouts({lc, lu}); E4->set_refs(ref_rows); x = unipc::noise(NX, j.seed);
  auto den = [&](const VF& xs, double sigma) { VF vc, ac, vu, au; E4->forward_pair(xs.data(), xs.data() + nvid, cond.data(), neg.data(), (float)sigma * 1000.0f, vc, ac, vu, au); return unipc::guided_x0(xs, sigma, vc, ac, vu, au, 5.0f, 7.0f); };
  const bool done = unipc::run(x, j.steps, den, [&](int i, const VF&, const VF&) { progress(i + 1); return !j.cancel.load(); });
  E4->clear_layouts(); upd([&] { j.s_sample = (now_ms() - t0) / 1000; }); if (!done || j.cancel) return;
  } else {   // the saved latents of a finished job
    mref::SafetensorsFile LF(j.src_latents); auto& v = LF.tensors.at("video"); auto& a = LF.tensors.at("audio");
    if (v.dtype != "F32" || a.dtype != "F32" || v.numel() != nvid || a.numel() != naud) throw std::runtime_error("the saved latents do not match the job's size"); x.resize(NX); memcpy(x.data(), v.data, nvid * 4); memcpy(x.data() + nvid, a.data, naud * 4); }
  // 4. the preview latents are kept (a later refine call starts from them)
  const size_t sl = j.prefix.rfind('/'); const std::string sub = sl == std::string::npos ? "" : j.prefix.substr(0, sl); upd([&] { j.out_sub = sub; }); const std::string base = sl == std::string::npos ? j.prefix : j.prefix.substr(sl + 1);
  const std::string odir = cfg.root + "/output" + (sub.empty() ? "" : "/" + sub), ldir = cfg.root + "/latents" + (sub.empty() ? "" : "/" + sub); mkdirs(odir); mkdirs(ldir);
  int n = 1; char suffix[32]; do { snprintf(suffix, sizeof suffix, "_%05d_", n++); } while (is_file(odir + "/" + base + suffix + ".mp4")); const std::string file = base + suffix + ".mp4"; upd([&] { j.out_file = file; }); std::string lat = sample ? ldir + "/" + base + suffix + ".safetensors" : j.src_latents;
  if (sample) { mref::StOut o; o.add("video", {1, 48, Tl, Hh, Ww}, VF(x.begin(), x.begin() + nvid)); o.add("audio", {1, 64, La}, VF(x.begin() + nvid, x.end()));
    o.meta = {{"job", j.id}, {"seed", std::to_string(j.seed)}, {"steps", std::to_string(j.steps)}, {"width", std::to_string(j.W)}, {"height", std::to_string(j.H)}, {"seconds", num(j.seconds, 2)}, {"engine", kVersion}}; if (!o.save(lat)) throw std::runtime_error("cannot write the latents file"); }
  // 5. refiner: the video latent at the refined size and twice the latent frames; the audio stays the preview's. The refiner's
  // weights are on the cards only for this stage (6.1 GB each), so the decoder has the memory afterwards.
  std::string tmp_lat; VF vlat(x.begin(), x.begin() + nvid); long vT = Tl, vH = Hh, vW = Ww;   // the video latent that gets decoded
  if (j.refine) { t0 = now_ms(); upd([&] { j.stage = "refine"; }); rf::RefineOut R;
    { rf::Refiner RFN(*g_rck, std::vector<int>(cfg.devs, cfg.devs + NR)); RFN.build(); if (j.cancel) return;
      R = rf::refine(RFN, vlat, Tl, Hh, Ww, j.RW, j.RH, cond.data(), Tc, neg.data(), Tn, j.rsteps, (float)j.rcfg, j.seed + 1, [&](int i, int, double) { progress(base_steps + i + 1); return !j.cancel.load(); }); }
    upd([&] { j.s_refine = (now_ms() - t0) / 1000; }); if (R.latent.empty() || j.cancel) return; vlat = std::move(R.latent); vT = R.T; vH = R.H; vW = R.W;
    if (!VD) { tmp_lat = cfg.root + "/work/" + j.id + ".refined.safetensors"; mref::StOut o; o.add("video", {1, 48, vT, vH, vW}, vlat); o.add("audio", {1, 64, La}, VF(x.begin() + nvid, x.end())); if (!o.save(tmp_lat)) throw std::runtime_error("cannot write the refined latents"); lat = tmp_lat; } }
  // 6. latents -> frames (our decoder on the four GPUs) -> MP4 with the audio (side-process: audio decoder + muxer)
  t0 = now_ms(); upd([&] { j.stage = "decode"; }); const std::string mp4 = jstr(odir + "/" + file) + (j.refine ? ",\"fps25\":true" : "");
  if (VD) { const std::string raw = cfg.shm + "/magi2d_" + j.id + ".rgb", pcm = cfg.shm + "/magi2d_" + j.id + ".f32"; long nf = 0, ns = 0; std::string aud = ",\"latents\":" + jstr(lat);
    // the audio decodes on the CPU while the cards decode the video: [samples][2] float32 at 44.1 kHz, clamped to [-1, 1]
    std::vector<float> wave; std::string aerr; std::thread at; if (AD) at = std::thread([&] { try { const double ta = now_ms(); const mref::avae::Seq w = AD->decode(x.data() + nvid, La); wave = mref::rs::stretch_441_512(w.row(0), w.T, 2, ns); for (auto& v : wave) v = std::min(1.0f, std::max(-1.0f, v)); upd([&] { j.s_adec = (now_ms() - ta) / 1000; }); } catch (const std::exception& e) { aerr = e.what(); } });
    auto put = [&](const std::string& path, const void* d, size_t n) { FILE* f = fopen(path.c_str(), "wb"); const bool ok = f && fwrite(d, 1, n, f) == n; if (f) fclose(f); if (!ok) { unlink(raw.c_str()); unlink(pcm.c_str()); throw std::runtime_error("cannot write " + path); } };
    std::vector<unsigned char> rgb; try { nf = VD->decode(vlat.data(), vT, vH, vW, rgb); upd([&] { j.s_vdec = (now_ms() - t0) / 1000; }); } catch (...) { if (at.joinable()) at.join(); throw; }
    if (at.joinable()) { at.join(); if (!aerr.empty()) throw std::runtime_error("audio decoder: " + aerr); }
    if (AD && cfg.muxer == "native") {   // H.264 + AAC + MP4 in this process: 12.5 fps, or 25 fps for a refined clip
      const double te = now_ms(); enc::Settings es; es.crf = cfg.crf; es.aac_bitrate = cfg.aac_kbps * 1000; std::string err; enc::Stats T;
      if (!enc::write_mp4(odir + "/" + file, rgb.data(), nf, (int)(vW * 16), (int)(vH * 16), 25, j.refine ? 1 : 2, wave.data(), ns, 44100, es, err, &T)) throw std::runtime_error("MP4 writer: " + err);
      upd([&] { j.s_enc = (now_ms() - te) / 1000; }); }
    else { put(raw, rgb.data(), rgb.size()); if (AD) { put(pcm, wave.data(), wave.size() * 4); aud = ",\"pcm\":" + jstr(pcm) + ",\"samples\":" + std::to_string(ns); }
      try { VAE.call("{\"op\":\"mux\",\"rgb\":" + jstr(raw) + ",\"frames\":" + std::to_string(nf) + ",\"width\":" + std::to_string(vW * 16) + ",\"height\":" + std::to_string(vH * 16) + aud + ",\"aac_bitrate\":" + std::to_string(cfg.aac_kbps * 1000) + ",\"mp4\":" + mp4 + "}", 900); } catch (...) { unlink(raw.c_str()); unlink(pcm.c_str()); throw; }
      unlink(raw.c_str()); unlink(pcm.c_str()); } }
  else { try { VAE.call("{\"op\":\"decode\",\"latents\":" + jstr(lat) + ",\"mp4\":" + mp4 + "}", 1800); } catch (...) { if (!tmp_lat.empty()) unlink(tmp_lat.c_str()); throw; }
    if (!tmp_lat.empty()) unlink(tmp_lat.c_str()); }
  upd([&] { j.s_decode = (now_ms() - t0) / 1000; });
}
static void worker_loop() {
  while (true) { JobP jp; { std::unique_lock<std::mutex> l(S.m); S.cv.wait(l, [] { return S.stopping || !S.queued.empty(); }); if (S.stopping) return; jp = Sched::pick(S.queued, S.served, S.serve_seq); if (!jp) continue; if (S.served.size() > 10000) S.served.clear(); S.running = jp; jp->st = Job::Running; jp->t_start = wall(); }
    Job& j = *jp; logf("job %s (user %s) started: %ldx%ld, %.1f s, %d steps, seed %llu, %zu image(s)%s%s", j.id.c_str(), j.user.c_str(), j.W, j.H, j.seconds, j.steps, (unsigned long long)j.seed, j.images.size(), j.refine ? (", refine to " + std::to_string(j.RW) + "x" + std::to_string(j.RH)).c_str() : "", j.source.empty() ? "" : (" from the latents of job " + j.source).c_str()); Job::St end = Job::Done;
    std::string err; try { run_job(j); if (j.cancel) end = Job::Cancelled; } catch (const std::exception& e) { end = Job::Failed; err = e.what(); E4->clear_layouts(); }
    { std::lock_guard<std::mutex> l(S.m); j.error = err; j.st = end; j.t_end = wall(); if (end == Job::Done) j.stage = "done"; S.running = nullptr; S.hist[j.id] = jp; S.order.push_back(j.id);
      while ((int)S.order.size() > cfg.keep_history) { S.hist.erase(S.order.front()); S.order.pop_front(); } persist_history(); }
    hub.send(j.client, "{\"type\":\"executing\",\"data\":{\"node\":null,\"prompt_id\":" + jstr(j.id) + "}}");
    logf("job %s %s%s%s: text %.1f s, reference %.1f s, sampling %.1f s, refiner %.1f s, decode %.1f s (video on the GPUs %.1f s, audio on the CPU %.1f s in parallel, MP4 %.1f s)", j.id.c_str(), st_name(end), j.error.empty() ? "" : ": ", j.error.c_str(), j.s_text, j.s_ref, j.s_sample, j.s_refine, j.s_decode, j.s_vdec, j.s_adec, j.s_enc); } }

// ---------------------------------------------------------------------------------------------------- GPU telemetry (same JSON as /root/comfy/custom_nodes/gpu_stats)
static std::string rd(const std::string& p) { return trim(slurp(p)); }
static std::string jint(const std::string& p) { const std::string r = rd(p); if (r.empty()) return "null"; char* e; const long long v = strtoll(r.c_str(), &e, 10); return *e ? "null" : std::to_string(v); }
static bool rnum(const std::string& p, double scale, double& out) { const std::string r = rd(p); if (r.empty()) return false; char* e; const long long v = strtoll(r.c_str(), &e, 10); if (*e) return false; out = std::round(v / scale * 10) / 10; return true; }
static std::string jscaled(const std::string& p, double scale) { double v; return rnum(p, scale, v) ? num(v, 1) : "null"; }
static std::string jstr_or_null(const std::string& p) { const std::string r = rd(p); return r.empty() ? "null" : jstr(r); }
static std::string clock_mhz(const std::string& p) { const std::string s = slurp(p); size_t a = 0; while (a < s.size()) { size_t e = s.find('\n', a); if (e == std::string::npos) e = s.size(); const std::string line = trim(s.substr(a, e - a)); a = e + 1; if (line.empty() || line.back() != '*') continue;
    size_t t = 0; while (t < line.size()) { size_t u = line.find(' ', t); if (u == std::string::npos) u = line.size(); const std::string tok = srv::lower(line.substr(t, u - t)); if (tok.size() > 3 && tok.substr(tok.size() - 3) == "mhz") return std::to_string(atoi(tok.c_str())); t = u + 1; } return "null"; } return "null"; }
static std::vector<std::string> list_dir(const std::string& d, const char* prefix) { std::vector<std::string> v; if (DIR* dp = opendir(d.c_str())) { while (dirent* e = readdir(dp)) if (!strncmp(e->d_name, prefix, strlen(prefix))) v.push_back(e->d_name); closedir(dp); } std::sort(v.begin(), v.end()); return v; }
static std::string gpu_one(const std::string& node) { const std::string dev = "/sys/class/drm/" + node + "/device"; std::string hw; { auto h = list_dir(dev + "/hwmon", "hwmon"); if (!h.empty()) hw = dev + "/hwmon/" + h[0]; }
  char real[PATH_MAX]; std::string pci = realpath(dev.c_str(), real) ? std::string(real) : dev; pci = pci.substr(pci.rfind('/') + 1); auto H = [&](const char* f) { return hw.empty() ? std::string() : hw + "/" + f; };
  double power = 0, cap = 0, junction = 0, limit = 0, used = 0, total = 0, pwm = 0; const bool hp = rnum(H("power1_average"), 1e6, power), hc = rnum(H("power1_cap"), 1e6, cap), hj = rnum(H("temp2_input"), 1000, junction), hl = rnum(H("temp2_crit"), 1000, limit);
  const bool hu = rnum(dev + "/mem_info_vram_used", 1, used), ht = rnum(dev + "/mem_info_vram_total", 1, total), hpw = rnum(H("pwm1"), 1, pwm);
  std::string o = "{\"render_node\":" + jstr(node) + ",\"pci\":" + jstr(pci) + ",\"temp_edge_c\":" + jscaled(H("temp1_input"), 1000) + ",\"temp_junction_c\":" + (hj ? num(junction, 1) : "null") + ",\"temp_memory_c\":" + jscaled(H("temp3_input"), 1000) +
    ",\"temp_junction_limit_c\":" + (hl ? num(limit, 1) : "null") + ",\"temp_memory_limit_c\":" + jscaled(H("temp3_crit"), 1000) + ",\"power_w\":" + (hp ? num(power, 1) : "null") + ",\"power_cap_w\":" + (hc ? num(cap, 1) : "null") +
    ",\"fan_rpm\":" + jint(H("fan1_input")) + ",\"fan_percent\":" + (hpw ? std::to_string((long)std::lround(pwm * 100 / 255)) : "null") + ",\"sclk_mhz\":" + clock_mhz(dev + "/pp_dpm_sclk") + ",\"mclk_mhz\":" + clock_mhz(dev + "/pp_dpm_mclk") +
    ",\"raw_busy_percent\":" + jint(dev + "/gpu_busy_percent") + ",\"power_state\":" + jstr_or_null(dev + "/power_state") + ",\"runtime_status\":" + jstr_or_null(dev + "/power/runtime_status") + ",\"perf_level\":" + jstr_or_null(dev + "/power_dpm_force_performance_level") +
    ",\"vram_used_mb\":" + (hu ? std::to_string((long)std::lround(used / 1048576)) : "null") + ",\"vram_total_mb\":" + (ht ? std::to_string((long)std::lround(total / 1048576)) : "null");
  // busy from power draw, as the ComfyUI node does (the kernel counter reads high while a process only busy-waits): 0% at 30 W, 100% at the cap
  o += ",\"busy_percent\":" + ((!hp || !hc || cap <= 30.0) ? std::string("null") : std::to_string((long)std::max(0.0, std::min(100.0, std::round((power - 30.0) / (cap - 30.0) * 100)))));
  o += std::string(",\"thermal_throttling\":") + ((hl && hj && limit > 0 && junction > 0 && junction >= limit) ? "true" : "false") + "}"; return o; }
static std::string gpus_json() { std::string o; for (auto& n : list_dir("/sys/class/drm", "renderD")) o += (o.empty() ? "" : ",") + gpu_one(n); return o; }

// ---------------------------------------------------------------------------------------------------- HTTP
static bool not_ready(srv::Response& rs) { if (g_ready == 1) return false; rs.json(503, "{\"error\":{\"type\":\"not_ready\",\"message\":" + jstr(g_ready_msg) + "}}"); return true; }
static void comfy_error(srv::Response& rs, int status, const char* type, const std::string& msg) { rs.json(status, "{\"error\":{\"type\":" + jstr(type) + ",\"message\":" + jstr(msg) + ",\"details\":\"\",\"extra_info\":{}},\"node_errors\":{}}"); }
// a bad input of the sampler node, in the shape ComfyUI gives validation errors (HTTP 400, the node listed in node_errors)
static void comfy_node_error(srv::Response& rs, const std::string& node, const std::string& save_node, const std::string& msg) {
  rs.json(400, "{\"error\":{\"type\":\"prompt_outputs_failed_validation\",\"message\":" + jstr("Prompt outputs failed validation: " + msg) + ",\"details\":\"\",\"extra_info\":{}},\"node_errors\":{" + jstr(node) +
    ":{\"errors\":[{\"type\":\"value_not_valid\",\"message\":" + jstr(msg) + ",\"details\":\"\",\"extra_info\":{}}],\"dependent_outputs\":[" + jstr(save_node) + "],\"class_type\":\"Magi2Sampler\"}}}"); }
// queue a validated job; exclusive = the ComfyUI surface, which only takes a prompt that can start now
static bool submit(JobP j, bool exclusive, std::string& why, long& position) { std::lock_guard<std::mutex> l(S.m);
  if (exclusive && (S.running || !S.queued.empty())) { why = "busy"; return false; }
  if ((int)S.queued.size() >= cfg.max_queue) { why = "the queue is full"; return false; }
  long mine = 0; for (auto& q : S.queued) mine += q->user == j->user; if (mine >= cfg.max_per_user) { why = "this user already has " + std::to_string(mine) + " jobs queued"; return false; }
  j->number = ++S.counter; j->t_submit = wall(); S.queued.push_back(j);
  position = 0; for (auto& o : S.schedule_order()) { if (o == j) break; ++position; } if (S.running) ++position; S.cv.notify_all(); return true; }
static bool cancel_job(const std::string& id, bool running_only = false) { std::lock_guard<std::mutex> l(S.m);
  if (S.running && S.running->id == id) { S.running->cancel = true; return true; } if (running_only) return false;
  for (auto it = S.queued.begin(); it != S.queued.end(); ++it) if ((*it)->id == id) { JobP j = *it; S.queued.erase(it); j->st = Job::Cancelled; j->stage = "cancelled"; j->t_end = wall(); S.hist[id] = j; S.order.push_back(id); persist_history(); return true; } return false; }

static void routes(srv::Server& sv) {
  // ----- ComfyUI subset
  sv.on("GET", "/prompt", [](const srv::Request&, srv::Response& rs) { if (not_ready(rs)) return; std::lock_guard<std::mutex> l(S.m); rs.json(200, "{\"exec_info\":{\"queue_remaining\":" + std::to_string(S.queued.size() + (S.running ? 1 : 0)) + "}}"); });
  sv.on("GET", "/queue", [](const srv::Request&, srv::Response& rs) { if (not_ready(rs)) return; std::lock_guard<std::mutex> l(S.m); std::string run, pend; if (S.running) run = queue_item(*S.running); for (auto& j : S.schedule_order()) pend += (pend.empty() ? "" : ",") + queue_item(*j);
    rs.json(200, "{\"queue_running\":[" + run + "],\"queue_pending\":[" + pend + "]}"); });
  sv.on("POST", "/prompt", [](const srv::Request& rq, srv::Response& rs) { if (not_ready(rs)) return; auto j = std::make_shared<Job>();
    try { Js b = mref::parse_js(rq.body); const Js* g = need(b, "prompt", Js::Obj, "the node graph"); if (const Js* c = b.find("client_id"); c && c->t == Js::Str) j->client = c->s; j->user = j->client.empty() ? "comfy" : j->client;
      if (const Js* x = b.find("extra_data"); x && x->t == Js::Obj) { j->meta = mref::to_json(*x); if (const Js* u = x->find("user_id"); u && u->t == Js::Str && !u->s.empty()) j->user = u->s; }
      const Js* samp = nullptr; const Js* save = nullptr;
      for (auto& kv : g->o) { const Js* ct = kv.second.find("class_type"); if (!ct || ct->t != Js::Str) continue; if (ct->s == "Magi2Sampler" && !samp) { samp = &kv.second; j->sampler_node = kv.first; } if (ct->s == "SaveVideo" && !save) { save = &kv.second; j->save_node = kv.first; } }
      if (!samp) throw Bad("the graph has no node of class_type \"Magi2Sampler\""); if (!save) throw Bad("the graph has no node of class_type \"SaveVideo\"");
      j->prefix = need(*need(*save, "inputs", Js::Obj, "an object"), "filename_prefix", Js::Str, "a string")->s; check_prefix(j->prefix); j->graph = mref::to_json(*g);
      try { fill_params(*j, *need(*samp, "inputs", Js::Obj, "an object")); } catch (const Bad& e) { return comfy_node_error(rs, j->sampler_node, j->save_node, e.what()); }
    } catch (const Bad& e) { return comfy_error(rs, 400, "invalid_prompt", e.what()); } catch (const std::exception& e) { return comfy_error(rs, 400, "invalid_json", e.what()); }
    // queued like in ComfyUI: the dispatcher treats any non-2xx answer as a rejected prompt, so "busy" must not be an error
    j->id = uuid4(); std::string why; long pos = 0; if (!submit(j, false, why, pos)) return comfy_error(rs, 503, "queue_full", why);
    rs.json(200, "{\"prompt_id\":" + jstr(j->id) + ",\"number\":" + std::to_string(j->number) + ",\"node_errors\":{}}"); });
  sv.on("POST", "/queue", [](const srv::Request& rq, srv::Response& rs) { try { Js b = mref::parse_js(rq.body.empty() ? "{}" : rq.body); if (const Js* d = b.find("delete"); d && d->t == Js::Arr) for (auto& e : d->a) if (e.t == Js::Str) cancel_job(e.s);
      if (const Js* c = b.find("clear"); c && c->t == Js::Bool && c->b) { std::vector<std::string> ids; { std::lock_guard<std::mutex> l(S.m); for (auto& q : S.queued) ids.push_back(q->id); } for (auto& id : ids) cancel_job(id); } rs.json(200, "{}"); } catch (const std::exception& e) { rs.error(400, e.what()); } });
  sv.on("POST", "/interrupt", [](const srv::Request& rq, srv::Response& rs) { std::string id; try { if (!trim(rq.body).empty()) { Js b = mref::parse_js(rq.body); if (const Js* p = b.find("prompt_id"); p && p->t == Js::Str) id = p->s; } } catch (const std::exception&) {}
    if (id.empty()) { std::lock_guard<std::mutex> l(S.m); if (S.running) S.running->cancel = true; } else cancel_job(id, true); rs.json(200, "{}"); });
  sv.on("GET", "/history", [](const srv::Request& rq, srv::Response& rs) { std::lock_guard<std::mutex> l(S.m); std::string o;
    if (rq.path == "/history" || rq.path == "/history/") { long max = atol(rq.param("max_items", "200").c_str()); for (auto it = S.order.rbegin(); it != S.order.rend() && max-- > 0; ++it) { auto h = S.hist.find(*it); if (h != S.hist.end()) o += (o.empty() ? "" : ",") + jstr(*it) + ":" + history_entry(*h->second); } }
    else { const std::string id = rq.path.substr(9); auto h = S.hist.find(id); if (h != S.hist.end()) o = jstr(id) + ":" + history_entry(*h->second); }
    rs.json(200, "{" + o + "}"); }, true);
  sv.on("POST", "/history", [](const srv::Request& rq, srv::Response& rs) { try { Js b = mref::parse_js(rq.body.empty() ? "{}" : rq.body); std::lock_guard<std::mutex> l(S.m);
      if (const Js* d = b.find("delete"); d && d->t == Js::Arr) for (auto& e : d->a) { S.hist.erase(e.s); S.order.erase(std::remove(S.order.begin(), S.order.end(), e.s), S.order.end()); }
      if (const Js* c = b.find("clear"); c && c->t == Js::Bool && c->b) { S.hist.clear(); S.order.clear(); } persist_history(); rs.json(200, "{}"); } catch (const std::exception& e) { rs.error(400, e.what()); } });
  sv.on("GET", "/view", [](const srv::Request& rq, srv::Response& rs) { const std::string type = rq.param("type", "output"), sub = rq.param("subfolder"), fn = rq.param("filename");
    if ((type != "output" && type != "input") || fn.empty() || fn.find('/') != std::string::npos || !safe_rel(fn) || (!sub.empty() && !safe_rel(sub))) return rs.error(400, "bad file reference");
    const std::string p = cfg.root + "/" + type + (sub.empty() ? "" : "/" + sub) + "/" + fn; if (!is_file(p)) return rs.error(404, "file not found"); rs.file = p; });
  sv.on("POST", "/upload/image", [](const srv::Request& rq, srv::Response& rs) { std::string sub, name, data; bool overwrite = false, have = false;
    for (auto& p : rq.multipart()) { if (p.name == "image") { name = p.filename; data = p.data; have = true; } else if (p.name == "subfolder") sub = trim(p.data); else if (p.name == "overwrite") overwrite = trim(p.data) == "true" || trim(p.data) == "1"; }
    const size_t sl = name.find_last_of("/\\"); if (sl != std::string::npos) name = name.substr(sl + 1);
    if (!have || name.empty() || !safe_rel(name) || (!sub.empty() && !safe_rel(sub))) return rs.error(400, "a multipart field \"image\" with a file name is required (optional: subfolder, overwrite)");
    // a file this worker cannot use as a reference image is refused here, with the reason, instead of failing a job later
    if (cfg.ref_encoder == "native") { try { mref::img::decode_image((const uint8_t*)data.data(), data.size()); } catch (const std::exception& e) { return rs.error(400, std::string("this file cannot be used as a reference image: ") + e.what()); } }
    const std::string dir = cfg.root + "/input" + (sub.empty() ? "" : "/" + sub); mkdirs(dir); std::string fn = name;
    if (!overwrite) { int k = 1; const size_t dot = name.rfind('.'); while (is_file(dir + "/" + fn)) fn = (dot == std::string::npos ? name : name.substr(0, dot)) + " (" + std::to_string(k++) + ")" + (dot == std::string::npos ? "" : name.substr(dot)); }
    if (!write_atomic(dir + "/" + fn, data)) return rs.error(500, "could not store the file"); rs.json(200, "{\"name\":" + jstr(fn) + ",\"subfolder\":" + jstr(sub) + ",\"type\":\"input\"}"); });
  auto cleanup = [](const srv::Request& rq, srv::Response& rs) { const std::string token = trim(slurp(cfg.token_file)); if (token.empty()) return rs.error(503, "cleanup token not configured on this worker");
    const std::string got = rq.header("x-mobvision-token"); unsigned char diff = got.size() != token.size(); for (size_t i = 0; i < token.size(); ++i) diff |= (unsigned char)(token[i] ^ (i < got.size() ? got[i] : 0)); if (diff) return rs.error(401, "a valid X-Mobvision-Token header is required");
    std::string job; try { Js b = mref::parse_js(rq.body); if (const Js* v = b.find("job"); v && v->t == Js::Str) job = srv::lower(trim(v->s)); } catch (const std::exception&) { return rs.error(400, "a JSON body is expected"); }
    if (!is_hex32(job)) return rs.error(400, "job must be 32 hex characters");
    std::vector<std::string> removed; for (const char* kind : {"output", "latents"}) { const std::string dir = cfg.root + "/" + kind + "/mvh3"; for (auto& n : list_dir(dir, job.c_str())) if ((n == job || n.compare(0, 33, job + "_") == 0) && is_file(dir + "/" + n) && unlink((dir + "/" + n).c_str()) == 0) removed.push_back(std::string(kind) + "/mvh3/" + n); }
    const std::string in = cfg.root + "/input/mvh3/" + job; if (is_dir(in)) { bool all = true; for (auto& n : list_dir(in, "")) { if (n == "." || n == "..") continue; all = all && is_file(in + "/" + n) && unlink((in + "/" + n).c_str()) == 0; } if (all && rmdir(in.c_str()) == 0) removed.push_back("input/mvh3/" + job + "/"); }
    { std::lock_guard<std::mutex> l(S.m); std::vector<std::string> ids; for (auto& kv : S.hist) if (kv.second->prefix == "mvh3/" + job) ids.push_back(kv.first); for (auto& id : ids) { S.hist.erase(id); S.order.erase(std::remove(S.order.begin(), S.order.end(), id), S.order.end()); } if (!ids.empty()) persist_history(); }
    logf("cleanup for %s removed %zu item(s)", job.c_str(), removed.size()); rs.json(200, "{\"job\":" + jstr(job) + ",\"removed\":" + jarr(removed) + "}"); };
  sv.on("POST", "/mobvision/cleanup", cleanup); sv.on("POST", "/api/mobvision/cleanup", cleanup);
  auto temps = [](const srv::Request&, srv::Response& rs) { const std::string g = gpus_json(); if (g.empty()) return rs.error(503, "no amdgpu render node found"); rs.json(200, "{\"gpu\":" + g.substr(0, g.find("},{") == std::string::npos ? g.size() : g.find("},{") + 1) + ",\"gpus\":[" + g + "]}"); };
  sv.on("GET", "/gpu_temps", temps); sv.on("GET", "/api/gpu_temps", temps);
  sv.on("GET", "/system_stats", [](const srv::Request&, srv::Response& rs) { rs.json(200, std::string("{\"system\":{\"os\":\"posix\",\"comfyui_version\":") + jstr(kVersion) + ",\"magi2\":true},\"devices\":[" + gpus_json() + "]}"); });
  // ----- native API
  sv.on("GET", "/api/v1/status", [](const srv::Request&, srv::Response& rs) { std::lock_guard<std::mutex> l(S.m);
    rs.json(200, std::string("{\"version\":") + jstr(kVersion) + ",\"model\":\"magi-2\",\"engine\":" + jstr(g_ready == 1 ? "ready" : g_ready == 0 ? "loading" : "failed") + ",\"message\":" + jstr(g_ready == 1 ? "" : g_ready_msg) + ",\"running\":" + (S.running ? job_json(*S.running, 0) : "null") +
      ",\"queued\":" + std::to_string(S.queued.size()) + ",\"finished\":" + std::to_string(S.order.size()) + ",\"limits\":{\"max_queue\":" + std::to_string(cfg.max_queue) + ",\"max_per_user\":" + std::to_string(cfg.max_per_user) + ",\"max_clip_tokens\":" + std::to_string(kMaxClipRows) + ",\"max_video_rows\":" + std::to_string(kMaxVideoRows) + ",\"max_refine_tokens\":" + std::to_string(kMaxRefineRows) + "},\"refiner\":" + (cfg.refiner.empty() ? "false" : "true") + ",\"gpus\":[" + gpus_json() + "]}"); });
  sv.on("POST", "/api/v1/jobs", [](const srv::Request& rq, srv::Response& rs) { if (not_ready(rs)) return; auto j = std::make_shared<Job>();
    try { Js b = mref::parse_js(rq.body); if (b.t != Js::Obj) throw Bad("a JSON object is expected"); j->user = need(b, "user_id", Js::Str, "a string")->s; if (j->user.empty() || j->user.size() > 200) throw Bad("\"user_id\" must be 1-200 characters");
      if (const Js* c = b.find("client_id"); c && c->t == Js::Str) j->client = c->s; if (const Js* m = b.find("meta"); m && m->t != Js::Null) j->meta = mref::to_json(*m);
      fill_params(*j, b); j->id = uuid4(); std::string hex; for (char c : j->id) if (c != '-') hex += c; j->prefix = "jobs/" + hex; if (const Js* p = b.find("filename_prefix"); p && p->t == Js::Str) j->prefix = p->s; check_prefix(j->prefix);
    } catch (const Bad& e) { return rs.error(400, e.what()); } catch (const std::exception& e) { return rs.error(400, std::string("invalid JSON: ") + e.what()); }
    std::string why; long pos = 0; if (!submit(j, false, why, pos)) return rs.error(429, why); rs.json(202, "{\"job_id\":" + jstr(j->id) + ",\"number\":" + std::to_string(j->number) + ",\"position\":" + std::to_string(pos) + "}"); });
  // refine a finished job from its saved latents: a new job (text -> refiner -> decode), queued like any other
  sv.on("POST", "/api/v1/jobs/", [](const srv::Request& rq, srv::Response& rs) { if (not_ready(rs)) return; std::string id = rq.path.substr(13); if (id.size() < 8 || id.compare(id.size() - 7, 7, "/refine")) return rs.error(404, "unknown call"); id = id.substr(0, id.size() - 7);
    auto j = std::make_shared<Job>();
    try { { std::lock_guard<std::mutex> l(S.m); JobP src = S.find(id); if (!src) return rs.error(404, "no such job"); if (src->st != Job::Done) return rs.error(409, "the job has not finished (state: " + std::string(st_name(src->st)) + ")");
        if (!src->source.empty()) return rs.error(409, "that job is itself a refinement; refine its source job " + src->source);
        j->user = src->user; j->prompt = src->prompt; j->negative = src->negative; j->has_negative = src->has_negative; j->hint = src->hint; j->images = src->images; j->seed = src->seed; j->steps = src->steps; j->W = src->W; j->H = src->H; j->seconds = src->seconds; j->source = src->id;
        j->src_latents = cfg.root + "/latents" + (src->out_sub.empty() ? "" : "/" + src->out_sub) + "/" + src->out_file.substr(0, src->out_file.size() - 4) + ".safetensors"; }
      if (!is_file(j->src_latents)) return rs.error(409, "the latents of that job are no longer on the worker");
      Js b = mref::parse_js(trim(rq.body).empty() ? "{}" : rq.body); if (b.t != Js::Obj) throw Bad("a JSON object is expected");
      if (const Js* u = b.find("user_id"); u && u->t == Js::Str && !u->s.empty()) { if (u->s.size() > 200) throw Bad("\"user_id\" must be 1-200 characters"); j->user = u->s; }
      if (const Js* c = b.find("client_id"); c && c->t == Js::Str) j->client = c->s; if (const Js* m = b.find("meta"); m && m->t != Js::Null) j->meta = mref::to_json(*m);
      fill_refine(*j, b, true); j->id = uuid4(); std::string hex; for (char c : j->id) if (c != '-') hex += c; j->prefix = "jobs/" + hex; if (const Js* p = b.find("filename_prefix"); p && p->t == Js::Str) j->prefix = p->s; check_prefix(j->prefix);
    } catch (const Bad& e) { return rs.error(400, e.what()); } catch (const std::exception& e) { return rs.error(400, std::string("invalid JSON: ") + e.what()); }
    std::string why; long pos = 0; if (!submit(j, false, why, pos)) return rs.error(429, why); rs.json(202, "{\"job_id\":" + jstr(j->id) + ",\"number\":" + std::to_string(j->number) + ",\"position\":" + std::to_string(pos) + ",\"source_job\":" + jstr(j->source) + "}"); }, true);
  sv.on("GET", "/api/v1/jobs", [](const srv::Request& rq, srv::Response& rs) { std::lock_guard<std::mutex> l(S.m);
    if (rq.path.size() > 13) { std::string id = rq.path.substr(13); const bool video = id.size() > 6 && id.substr(id.size() - 6) == "/video"; if (video) id = id.substr(0, id.size() - 6); JobP j = S.find(id); if (!j) return rs.error(404, "no such job");
      if (video) { if (j->st != Job::Done) return rs.error(409, "the job has no video (state: " + std::string(st_name(j->st)) + ")"); rs.file = cfg.root + "/output" + (j->out_sub.empty() ? "" : "/" + j->out_sub) + "/" + j->out_file; return; }
      long pos = -1; if (j->st == Job::Running) pos = 0; else if (j->st == Job::Queued) { pos = S.running ? 1 : 0; for (auto& o : S.schedule_order()) { if (o == j) break; ++pos; } } return rs.json(200, job_json(*j, pos)); }
    const std::string user = rq.param("user_id"), state = rq.param("state"); long max = atol(rq.param("limit", "100").c_str()); std::string o; auto add = [&](const Job& j, long pos) { if ((!user.empty() && j.user != user) || (!state.empty() && state != st_name(j.st))) return; o += (o.empty() ? "" : ",") + job_json(j, pos); };
    if (S.running) add(*S.running, 0); long pos = S.running ? 1 : 0; for (auto& j : S.schedule_order()) add(*j, pos++); for (auto it = S.order.rbegin(); it != S.order.rend() && max-- > 0; ++it) { auto h = S.hist.find(*it); if (h != S.hist.end()) add(*h->second, -1); }
    rs.json(200, "{\"jobs\":[" + o + "]}"); }, true);
  sv.on("DELETE", "/api/v1/jobs/", [](const srv::Request& rq, srv::Response& rs) { const std::string id = rq.path.substr(13); if (cancel_job(id)) return rs.json(200, "{\"cancelled\":" + jstr(id) + "}"); std::lock_guard<std::mutex> l(S.m); if (S.hist.count(id)) return rs.error(409, "the job has already finished"); rs.error(404, "no such job"); }, true);
}

// ---------------------------------------------------------------------------------------------------- main
static srv::Server* g_server = nullptr;
static void on_signal(int) { static const char m[] = "magi2d: signal received, stopping\n"; ssize_t w = write(1, m, sizeof m - 1); (void)w; if (g_server) g_server->stop(); }
int main(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; i += 2) { const std::string k = argv[i], v = argv[i + 1];
    if (k == "--port") cfg.port = atoi(v.c_str()); else if (k == "--root") cfg.root = v; else if (k == "--ckpt") cfg.ckpt = v; else if (k == "--te") cfg.te = v; else if (k == "--tok") cfg.tok = v; else if (k == "--neg-file") cfg.neg_file = v; else if (k == "--token-file") cfg.token_file = v;
    else if (k == "--python") cfg.python = v; else if (k == "--worker") cfg.worker = v; else if (k == "--wan-vae") cfg.wan_vae = v; else if (k == "--turbo-vae") cfg.turbo_vae = v; else if (k == "--audio-vae") cfg.audio_vae = v; else if (k == "--fork") cfg.fork = v; else if (k == "--refiner") cfg.refiner = v; else if (k == "--ref-encoder") cfg.ref_encoder = v; else if (k == "--video-decoder") cfg.video_decoder = v; else if (k == "--audio-decoder") cfg.audio_decoder = v; else if (k == "--muxer") cfg.muxer = v; else if (k == "--aac-kbps") cfg.aac_kbps = atoi(v.c_str()); else if (k == "--crf") cfg.crf = atoi(v.c_str()); else if (k == "--shm") cfg.shm = v; else if (k == "--vae-gpu") cfg.vae_gpu = atoi(v.c_str());
    else if (k == "--gpus") { cfg.gpus = v; const char* q = v.c_str(); for (int r = 0; r < NR; ++r) { cfg.devs[r] = atoi(q); q = strchr(q, ',') ? strchr(q, ',') + 1 : q; } } else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; } }
  if (cfg.ckpt.empty() || cfg.te.empty() || cfg.wan_vae.empty() || cfg.turbo_vae.empty() || cfg.audio_vae.empty()) { fprintf(stderr, "usage: magi2d --ckpt <dir> --te <file> --wan-vae <file> --turbo-vae <file> --audio-vae <file> [--port 8192] [--root dir] [--gpus 0,1,2,3] [--vae-gpu 3]\n"); return 2; }
  for (const char* d : {"input", "output", "latents", "work", "state"}) mkdirs(cfg.root + "/" + d);
  if (cfg.needs_worker()) logf("%s starting: port %d, root %s, GPUs %s, Python side-process on GPU %d", kVersion, cfg.port, cfg.root.c_str(), cfg.gpus.c_str(), cfg.vae_gpu); else logf("%s starting: port %d, root %s, GPUs %s", kVersion, cfg.port, cfg.root.c_str(), cfg.gpus.c_str());
  if (cfg.needs_worker()) VAE.start();   // before any HIP call and before threads exist
  load_history();
  srv::Server sv; g_server = &sv; routes(sv);
  sv.ws_open = [](const srv::Request& rq, std::shared_ptr<srv::WsConn> c) { c->client = rq.param("clientId"); hub.add(c); long n; { std::lock_guard<std::mutex> l(S.m); n = (long)S.queued.size() + (S.running ? 1 : 0); }
    c->send_text("{\"type\":\"status\",\"data\":{\"status\":{\"exec_info\":{\"queue_remaining\":" + std::to_string(n) + "}},\"sid\":" + jstr(c->client) + "}}"); };
  sv.ws_close = [](std::shared_ptr<srv::WsConn> c) { hub.drop(c); };
  signal(SIGTERM, on_signal); signal(SIGINT, on_signal);
  std::thread worker; std::thread loader([&] {   // the API answers (503 on job calls) while the weights load
    try { double t0 = now_ms(); TE.reset(new TextEnc(cfg.te, cfg.tok)); logf("text encoder mapped (%.1f s)", (now_ms() - t0) / 1000);
      const std::string cache = cfg.root + "/state/negative_default.safetensors"; const std::string neg_text = mref::m2p::strip(mref::read_file(cfg.neg_file)); bool have = false;
      if (is_file(cache)) { mref::SafetensorsFile f(cache); auto it = f.meta.find("sha"); auto& t = f.tensors.at("cond"); if (it != f.meta.end() && it->second == srv::b64(srv::sha1(neg_text))) { g_neg.assign((const float*)t.data, (const float*)t.data + t.numel()); g_neg_T = t.shape[1]; have = true; } }
      if (!have) { t0 = now_ms(); TextOut n = TE->encode(neg_text, 0, "never"); g_neg = n.feats; g_neg_T = n.T; mref::StOut o; o.add("cond", {1, n.T, mref::Qwen35::kHidden}, g_neg); o.meta["sha"] = srv::b64(srv::sha1(neg_text)); o.save(cache); logf("default negative prompt encoded: %ld tokens (%.1f s), cached", n.T, (now_ms() - t0) / 1000); }
      else logf("default negative prompt: %ld tokens (from cache)", g_neg_T);
      t0 = now_ms(); mref::Checkpoint* ck = new mref::Checkpoint(cfg.ckpt, "magi2_preview_int8_convrot.safetensors.index.json"); E4.reset(new Engine4(*ck, cfg.devs)); logf("engine ready on 4 GPUs: %.2f GB of weights resident per card (%.1f s)", E4->res[0]->resident_bytes / 1e9, (now_ms() - t0) / 1000);
      if (cfg.video_decoder == "native") { t0 = now_ms(); mref::Checkpoint tck{cfg.turbo_vae}; VD.reset(new vdec::Decoder(std::vector<int>(cfg.devs, cfg.devs + NR))); VD->build(tck); logf("native video decoder ready on 4 GPUs: %.2f GB resident per card (%.1f s)", VD->cards[0]->resident / 1e9, (now_ms() - t0) / 1000); }
      else logf("video decoder: the fork's PyTorch decoder in the side-process");
      if (cfg.audio_decoder == "native" && VD) { t0 = now_ms(); mref::Checkpoint* ack = new mref::Checkpoint(cfg.audio_vae); AD.reset(new mref::avae::Decoder(*ack)); logf("native audio decoder ready on the CPU (%.1f s)", (now_ms() - t0) / 1000); }
      else logf("audio decoder: the fork's PyTorch decoder in the side-process");
      logf("MP4: %s; H.264 CRF %d, AAC %d kb/s", (AD && cfg.muxer == "native") ? "written here (x264 and the AAC encoder linked statically)" : "written by the side-process (PyAV)", cfg.crf, cfg.aac_kbps);
      if (!cfg.refiner.empty()) { g_rck.reset(new mref::Checkpoint(cfg.refiner)); logf("refiner checkpoint mapped (its weights are loaded per refining job)"); } else logf("no refiner configured: jobs cannot ask for \"refine\"");
      if (cfg.ref_encoder == "native") { t0 = now_ms(); mref::Checkpoint wck{cfg.wan_vae}; RE.reset(new mref::wenc::Encoder(wck)); logf("native reference-image encoder ready on the CPU: PNG / JPEG, Wan 2.2 encoder in fp32 (%.1f s)", (now_ms() - t0) / 1000); }
      else logf("reference images: Pillow and the fork's PyTorch encoder in the side-process");
      if (cfg.needs_worker()) { Js p = VAE.call("{\"op\":\"ping\"}", 600); logf("VAE worker (Python side-process) ready on %s", p.find("device") ? p.find("device")->s.c_str() : "?"); }
      else logf("no Python side-process: every stage runs in this process");
      g_ready = 1; worker = std::thread(worker_loop); logf("ready: accepting jobs on port %d", cfg.port);
    } catch (const std::exception& e) { g_ready_msg = std::string("startup failed: ") + e.what(); g_ready = -1; logf("ERROR: %s", g_ready_msg.c_str()); } });
  const bool ok = sv.serve(cfg.port);
  { std::lock_guard<std::mutex> l(S.m); S.stopping = true; if (S.running) S.running->cancel = true; S.cv.notify_all(); }
  loader.join(); if (worker.joinable()) worker.join(); VAE.stop(); logf("stopped"); return ok ? 0 : 1;
}
