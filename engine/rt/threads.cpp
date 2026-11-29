// Our own thread pool behind the compiler's OpenMP pragmas: the run-time library for `#pragma omp`, written here.
//
// The code base marks its parallel loops with `#pragma omp parallel` / `for`. The compiler (AMD clang 22: LLVM's "kmp" interface)
// outlines every parallel region into a function and emits calls into a run-time library that must run that function on several
// threads and hand out loop iterations. That library was libomp.so, the last shared library of ours besides the C library and the
// ROCm runtime. This file implements those entry points on a small pool of our own, so the binary links no OpenMP library:
// compile with -fopenmp (the pragmas stay as they are), link this file instead of -lomp.
//
// Interface, read from the compiler's own runtime sources (ROCm/llvm-project tag rocm-7.2.4, openmp/runtime/src/kmp_csupport.cpp,
// kmp_sched.cpp, kmp_dispatch.cpp, kmp.h; local copies docs-cache/llvm-openmp-roc724-*). Implemented: exactly what our code makes
// the compiler call (nm -u magi2d): __kmpc_fork_call, __kmpc_global_thread_num, __kmpc_serialized_parallel and its end,
// __kmpc_for_static_init_{4,4u,8,8u}, __kmpc_for_static_fini, __kmpc_dispatch_init_{4,4u,8,8u}, __kmpc_dispatch_next_{4,4u,8,8u},
// __kmpc_dispatch_deinit, __kmpc_barrier, and the omp_* queries. Anything else (tasks, sections, critical, ordered, run-time
// reductions, ...) is deliberately absent: using such a construct gives a link error that names it.
//
// Design
//   - max_threads - 1 workers, created at the first parallel region (OMP_NUM_THREADS, else the hardware thread count).
//   - A region takes the workers that are idle at that moment plus the calling thread: its team is complete at once, so a barrier
//     can never wait for a thread that has not started. Two regions started at the same time from different threads (the audio
//     decoder beside the video decoder's host code) share the pool; a region inside a region runs on its caller (team of one).
//   - Idle workers spin for a short time (MAGI2_SPIN_US, default 5000) and then sleep on a futex. libomp spins for 200 ms by
//     default, which keeps every core busy between regions; here the cores are released 40 times sooner (the cards' cooling is
//     the limit on this box). The time must stay well above what waking a sleeping thread costs plus what the caller can lose to
//     the scheduler between two regions: measured, below about 2 ms some workers fall asleep during back-to-back regions and
//     every region then pays for waking them (65 us regions became 95-135 us); from 5 ms on back-to-back regions run as
//     with libomp. The price: a region after more than 5 ms of quiet has to wake the workers (0.2-0.8 ms).
//     How a waiting thread spins (one pause or many, with or without yielding the processor) made no measurable difference.
//   - MAGI2_THREADS_STATS=1 prints at exit how many regions ran and where the calling thread's time went.
//   - static schedule: contiguous shares, sizes differing by at most one (libomp's "balanced"); dynamic: a shared counter handing
//     out chunks; guided / auto / runtime are served as dynamic.
//   - The outlined function receives each captured variable as its own pointer argument (up to 64 here); it is called with a
//     fixed number of arguments, of which it reads the ones it has (x86-64 System V: the caller owns the argument area).
// Linux, x86-64 only.
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using micro_t = void (*)(int32_t*, int32_t*, ...);
constexpr int kMaxArgs = 64, kMaxThreads = 256;
struct alignas(64) Team {
  int n = 1; micro_t fn = nullptr; int argc = 0; void* argv[kMaxArgs];
  alignas(64) std::atomic<int> remaining{0};                                    // workers of this region still running
  alignas(64) std::atomic<int> loop_lock{0}; long loop_seq = 0; int64_t lb = 0, st = 1; uint64_t chunk = 1, trip = 0;   // the dynamic loop in progress
  alignas(64) std::atomic<uint64_t> next{0};                                    // its next unassigned iteration
  alignas(64) std::atomic<int> arrived{0}; std::atomic<unsigned> gen{0};        // barrier
};
struct Ctx { Team* team = nullptr; int tid = 0; long loops = 0; };              // where the current thread stands
thread_local Ctx tl; thread_local int32_t tl_gtid = -1; thread_local Team tl_serial; thread_local std::vector<std::pair<Ctx, Team*>> tl_stack;
struct alignas(64) Worker { std::atomic<int> go{0}; std::atomic<int> asleep{0}; std::atomic<int> busy{1}; Team* team = nullptr; int tid = 0; };
struct Pool { std::atomic<int> lock{0}; std::atomic<int> nworkers{0}; Worker* w[kMaxThreads]; std::atomic<int> max_threads{1}; long spin_us = 5000; std::atomic<int> gtids{0};
  Pool() { int n = 0; if (const char* e = getenv("OMP_NUM_THREADS")) n = atoi(e); if (n < 1) n = (int)std::thread::hardware_concurrency(); if (n < 1) n = 1; if (n > kMaxThreads) n = kMaxThreads; max_threads = n;
    if (const char* e = getenv("MAGI2_SPIN_US")) spin_us = atol(e); } };
Pool& pool() { static Pool* p = new Pool; return *p; }   // never destroyed: workers outlive main
inline long now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline void futex_wait(std::atomic<int>* a, int expect) { syscall(SYS_futex, (int*)a, FUTEX_WAIT_PRIVATE, expect, nullptr, nullptr, 0); }
inline void futex_wake(std::atomic<int>* a) { syscall(SYS_futex, (int*)a, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0); }
inline int32_t my_gtid() { if (tl_gtid < 0) tl_gtid = pool().gtids.fetch_add(1); return tl_gtid; }

// call the outlined function with its captured variables
#define A4(o) a[o], a[o + 1], a[o + 2], a[o + 3]
#define A16(o) A4(o), A4(o + 4), A4(o + 8), A4(o + 12)
void invoke(micro_t fn, int32_t* g, int32_t* b, int argc, void** a) {
  if (argc <= 4) fn(g, b, A4(0)); else if (argc <= 16) fn(g, b, A16(0)); else fn(g, b, A16(0), A16(16), A16(32), A16(48)); }
void run_slot(Team* t, int tid) { const Ctx saved = tl; tl.team = t; tl.tid = tid; tl.loops = 0; int32_t g = my_gtid(), b = tid; invoke(t->fn, &g, &b, t->argc, t->argv); tl = saved; }

void worker_main(Worker* w) { Pool& P = pool(); my_gtid();
  for (;;) { long t0 = 0; int spins = 0;
    while (!w->go.load(std::memory_order_acquire)) { _mm_pause();
      if ((++spins & 63) == 0) { const long t = now_us(); if (!t0) t0 = t; else if (t - t0 >= P.spin_us) {   // nothing came: sleep until woken
          w->asleep.store(1); if (!w->go.load()) futex_wait(&w->go, 0); w->asleep.store(0); t0 = 0; } } }
    w->go.store(0, std::memory_order_relaxed); Team* t = w->team; run_slot(t, w->tid);
    w->busy.store(0, std::memory_order_release);          // available again before the region is reported finished,
    t->remaining.fetch_sub(1, std::memory_order_release); // so the next region of the same caller finds every worker
  } }
void ensure_workers(Pool& P, int want) { if (P.nworkers.load(std::memory_order_acquire) >= want) return;
  while (P.lock.exchange(1, std::memory_order_acquire)) _mm_pause();
  for (int i = P.nworkers.load(); i < want && i < kMaxThreads - 1; ++i) { Worker* w = new Worker; P.w[i] = w; w->busy.store(0); std::thread(worker_main, w).detach(); P.nworkers.store(i + 1, std::memory_order_release); }
  P.lock.store(0, std::memory_order_release); }
inline void wait_until_zero(std::atomic<int>& v) { int spins = 0; while (v.load(std::memory_order_acquire) != 0) { if (++spins < 200000) _mm_pause(); else sched_yield(); } }
inline Team* cur() { return tl.team ? tl.team : &tl_serial; }

template <class T, class ST, class UT> void static_init(int32_t sched, int32_t* plast, T* plower, T* pupper, ST* pstride, ST incr, ST chunk) {
  sched &= 0x1FFFFFFF; Team* t = cur(); const UT nth = (UT)t->n, tid = (UT)tl.tid;
  if (incr > 0 ? (*pupper < *plower) : (*plower < *pupper)) { if (plast) *plast = 0; *pstride = incr; return; }   // no iterations
  if (nth == 1) { if (plast) *plast = 1; *pstride = incr > 0 ? (ST)(*pupper - *plower + 1) : -(ST)(*plower - *pupper + 1); return; }
  const UT trip = incr == 1 ? (UT)(*pupper - *plower) + 1 : incr == -1 ? (UT)(*plower - *pupper) + 1 : incr > 0 ? (UT)(*pupper - *plower) / (UT)incr + 1 : (UT)(*plower - *pupper) / (UT)(-incr) + 1;
  if (sched == 33) {   // static with a chunk size: thread tid takes chunk number tid of every round of nth chunks; the caller steps by the stride
    if (chunk < 1) chunk = 1; else if ((UT)chunk > trip) chunk = (ST)trip; const UT nchunks = trip / (UT)chunk + (trip % (UT)chunk ? 1 : 0); const ST span = chunk * incr;
    if (nchunks < nth) { *pstride = span * (ST)nchunks; if (tid < nchunks) { *plower = *plower + (T)(span * (ST)tid); *pupper = *plower + (T)(span - incr); } else *plower = *pupper + (T)(incr > 0 ? 1 : -1); }
    else { *pstride = span * (ST)nth; *plower = *plower + (T)(span * (ST)tid); *pupper = *plower + (T)(span - incr); }
    if (plast) *plast = (tid == (nchunks - 1) % nth); return; }
  if (trip < nth) { if (tid < trip) *pupper = *plower = *plower + (T)((ST)tid * incr); else *plower = *pupper + (T)(incr > 0 ? 1 : -1); if (plast) *plast = (tid == trip - 1); }
  else { const UT small = trip / nth, extras = trip % nth; *plower += (T)(incr * (ST)(tid * small + (tid < extras ? tid : extras))); *pupper = *plower + (T)((ST)small * incr - (tid < extras ? 0 : incr)); if (plast) *plast = (tid == nth - 1); }
  *pstride = (ST)trip; }
template <class T, class ST, class UT> void dispatch_init(T lb, T ub, ST st, ST chunk) { Team* t = cur(); const long seq = ++tl.loops;   // the first thread to reach this loop sets it up for the team
  while (t->loop_lock.exchange(1, std::memory_order_acquire)) _mm_pause();
  if (t->loop_seq < seq) { t->loop_seq = seq; t->lb = (int64_t)lb; t->st = (int64_t)st; t->chunk = chunk < 1 ? 1 : (uint64_t)chunk;
    t->trip = st > 0 ? (ub >= lb ? (uint64_t)((UT)(ub - lb) / (UT)st) + 1 : 0) : st < 0 ? (lb >= ub ? (uint64_t)((UT)(lb - ub) / (UT)(-st)) + 1 : 0) : 0; t->next.store(0, std::memory_order_relaxed); }
  t->loop_lock.store(0, std::memory_order_release); }
template <class T, class ST> int dispatch_next(int32_t* plast, T* plb, T* pub, ST* pst) { Team* t = cur(); if (t->next.load(std::memory_order_relaxed) >= t->trip) return 0;
  const uint64_t i0 = t->next.fetch_add(t->chunk, std::memory_order_relaxed); if (i0 >= t->trip) return 0; const uint64_t i1 = (i0 + t->chunk < t->trip ? i0 + t->chunk : t->trip) - 1;
  *plb = (T)(t->lb + (int64_t)i0 * t->st); *pub = (T)(t->lb + (int64_t)i1 * t->st); if (pst) *pst = (ST)t->st; if (plast) *plast = i1 == t->trip - 1; return 1; }
}  // namespace

// MAGI2_THREADS_STATS=1: at exit, how many regions ran, with how many threads, and where the caller's time went
struct Stats { bool on = false; std::atomic<long> regions{0}, nested{0}, threads{0}, small{0}, us_wake{0}, us_own{0}, us_join{0};
  Stats() { on = getenv("MAGI2_THREADS_STATS") != nullptr; }
  ~Stats() { if (on && regions.load()) fprintf(stderr, "threads.cpp: %ld regions (+%ld nested, run on their caller), %.1f threads on average, %ld with fewer than all; caller's time: starting workers %.3f s, own share %.3f s, waiting for the others %.3f s\n",
      regions.load(), nested.load(), (double)threads.load() / regions.load(), small.load(), us_wake.load() * 1e-6, us_own.load() * 1e-6, us_join.load() * 1e-6); } };
Stats g_stats;
extern "C" {
struct ident_t;
void __kmpc_fork_call(ident_t*, int32_t argc, micro_t fn, ...) { Pool& P = pool(); Team t; t.fn = fn; t.argc = argc; const long s0 = g_stats.on ? now_us() : 0;
  if (argc > kMaxArgs) { fprintf(stderr, "threads.cpp: a parallel region captures %d variables, the limit is %d\n", argc, kMaxArgs); abort(); }
  va_list ap; va_start(ap, fn); for (int i = 0; i < argc; ++i) t.argv[i] = va_arg(ap, void*); va_end(ap); for (int i = argc; i < kMaxArgs; ++i) t.argv[i] = nullptr;
  Worker* got[kMaxThreads]; int k = 0; const int want = P.max_threads.load(std::memory_order_relaxed) - 1;
  if (!tl.team && want > 0) { ensure_workers(P, want); const int nw = P.nworkers.load(std::memory_order_acquire);
    for (int i = 0; i < nw && k < want; ++i) { int idle = 0; if (!P.w[i]->busy.load(std::memory_order_relaxed) && P.w[i]->busy.compare_exchange_strong(idle, 1, std::memory_order_acquire)) got[k++] = P.w[i]; } }
  t.n = k + 1; t.remaining.store(k, std::memory_order_relaxed);
  for (int i = 0; i < k; ++i) { Worker* w = got[i]; w->team = &t; w->tid = i + 1; w->go.store(1); if (w->asleep.load()) futex_wake(&w->go); }
  if (!g_stats.on) { run_slot(&t, 0); wait_until_zero(t.remaining); return; }
  const long s1 = now_us(); run_slot(&t, 0); const long s2 = now_us(); wait_until_zero(t.remaining); const long s3 = now_us();
  if (tl.team) { g_stats.nested++; return; } g_stats.regions++; g_stats.threads += t.n; if (t.n < want + 1) g_stats.small++; g_stats.us_wake += s1 - s0; g_stats.us_own += s2 - s1; g_stats.us_join += s3 - s2; }
int32_t __kmpc_global_thread_num(ident_t*) { return my_gtid(); }
// a region the compiler knows to be serial (an if clause that is false): the region's function is called directly in between
void __kmpc_serialized_parallel(ident_t*, int32_t) { Team* t = new Team; tl_stack.push_back({tl, t}); tl.team = t; tl.tid = 0; tl.loops = 0; }
void __kmpc_end_serialized_parallel(ident_t*, int32_t) { if (tl_stack.empty()) return; tl = tl_stack.back().first; delete tl_stack.back().second; tl_stack.pop_back(); }
void __kmpc_for_static_init_4(ident_t*, int32_t, int32_t sched, int32_t* plast, int32_t* pl, int32_t* pu, int32_t* ps, int32_t incr, int32_t chunk) { static_init<int32_t, int32_t, uint32_t>(sched, plast, pl, pu, ps, incr, chunk); }
void __kmpc_for_static_init_4u(ident_t*, int32_t, int32_t sched, int32_t* plast, uint32_t* pl, uint32_t* pu, int32_t* ps, int32_t incr, int32_t chunk) { static_init<uint32_t, int32_t, uint32_t>(sched, plast, pl, pu, ps, incr, chunk); }
void __kmpc_for_static_init_8(ident_t*, int32_t, int32_t sched, int32_t* plast, int64_t* pl, int64_t* pu, int64_t* ps, int64_t incr, int64_t chunk) { static_init<int64_t, int64_t, uint64_t>(sched, plast, pl, pu, ps, incr, chunk); }
void __kmpc_for_static_init_8u(ident_t*, int32_t, int32_t sched, int32_t* plast, uint64_t* pl, uint64_t* pu, int64_t* ps, int64_t incr, int64_t chunk) { static_init<uint64_t, int64_t, uint64_t>(sched, plast, pl, pu, ps, incr, chunk); }
void __kmpc_for_static_fini(ident_t*, int32_t) {}
void __kmpc_dispatch_init_4(ident_t*, int32_t, int32_t, int32_t lb, int32_t ub, int32_t st, int32_t chunk) { dispatch_init<int32_t, int32_t, uint32_t>(lb, ub, st, chunk); }
void __kmpc_dispatch_init_4u(ident_t*, int32_t, int32_t, uint32_t lb, uint32_t ub, int32_t st, int32_t chunk) { dispatch_init<uint32_t, int32_t, uint32_t>(lb, ub, st, chunk); }
void __kmpc_dispatch_init_8(ident_t*, int32_t, int32_t, int64_t lb, int64_t ub, int64_t st, int64_t chunk) { dispatch_init<int64_t, int64_t, uint64_t>(lb, ub, st, chunk); }
void __kmpc_dispatch_init_8u(ident_t*, int32_t, int32_t, uint64_t lb, uint64_t ub, int64_t st, int64_t chunk) { dispatch_init<uint64_t, int64_t, uint64_t>(lb, ub, st, chunk); }
int __kmpc_dispatch_next_4(ident_t*, int32_t, int32_t* plast, int32_t* plb, int32_t* pub, int32_t* pst) { return dispatch_next<int32_t, int32_t>(plast, plb, pub, pst); }
int __kmpc_dispatch_next_4u(ident_t*, int32_t, int32_t* plast, uint32_t* plb, uint32_t* pub, int32_t* pst) { return dispatch_next<uint32_t, int32_t>(plast, plb, pub, pst); }
int __kmpc_dispatch_next_8(ident_t*, int32_t, int32_t* plast, int64_t* plb, int64_t* pub, int64_t* pst) { return dispatch_next<int64_t, int64_t>(plast, plb, pub, pst); }
int __kmpc_dispatch_next_8u(ident_t*, int32_t, int32_t* plast, uint64_t* plb, uint64_t* pub, int64_t* pst) { return dispatch_next<uint64_t, int64_t>(plast, plb, pub, pst); }
void __kmpc_dispatch_deinit(ident_t*, int32_t) {}
// every thread of the team waits here until all have arrived
void __kmpc_barrier(ident_t*, int32_t) { Team* t = cur(); if (t->n == 1) return; const unsigned g = t->gen.load(std::memory_order_acquire);
  if (t->arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == t->n) { t->arrived.store(0, std::memory_order_relaxed); t->gen.fetch_add(1, std::memory_order_release); return; }
  int spins = 0; while (t->gen.load(std::memory_order_acquire) == g) { if (++spins < 200000) _mm_pause(); else sched_yield(); } }
int omp_get_max_threads(void) { return pool().max_threads.load(std::memory_order_relaxed); }
int omp_get_num_procs(void) { return (int)std::thread::hardware_concurrency(); }
int omp_get_num_threads(void) { return cur()->n; }
int omp_get_thread_num(void) { return tl.tid; }
int omp_in_parallel(void) { return tl.team != nullptr && tl.team->n > 1; }
void omp_set_num_threads(int n) { pool().max_threads.store(n < 1 ? 1 : n > kMaxThreads ? kMaxThreads : n, std::memory_order_relaxed); }
double omp_get_wtime(void) { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}
