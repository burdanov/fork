// Exhaustive left-normalized covering search for exactly eleven forks.
// Each pass picks a single phase, hitting a and a + 2*i modulo 6*i +/- 1.
// With --island both neighbours of the interval must remain uncovered.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <string_view>
#include <thread>
#include <vector>
using PhaseMask = unsigned long long;
struct CellSet {
  PhaseMask w[8]{};
  void set(int x) { w[x / 64] |= 1ull << (x % 64); }
  bool empty() const { return !(w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]); }
  int size() const {
    return int(std::popcount(w[0]) + std::popcount(w[1]) + std::popcount(w[2]) +
               std::popcount(w[3]) + std::popcount(w[4]) + std::popcount(w[5]) +
               std::popcount(w[6]) + std::popcount(w[7]));
  }
  int first() const {
    for (int j = 0; j < 8; j++)
      if (w[j])
        return 64 * j + std::countr_zero(w[j]);
    return -1;
  }
};
CellSet minus(CellSet a, const CellSet &b) {
  for (int j = 0; j < 8; j++)
    a.w[j] &= ~b.w[j];
  return a;
}
constexpr int pass_count = 22;
const int period[pass_count] = {5,  7,  11, 13, 17, 19, 23, 25, 29, 31, 35,
                                37, 41, 43, 47, 49, 53, 55, 59, 61, 65, 67};
struct Pass {
  CellSet hits[67];
  PhaseMask choices[512]{}, allowed = 0;
  bool legal[67]{};
};
Pass passes[pass_count];
int length;
CellSet interval;
std::atomic<int> done, work;
std::atomic<bool> found;
using Phases = std::array<int, pass_count>;
Phases solution;
struct Job {
  CellSet holes;
  Phases phase;
};
std::vector<Job> jobs;
thread_local PhaseMask visited;
struct alignas(64) Scores {
  __m512i lo, hi;
};
alignas(64) std::uint16_t second_tooth[pass_count][64];
// Each lane accumulates the weights in one residue class. Adding the lane
// shifted by the tooth separation gives the score of a phase. For p > 64
// the second tooth can use one of the three exceptional source lanes.
inline int histogram(int k, const std::uint16_t *cells, PhaseMask allowed, Scores &out) {
  int p = period[k];
  __m512i lo = _mm512_setzero_si512(), hi = lo, tail = lo;
  if (p <= 32) {
    for (int off = 0; off < length; off += p)
      lo = _mm512_add_epi16(lo, _mm512_loadu_si512(cells + off));
  } else if (p <= 64) {
    for (int off = 0; off < length; off += p) {
      lo = _mm512_add_epi16(lo, _mm512_loadu_si512(cells + off));
      hi = _mm512_add_epi16(hi, _mm512_loadu_si512(cells + off + 32));
    }
  } else {
    for (int off = 0; off < length; off += p) {
      lo = _mm512_add_epi16(lo, _mm512_loadu_si512(cells + off));
      hi = _mm512_add_epi16(hi, _mm512_loadu_si512(cells + off + 32));
      tail = _mm512_add_epi16(tail, _mm512_loadu_si512(cells + off + 64));
    }
  }
  out.lo =
      _mm512_add_epi16(lo, _mm512_permutex2var_epi16(lo, _mm512_load_si512(second_tooth[k]), hi));
  out.hi = p > 32 ? _mm512_add_epi16(hi, _mm512_permutex2var_epi16(
                                             lo, _mm512_load_si512(second_tooth[k] + 32), hi))
                  : _mm512_setzero_si512();
  if (p > 64) {
    for (int b = 0; b < 2; ++b) {
      auto ix = _mm512_load_si512(second_tooth[k] + 32 * b);
      auto special = _mm512_cmpge_epu16_mask(ix, _mm512_set1_epi16(64));
      auto sum = _mm512_add_epi16(b ? hi : lo, _mm512_permutexvar_epi16(ix, tail));
      if (b)
        out.hi = _mm512_mask_mov_epi16(out.hi, special, sum);
      else
        out.lo = _mm512_mask_mov_epi16(out.lo, special, sum);
    }
  }
  __m512i max_score = _mm512_max_epu16(_mm512_maskz_mov_epi16((__mmask32)allowed, out.lo),
                                       _mm512_maskz_mov_epi16((__mmask32)(allowed >> 32), out.hi));
  __m512i pair = _mm512_and_si512(_mm512_max_epu16(max_score, _mm512_srli_epi32(max_score, 16)),
                                  _mm512_set1_epi32(65535));
  return _mm512_reduce_max_epi32(pair);
}
inline PhaseMask candidates(const Scores &s, int threshold, PhaseMask allowed) {
  if (threshold <= 0)
    return allowed;
  // Scores are unsigned 16-bit. The smallest remaining period is 11 after
  // the base is fixed, so at most 94 cells of weight <= 400 contribute.
  auto t = _mm512_set1_epi16(std::bit_cast<std::int16_t>(static_cast<std::uint16_t>(threshold)));
  return allowed & (PhaseMask(_mm512_cmpge_epu16_mask(s.lo, t)) |
                    (PhaseMask(_mm512_cmpge_epu16_mask(s.hi, t)) << 32));
}
int rounds = 24;
bool island = false;
bool search(CellSet h, unsigned mask, Phases &phase, const PhaseMask *domains,
            const std::uint16_t *inherited = nullptr) {
  visited++;
  int need = h.size();
  if (!need) {
    // Complete the witness even if the remaining passes are unnecessary.
    for (auto m = mask; m; m &= m - 1) {
      int k = std::countr_zero(m);
      if (!domains[k])
        return false;
      phase[k] = std::countr_zero(domains[k]);
    }
    return true;
  }
  if (!mask)
    return false;
  int n = std::popcount(mask);
  if (n == 1) {
    int k = std::countr_zero(mask);
    PhaseMask options = passes[k].choices[h.first()] & domains[k];
    while (options) {
      int a = std::countr_zero(options);
      options &= options - 1;
      if (minus(h, passes[k].hits[a]).empty()) {
        phase[k] = a;
        return true;
      }
    }
    return false;
  }
  alignas(64) std::uint16_t cells[608]{};
  const auto one = _mm512_set1_epi16(1), initial = _mm512_set1_epi16(160),
             zero = _mm512_setzero_si512();

  auto mass0 = zero;
  for (int w = 0; w < 8; w++)
    for (int b = 0; b < 2; ++b) {
      auto v = inherited ? _mm512_load_si512(inherited + 64 * w + 32 * b) : initial;
      auto masked = _mm512_maskz_mov_epi16((__mmask32)(h.w[w] >> (32 * b)), v);
      _mm512_store_si512(cells + 64 * w + 32 * b, masked);
      mass0 = _mm512_add_epi32(mass0, _mm512_madd_epi16(masked, one));
    }
  Scores scores[pass_count];
  int max_score[pass_count];
  PhaseMask allowed[pass_count];
  for (auto m = mask; m; m &= m - 1) {
    int k = std::countr_zero(m);
    allowed[k] = domains[k];
  }
  int branch_size = 100, branch_pass = -1, weightedNeed = _mm512_reduce_add_epi32(mass0);
  // Any cover has weighted capacity at least equal to the weight of the
  // holes. Replacing the maximum of one pass by a candidate score must
  // preserve this necessary inequality. All weights are nonnegative.
  for (int it = 0;; ++it) {
    int sum = 0;
    for (auto m = mask; m; m &= m - 1) {
      int k = std::countr_zero(m);
      max_score[k] = histogram(k, cells, allowed[k], scores[k]);
      sum += max_score[k];
    }
    int slack = sum - weightedNeed;
    if (slack < 0)
      return false;
    for (auto m = mask; m; m &= m - 1) {
      int k = std::countr_zero(m);
      allowed[k] = candidates(scores[k], max_score[k] - slack, allowed[k]);
      int sz = std::popcount(allowed[k]);
      if (sz < branch_size) {
        branch_size = sz;
        branch_pass = k;
      }
    }
    if (it >= rounds || branch_size <= 1 || n < 7)
      break;

    // Adjust weights to penalize holes missed by the maximizing phases.
    // The update is heuristic; the next capacity bound remains exact.
    // All 512 cells fit in one vector. Intersect with the holes only after
    // counting overlaps, since each bit depends on that cell alone.
    auto seen = zero, repeated = zero, again = zero;
    for (auto m = mask; m; m &= m - 1) {
      int k = std::countr_zero(m);
      PhaseMask opts = candidates(scores[k], max_score[k], allowed[k]);
      int a = std::countr_zero(opts);
      auto cover = _mm512_loadu_si512(passes[k].hits[a].w);
      again = _mm512_or_si512(again, _mm512_and_si512(repeated, cover));
      repeated = _mm512_or_si512(repeated, _mm512_and_si512(seen, cover));
      seen = _mm512_or_si512(seen, cover);
    }
    auto active = _mm512_loadu_si512(h.w);
    CellSet once, multi, triple;
    _mm512_storeu_si512(once.w, _mm512_and_si512(seen, active));
    _mm512_storeu_si512(multi.w, _mm512_and_si512(repeated, active));
    _mm512_storeu_si512(triple.w, _mm512_and_si512(again, active));
    int mass = need - once.size() + multi.size() + 3 * triple.size();
    if (!mass)
      break;
    int step = std::clamp((19 * slack + 5 * mass) / (10 * mass), 1, 80);
    auto ds = _mm512_set1_epi16(static_cast<short>(step)), cap = _mm512_set1_epi16(400),
         total = zero;
    for (int w = 0; w < 8; ++w) {
      PhaseMask up = h.w[w] & ~once.w[w];
      PhaseMask dn = multi.w[w], twice = triple.w[w];
      for (int b = 0; b < 2; ++b) {
        auto cv = _mm512_load_si512(cells + 64 * w + 32 * b);
        auto u = (__mmask32)(up >> (b * 32)), d = (__mmask32)(dn >> (b * 32)),
             dd = (__mmask32)(twice >> (b * 32));
        cv = _mm512_mask_add_epi16(cv, u, cv, ds);
        cv = _mm512_min_epu16(cv, cap);
        cv = _mm512_mask_subs_epu16(cv, d, cv, ds);
        cv = _mm512_mask_subs_epu16(cv, dd, cv, ds);
        _mm512_store_si512(cells + 64 * w + 32 * b, cv);
        total = _mm512_add_epi32(total, _mm512_madd_epi16(cv, one));
      }
    }
    weightedNeed = _mm512_reduce_add_epi32(total);
  }

  // Capacity bound plus projection to a rare cell.
  int rare = -1;
  unsigned rarePasses = 0;
  if (n <= 8 || branch_size > 6) {
    for (int wi = 0; wi < 8; wi++)
      for (PhaseMask bits = h.w[wi]; bits; bits &= bits - 1) {
        int x = wi * 64 + std::countr_zero(bits), cnt = 0;
        unsigned covering_passes = 0;
        for (auto m = mask; m && cnt < branch_size; m &= m - 1) {
          int k = std::countr_zero(m);
          PhaseMask opt = passes[k].choices[x] & allowed[k];
          if (opt) {
            cnt += std::popcount(opt);
            covering_passes |= 1u << k;
          }
        }
        if (!cnt)
          return false;
        if (cnt < branch_size) {
          branch_size = cnt;
          rare = x;
          rarePasses = covering_passes;
        }
      }
  }
  if (rare < 0) {
    int k = branch_pass;
    for (PhaseMask opt = allowed[k]; opt; opt &= opt - 1) {
      int a = std::countr_zero(opt);
      phase[k] = a;
      if (search(minus(h, passes[k].hits[a]), mask ^ (1u << k), phase, allowed, cells))
        return true;
    }
  } else {
    // Enforce an ordering among passes which could take care of x.
    for (auto m = rarePasses; m; m &= m - 1) {
      int k = std::countr_zero(m);
      PhaseMask opt = allowed[k] & passes[k].choices[rare];
      for (PhaseMask t = opt; t; t &= t - 1) {
        int a = std::countr_zero(t);
        phase[k] = a;
        if (search(minus(h, passes[k].hits[a]), mask ^ (1u << k), phase, allowed, cells))
          return true;
      }
      allowed[k] &= ~opt;
      if (!allowed[k])
        return false;
    }
  }
  return false;
}
const int base_passes[]{0, 1, 7, 10, 15};
int base_mask = 0;
// Fix phases at 5, 7, 25, 35, 49. If a legal replacement leaves a subset
// of the holes, its subtree already subsumes the dominated phase.
// In island mode reflection preserves both uncovered neighbours.
void build_jobs(int k, CellSet h, Phases &phase) {
  if (k == 5) {
    jobs.push_back({h, phase});
    return;
  }
  int t = base_passes[k];
  for (PhaseMask opts = passes[t].allowed; opts; opts &= opts - 1) {
    int a = std::countr_zero(opts);
    if (island && k < 2) {
      bool tie = k == 0 || phase[0] == (length - 1 - 2 - phase[0] + 2 * period[0]) % period[0];
      int reflected = (length - 1 - 2 * (t / 2 + 1) - a + 2 * period[t]) % period[t];
      if (tie && a > reflected)
        continue;
    }
    CellSet remaining_a = minus(h, passes[t].hits[a]);
    bool redundant = false;
    if (k >= 2)
      for (PhaseMask others = passes[t].allowed; others && !redundant; others &= others - 1) {
        int b = std::countr_zero(others);
        if (a == b)
          continue;
        CellSet remaining_b = minus(h, passes[t].hits[b]);
        redundant = minus(remaining_b, remaining_a).empty() &&
                    (b < a || !minus(remaining_a, remaining_b).empty());
      }
    if (!redundant) {
      phase[t] = a;
      build_jobs(k + 1, remaining_a, phase);
    }
  }
}
void worker() {
  PhaseMask all[pass_count];
  for (int i = 0; i < pass_count; i++)
    all[i] = passes[i].allowed;
  while (!found) {
    int j = work.fetch_add(1);
    if (j >= int(jobs.size()))
      return;
    Job t = jobs[j];
    bool covered = search(t.holes, ((1u << pass_count) - 1) ^ base_mask, t.phase, all);
    // Ordinary masks represent phases 0..63. At modulus 65, phase 64 hits -1.
    // At modulus 67, enumerate every legal exceptional phase 64 or 65 here.
    for (int a = 64; a < period[pass_count - 1] && !covered; a++)
      if (passes[pass_count - 1].legal[a]) {
        CellSet h = minus(t.holes, passes[pass_count - 1].hits[a]);
        bool redundant = false;
        for (PhaseMask opts = all[pass_count - 1]; opts && !redundant; opts &= opts - 1) {
          int b = std::countr_zero(opts);
          redundant = minus(minus(t.holes, passes[pass_count - 1].hits[b]), h).empty();
        }
        if (!redundant) {
          t.phase[pass_count - 1] = a;
          covered = search(h, (((1u << pass_count) - 1) ^ base_mask) ^ (1u << (pass_count - 1)),
                           t.phase, all);
        }
      }
    if (covered) {
      if (!found.exchange(true))
        solution = t.phase;
      return;
    }
    int num = done.fetch_add(1) + 1;
    if (num % 200 == 0) {
      printf("done %d/%zu nodes(thread) %llu\n", num, jobs.size(), visited);
      fflush(stdout);
    }
  }
}
bool read_int(std::string_view s, int &value) {
  const auto result = std::from_chars(s.data(), s.data() + s.size(), value);
  return result.ec == std::errc{} && result.ptr == s.data() + s.size();
}

bool valid_solution() {
  for (int k = 0; k < pass_count; ++k)
    if (solution[k] < 0 || solution[k] >= period[k])
      return false;
  for (int x = -1; x <= length; ++x) {
    bool hit = false;
    for (int k = 0; k < pass_count; ++k) {
      const int r = (x + period[k]) % period[k];
      hit |= r == solution[k] || r == (solution[k] + 2 * (k / 2 + 1)) % period[k];
    }
    if (x == -1 || (x == length && island)) {
      if (hit)
        return false;
    } else if (x < length && !hit)
      return false;
  }
  return true;
}

int usage() {
  std::fputs("Usage: fork_search_11 LENGTH [--threads N] [--rounds N] [--island]\n"
             "LENGTH must be 1..512. Requires AVX-512F/BW.\n",
             stderr);
  return 2;
}

int main(int argc, char **argv) {
  int thread_count = std::max(1u, std::thread::hardware_concurrency());
  if (argc < 2 || !read_int(argv[1], length) || length < 1 || length > 512)
    return usage();
  for (int i = 2; i < argc; ++i) {
    std::string_view option = argv[i];
    if (option == "--island")
      island = true;
    else if (option == "--threads") {
      if (++i >= argc || !read_int(argv[i], thread_count) || thread_count < 1)
        return usage();
    } else if (option == "--rounds") {
      if (++i >= argc || !read_int(argv[i], rounds) || rounds < 0)
        return usage();
    } else
      return usage();
  }
  for (int x = 0; x < length; x++)
    interval.set(x);
  for (int i = 0; i < pass_count; i++) {
    int step = 2 * (i / 2 + 1);
    for (int a = 0; a < 64; a++)
      second_tooth[i][a] = static_cast<std::uint16_t>((a + step) % period[i]);
    for (int a = 0; a < period[i]; a++)
      if (a != period[i] - 1 && a != period[i] - 1 - step &&
          (!island || (a != length % period[i] && a != (length + period[i] - step) % period[i]))) {
        passes[i].legal[a] = true;
        if (a < 64)
          passes[i].allowed |= 1ull << a;
      }
    for (int x = 0; x < length; x++)
      for (int a : {x % period[i], (x + period[i] - step) % period[i]})
        if (passes[i].legal[a]) {
          passes[i].hits[a].set(x);
          if (a < 64)
            passes[i].choices[x] |= 1ull << a;
        }
  }
  // Independent direct tests of the weighted AVX residue histograms.
  for (int seed = 1; seed <= 5; ++seed) {
    alignas(64) std::uint16_t cell[608]{};
    for (int x = 0; x < length; x++)
      cell[x] = ((x * x + 17 * seed * x + seed) % 29 < 9) ? (x % 13 + 1) : 0;
    for (int k = 0; k < pass_count; k++) {
      Scores sc;
      int cap = histogram(k, cell, passes[k].allowed, sc), max_score = 0;
      alignas(64) std::uint16_t z[64];
      _mm512_store_si512(z, sc.lo);
      _mm512_store_si512(z + 32, sc.hi);
      for (int a = 0; a < std::min(64, period[k]); ++a) {
        int v = 0;
        for (int x = 0; x < length; x++) {
          int r = (x + period[k] - a) % period[k];
          if (r == 0 || r == 2 * (k / 2 + 1))
            v += cell[x];
        }
        if (z[a] != v)
          std::abort();
        if (passes[k].allowed & (1ULL << a))
          max_score = std::max(v, max_score);
      }
      if (max_score != cap)
        std::abort();
    }
  }
  Phases phase{};
  for (auto i : base_passes)
    base_mask |= 1 << i;
  build_jobs(0, interval, phase);
  std::stable_sort(jobs.begin(), jobs.end(),
                   [](auto &a, auto &b) { return a.holes.size() < b.holes.size(); });
  printf("total jobs %zu\n", jobs.size());
  fflush(stdout);
  auto clock = std::chrono::steady_clock::now();
  std::vector<std::thread> threads;
  for (int j = 0; j < std::min(thread_count, int(jobs.size())); j++)
    threads.emplace_back(worker);
  for (auto &t : threads)
    t.join();
  printf("complete %d jobs found %d time %.2f sec\n", int(done), int(found),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - clock).count());
  if (found) {
    if (!valid_solution()) {
      std::fputs("Internal error: invalid covering witness\n", stderr);
      return 1;
    }
    printf("FOUND");
    for (int a : solution)
      printf(" %d", a);
    puts("");
    puts("COVERED");
  } else {
    if (int(done) != int(jobs.size())) {
      std::fputs("Internal error: search incomplete\n", stderr);
      return 1;
    }
    puts("UNCOVERABLE");
  }
  return 0;
}
