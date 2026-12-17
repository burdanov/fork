// Exhaustive search on a caller-supplied subset of the canonical V1 GPU roots.
// One pass selects a phase and punctures two residue classes. A valid witness
// covers [0,length) and leaves -1 free; in both mode it also leaves length free.
// Requires AVX-512F/BW. Define FORK_AUDIT_HIST or FORK_AUDIT_DOM to check
// every specialized histogram or discarded phase against a reference computation.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#define FORK_INLINE __forceinline
#define FORK_NOINLINE __declspec(noinline)
#else
#define FORK_INLINE inline __attribute__((always_inline))
#define FORK_NOINLINE __attribute__((noinline))
#endif
namespace {
using PhaseMask = unsigned long long;
constexpr int wordCount = 9, maxLength = 64 * wordCount, maxPeriod = 73;
constexpr int paddedLength = maxLength + 128;
struct CellSet {
  PhaseMask w[wordCount]{};
  void set(int x) { w[x / 64] |= 1ull << (x % 64); }
  bool empty() const {
    for (PhaseMask word : w)
      if (word)
        return false;
    return true;
  }
  int size() const {
    int count = 0;
    for (PhaseMask word : w)
      count += std::popcount(word);
    return count;
  }
  int first() const {
    for (int j = 0; j < wordCount; j++)
      if (w[j])
        return 64 * j + std::countr_zero(w[j]);
    return -1;
  }
};
CellSet minus(CellSet a, const CellSet &b) {
  for (int j = 0; j < wordCount; j++)
    a.w[j] &= ~b.w[j];
  return a;
}
constexpr int maxPasses = 24;
constexpr int firstWidePass = 20;
constexpr int period[maxPasses] = {5,  7,  11, 13, 17, 19, 23, 25, 29, 31, 35, 37,
                                   41, 43, 47, 49, 53, 55, 59, 61, 65, 67, 71, 73};
struct Pass {
  CellSet hits[64];
  PhaseMask choices[maxLength]{}, allowed = 0;
};

struct Patch {
  __m512i left, right;
  PhaseMask replaced = 0;
};
thread_local const Patch *slotPatch[maxPasses]{};
thread_local const Pass *passRows[maxPasses]{};
alignas(64) std::uint16_t wrappedTooth[maxPasses][32]{};
bool legalPhase[maxPasses][maxPeriod + 1]{};
CellSet legalHits[maxPasses][maxPeriod + 1];
int passCount;
alignas(64) Pass passes[maxPasses];
int length, threadCount;
CellSet interval;
constexpr std::array<int, 5> fixedPasses = {0, 1, 7, 10, 15};
std::atomic<int> done, work;
std::atomic<bool> found;
std::atomic<bool> stopRequested;
struct StopRequested {};
using Phases = std::array<int, maxPasses>;
struct Job {
  CellSet holes;
  Phases phase;
};
std::vector<Job> jobs;
std::vector<int> rootIds;
std::FILE *ledger = nullptr;
std::mutex ledgerMutex;
std::string taskHeader;

void recordJob(int j, const Phases *witness) {
  std::ostringstream line;
  line << (witness ? "W " : "U ") << rootIds[j];
  for (int k : fixedPasses)
    line << ' ' << jobs[j].phase[k];
  if (witness)
    for (int k = 0; k < passCount; ++k)
      line << ' ' << (*witness)[k];
  line << '\n';
  const std::string bytes = line.str();
  std::lock_guard<std::mutex> guard(ledgerMutex);
  if (std::fwrite(bytes.data(), 1, bytes.size(), ledger) != bytes.size() ||
      std::fflush(ledger) != 0)
    std::abort();
}

bool selectWorkList(const char *path) {
  std::ifstream input(path);
  std::string header;
  if (!std::getline(input, header))
    return false;
  if (!header.empty() && header.back() == '\r')
    header.pop_back();
  if (header != taskHeader) {
    std::fprintf(stderr, "invalid work-list header\n");
    return false;
  }
  std::vector<Job> selected;
  std::vector<bool> seen(jobs.size());
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream row(line);
    int id;
    std::string extra;
    if (!(row >> id) || id < 0 || id >= int(jobs.size()) || seen[id])
      return false;
    seen[id] = true;
    const auto &job = jobs[id];
    for (int k : fixedPasses) {
      int phase;
      if (!(row >> phase) || phase != job.phase[k]) {
        std::fprintf(stderr, "CPU/GPU phase mismatch at id %d\n", id);
        return false;
      }
    }
    int holes;
    if (!(row >> holes) || holes != job.holes.size() || row >> extra)
      return false;
    rootIds.push_back(id);
    selected.push_back(job);
  }
  if (input.bad() || selected.empty())
    return false;
  jobs.swap(selected);
  return true;
}
thread_local PhaseMask visited;
struct alignas(64) Scores {
  __m512i lo, hi;
};
alignas(64) std::uint16_t secondTooth[maxPasses][64];
PhaseMask tailLanes[maxPasses]{};
// The low and high vectors contain sums by left-tooth residue. The second
// tooth is a permutation of the same bins. Wide periods can also use bins
// 64..72, sometimes remapped to free slots of the 64-phase working domain.
inline int finishHistogram(int k, int p, __m512i lo, __m512i hi, __m512i ex, PhaseMask allowed,
                           Scores &out) {
  auto ix = _mm512_load_si512(secondTooth[k]), jx = _mm512_load_si512(secondTooth[k] + 32);
  auto at0 = _mm512_permutex2var_epi16(lo, ix, hi), at1 = _mm512_permutex2var_epi16(lo, jx, hi);
  if (p > 64) {
    at0 = _mm512_mask_mov_epi16(at0, (__mmask32)tailLanes[k], _mm512_permutexvar_epi16(ix, ex));
    at1 = _mm512_mask_mov_epi16(at1, (__mmask32)(tailLanes[k] >> 32),
                                _mm512_permutexvar_epi16(jx, ex));
  }
  out.lo = _mm512_add_epi16(lo, at0);
  out.hi = p > 32 ? _mm512_add_epi16(hi, at1) : _mm512_setzero_si512();

  if (p > 64 && slotPatch[k] && slotPatch[k]->replaced) {
    auto &t = *slotPatch[k];
    auto extraGain =
        _mm512_add_epi16(ex, _mm512_permutexvar_epi16(_mm512_load_si512(wrappedTooth[k]), lo));
    out.lo = _mm512_mask_permutexvar_epi16(out.lo, (__mmask32)t.replaced, t.left, extraGain);
    out.hi =
        _mm512_mask_permutexvar_epi16(out.hi, (__mmask32)(t.replaced >> 32), t.right, extraGain);
  }
  __m512i maxScore = _mm512_max_epu16(_mm512_maskz_mov_epi16((__mmask32)allowed, out.lo),
                                      _mm512_maskz_mov_epi16((__mmask32)(allowed >> 32), out.hi));
  __m512i pair = _mm512_and_si512(_mm512_max_epu16(maxScore, _mm512_srli_epi32(maxScore, 16)),
                                  _mm512_set1_epi32(65535));
  return _mm512_reduce_max_epi32(pair);
}
inline int genericHistogram(int k, const std::uint16_t *cells, PhaseMask allowed, Scores &out) {
  int p = period[k];
  __m512i lo = _mm512_setzero_si512(), hi = lo, ex = lo;
  if (p <= 32) {
    for (int off = 0; off < length; off += p)
      lo = _mm512_add_epi16(lo, _mm512_loadu_si512(cells + off));
  } else if (p > 64) {
    for (int off = 0; off < length; off += p) {
      lo = _mm512_add_epi16(lo, _mm512_loadu_si512(cells + off));
      hi = _mm512_add_epi16(hi, _mm512_loadu_si512(cells + off + 32));
      ex = _mm512_add_epi16(ex, _mm512_loadu_si512(cells + off + 64));
    }
  } else {
    for (int off = 0; off < length; off += p) {
      lo = _mm512_add_epi16(lo, _mm512_loadu_si512(cells + off));
      hi = _mm512_add_epi16(hi, _mm512_loadu_si512(cells + off + 32));
    }
  }
  return finishHistogram(k, p, lo, hi, ex, allowed, out);
}

// Four interleaved residue sums. Their 16-bit additions give exactly the same
// values as the generic loop, including its zero-padded final vector.
template <int P, int Offset, int Stride> FORK_INLINE __m512i fold552(const std::uint16_t *cells) {
  if constexpr (Offset >= 552)
    return _mm512_setzero_si512();
  else
    return _mm512_add_epi16(_mm512_loadu_si512(cells + Offset),
                            fold552<P, Offset + Stride, Stride>(cells));
}
template <int P> FORK_INLINE __m512i bins552(const std::uint16_t *cells) {
  return _mm512_add_epi16(
      _mm512_add_epi16(fold552<P, 0, 4 * P>(cells), fold552<P, P, 4 * P>(cells)),
      _mm512_add_epi16(fold552<P, 2 * P, 4 * P>(cells), fold552<P, 3 * P, 4 * P>(cells)));
}
template <int K, int P>
FORK_NOINLINE int hist552(const std::uint16_t *cells, PhaseMask allowed, Scores &out) {
  __m512i lo = bins552<P>(cells), hi = _mm512_setzero_si512(), ex = hi;
  if constexpr (P > 32)
    hi = bins552<P>(cells + 32);
  if constexpr (P > 64)
    ex = bins552<P>(cells + 64);
  return finishHistogram(K, P, lo, hi, ex, allowed, out);
}
template <std::size_t... K> constexpr auto specializedHistograms(std::index_sequence<K...>) {
  using Function = int (*)(const std::uint16_t *, PhaseMask, Scores &);
  return std::array<Function, sizeof...(K)>{&hist552<K, period[K]>...};
}
inline int fastHistogram(int k, const std::uint16_t *cells, PhaseMask allowed, Scores &out) {
  static constexpr auto at552 = specializedHistograms(std::make_index_sequence<maxPasses>{});
  return length == 552 ? at552[k](cells, allowed, out) : genericHistogram(k, cells, allowed, out);
}
inline int histogram(int k, const std::uint16_t *cells, PhaseMask allowed, Scores &out) {
  int cap = fastHistogram(k, cells, allowed, out);
#ifdef FORK_AUDIT_HIST
  Scores other;
  int ref = genericHistogram(k, cells, allowed, other);
  if (cap != ref || std::memcmp(&out, &other, sizeof(Scores)))
    std::abort();
#endif
  return cap;
}
inline PhaseMask candidates(const Scores &s, int threshold, PhaseMask allowed) {
  if (threshold <= 0)
    return allowed;
  // The rebased 16-bit phase scores are unsigned. The intrinsic accepts signed lanes.
  auto t = _mm512_set1_epi16(std::bit_cast<std::int16_t>(static_cast<std::uint16_t>(threshold)));
  return allowed & (PhaseMask(_mm512_cmpge_epu16_mask(s.lo, t)) |
                    (PhaseMask(_mm512_cmpge_epu16_mask(s.hi, t)) << 32));
}
int rounds;
constexpr int initialWeight = 160;
bool island = false;

inline bool dominatedFast(const CellSet &h, int k, int a, PhaseMask allowed) {
  const CellSet &mine = passRows[k]->hits[a];
  int x = -1;
  for (int w = 0; w < wordCount; ++w) {
    PhaseMask xs = h.w[w] & mine.w[w];
    if (xs) {
      x = 64 * w + std::countr_zero(xs);
      break;
    }
  }
  if (x == -1)
    return a != std::countr_zero(allowed);
  PhaseMask others = passRows[k]->choices[x] & allowed & ~(1ull << a);
  if (!others)
    return false;
  int b = std::countr_zero(others);
  const CellSet &theirs = passRows[k]->hits[b];
  auto h0 = _mm512_loadu_si512(h.w), ma = _mm512_loadu_si512(mine.w),
       mb = _mm512_loadu_si512(theirs.w);
  if ((h.w[8] & mine.w[8] & ~theirs.w[8]) ||
      _mm512_test_epi64_mask(_mm512_andnot_si512(mb, ma), h0))
    return false;
  return b < a || (h.w[8] & theirs.w[8] & ~mine.w[8]) ||
         _mm512_test_epi64_mask(_mm512_andnot_si512(ma, mb), h0);
}
// Removing a phase is sound if another allowed phase leaves a subset
// of its holes. For equal hit sets the lower slot wins. Every nonempty phase
// has at most one possible dominator besides itself: at its first hit only
// the two phases aligning either tooth can contribute.
inline bool dominatedAtBranch(const CellSet &h, int k, int a, PhaseMask allowed) {
  const bool discarded = dominatedFast(h, k, a, allowed);
#ifdef FORK_AUDIT_DOM
  if (discarded) {
    bool verified = false;
    const CellSet &from = passRows[k]->hits[a];
    for (PhaseMask m = allowed & ~(1ull << a); m && !verified; m &= m - 1) {
      int b = std::countr_zero(m);
      const CellSet &to = passRows[k]->hits[b];
      bool subset = true, strict = false;
      for (int x = 0; x < length && subset; ++x) {
        PhaseMask bit = 1ull << (x % 64);
        if (!(h.w[x / 64] & bit))
          continue;
        bool hitA = (from.w[x / 64] & bit) != 0, hitB = (to.w[x / 64] & bit) != 0;
        if (hitA && !hitB)
          subset = false;
        if (hitB && !hitA)
          strict = true;
      }
      verified = subset && (strict || b < a);
    }
    if (!verified)
      std::abort();
  }
#endif
  return discarded;
}
bool search(CellSet h, unsigned mask, Phases &phase, const PhaseMask *domains,
            const std::uint16_t *warm, const int *prior = nullptr) {
  ++visited;
  if ((visited & 4095u) == 0 &&
      (stopRequested.load(std::memory_order_relaxed) || found.load(std::memory_order_relaxed)))
    throw StopRequested{};
  int holeCount = h.size();
  if (!holeCount)
    return true;
  if (!mask)
    return false;
  int n = std::popcount(mask);
  if (n == 1) {
    int k = std::countr_zero(mask);
    PhaseMask options = passRows[k]->choices[h.first()] & domains[k];
    while (options) {
      int a = std::countr_zero(options);
      options &= options - 1;
      if (minus(h, passRows[k]->hits[a]).empty()) {
        phase[k] = a;
        return true;
      }
    }
    return false;
  }
  alignas(64) std::uint16_t cells[paddedLength];
  std::fill(cells + maxLength, cells + paddedLength, std::uint16_t{0});
  const auto one = _mm512_set1_epi16(1), zero = _mm512_setzero_si512();
  // The child inherits the parent's weights on holes it still has to cover.
  // The padding makes every full SIMD load in the residue histogram valid.
  __m512i totalInitial = zero;
  const auto initial = _mm512_set1_epi16(initialWeight);
  for (int w = 0; w < wordCount; ++w)
    for (int half = 0; half < 2; ++half) {
      const auto active = (__mmask32)(h.w[w] >> (half * 32));
      const auto offset = 64 * w + 32 * half;
      auto weights = warm ? _mm512_load_si512(warm + offset) : initial;
      weights = _mm512_maskz_mov_epi16(active, weights);
      _mm512_store_si512(cells + offset, weights);
      totalInitial = _mm512_add_epi32(totalInitial, _mm512_madd_epi16(weights, one));
    }
  Scores scores[maxPasses];
  int maxScore[maxPasses];
  PhaseMask allowed[maxPasses];
  for (auto m = mask; m; m &= m - 1) {
    int k = std::countr_zero(m);
    allowed[k] = domains[k];
  }
  int fewestOptions = 100, branchPass = -1, weightedNeed = _mm512_reduce_add_epi32(totalInitial);
  // At the top of the tree many phases still fit the bound. Branch early
  // there and spend the remaining iterations on the more constrained nodes.
  const int maxRounds = n >= 14 ? std::min(rounds, 24) : rounds;
  // Each pass contributes at most its best weighted score. A phase losing
  // more than the total slack cannot appear in any completion of this node.
  for (int it = 0;; ++it) {
    int sum = 0;
    if (prior && it == 0) {
      int residual = -weightedNeed;
      for (unsigned m = mask; m; m &= m - 1)
        residual += prior[std::countr_zero(m)];
      if (residual < 0)
        return false;
      for (unsigned m = mask; m; m &= m - 1) {
        int k = std::countr_zero(m);
        maxScore[k] = histogram(k, cells, allowed[k], scores[k]);
        residual += maxScore[k] - prior[k];
        if (residual < 0)
          return false;
        sum += maxScore[k];
      }
    } else {
      for (unsigned m = mask; m; m &= m - 1) {
        int k = std::countr_zero(m);
        maxScore[k] = histogram(k, cells, allowed[k], scores[k]);
        sum += maxScore[k];
      }
    }
    int slack = sum - weightedNeed;
    if (slack < 0)
      return false;
    for (auto m = mask; m; m &= m - 1) {
      int k = std::countr_zero(m);
      allowed[k] = candidates(scores[k], maxScore[k] - slack, allowed[k]);
      int sz = std::popcount(allowed[k]);
      if (sz < fewestOptions) {
        fewestOptions = sz;
        branchPass = k;
      }
    }
    if (it >= maxRounds || fewestOptions <= 1 || n < 8)
      break;
    // Increase weights on missed cells and decrease them on overlapping hits.
    // Count hits on 512 cells in parallel and handle the last word separately.
    // These bitwise operations are independent per cell, so intersecting with
    // the holes once at the end gives the same counts as masking every pass.
    auto seen = zero, repeated = zero, again = zero;
    PhaseMask seenLast = 0, repeatedLast = 0, againLast = 0;
    for (auto m = mask; m; m &= m - 1) {
      int k = std::countr_zero(m);
      PhaseMask opts = candidates(scores[k], maxScore[k], allowed[k]);
      int a = std::countr_zero(opts);
      const auto &hits = passRows[k]->hits[a];
      auto cover = _mm512_loadu_si512(hits.w);
      again = _mm512_or_si512(again, _mm512_and_si512(repeated, cover));
      repeated = _mm512_or_si512(repeated, _mm512_and_si512(seen, cover));
      seen = _mm512_or_si512(seen, cover);
      againLast |= repeatedLast & hits.w[8];
      repeatedLast |= seenLast & hits.w[8];
      seenLast |= hits.w[8];
    }
    auto active = _mm512_loadu_si512(h.w);
    CellSet once, multi, triple;
    _mm512_storeu_si512(once.w, _mm512_and_si512(seen, active));
    _mm512_storeu_si512(multi.w, _mm512_and_si512(repeated, active));
    _mm512_storeu_si512(triple.w, _mm512_and_si512(again, active));
    once.w[8] = seenLast & h.w[8];
    multi.w[8] = repeatedLast & h.w[8];
    triple.w[8] = againLast & h.w[8];
    int mass = holeCount - once.size() + multi.size() + 3 * triple.size();
    if (!mass)
      break;
    int step = std::clamp((19 * slack + 5 * mass) / (10 * mass), 1, 80);
    auto ds = _mm512_set1_epi16(static_cast<std::int16_t>(step)), cap = _mm512_set1_epi16(400),
         total = zero;
    for (int w = 0; w < wordCount; ++w) {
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

  // Branch on the pass with fewest choices, or on all ways to cover a rarer cell.
  int rare = -1;
  unsigned rarePasses = 0;
  if (n <= 8 || fewestOptions > 6) {
    for (int wi = 0; wi < wordCount; wi++)
      for (PhaseMask bits = h.w[wi]; bits; bits &= bits - 1) {
        int x = wi * 64 + std::countr_zero(bits), cnt = 0;
        unsigned whose = 0;
        for (auto m = mask; m && cnt < fewestOptions; m &= m - 1) {
          int k = std::countr_zero(m);
          PhaseMask opt = passRows[k]->choices[x] & allowed[k];
          if (opt) {
            cnt += std::popcount(opt);
            whose |= 1u << k;
          }
        }
        if (!cnt)
          return false;
        if (cnt < fewestOptions) {
          fewestOptions = cnt;
          rare = x;
          rarePasses = whose;
        }
      }
  }
  if (rare < 0) {
    int k = branchPass;
    for (PhaseMask opt = allowed[k]; opt; opt &= opt - 1) {
      int a = std::countr_zero(opt);
      if (dominatedAtBranch(h, k, a, allowed[k]))
        continue;
      phase[k] = a;
      if (search(minus(h, passRows[k]->hits[a]), mask ^ (1u << k), phase, allowed, cells, maxScore))
        return true;
    }
  } else {
    // Enforce an ordering among passes which could take care of x.
    for (auto m = rarePasses; m; m &= m - 1) {
      int k = std::countr_zero(m);
      PhaseMask opt = allowed[k] & passRows[k]->choices[rare];
      for (PhaseMask t = opt; t; t &= t - 1) {
        int a = std::countr_zero(t);
        if (dominatedAtBranch(h, k, a, allowed[k]))
          continue;
        phase[k] = a;
        if (search(minus(h, passRows[k]->hits[a]), mask ^ (1u << k), phase, allowed, cells,
                   maxScore))
          return true;
      }
      allowed[k] &= ~opt;
      if (!allowed[k])
        return false;
    }
  }
  return false;
}

unsigned fixedMask = 0;
void generateRoots(int k, CellSet h, Phases &phase) {
  if (k == int(fixedPasses.size())) {
    jobs.push_back({h, phase});
    return;
  }
  int t = fixedPasses[k];
  for (PhaseMask opts = passes[t].allowed; opts; opts &= opts - 1) {
    int a = std::countr_zero(opts);
    if (island && k < 2) {
      bool tie = k == 0 || phase[0] == (length - 1 - 2 - phase[0] + 2 * period[0]) % period[0];
      int reflected = (length - 1 - 2 * (t / 2 + 1) - a + 2 * period[t]) % period[t];
      if (tie && a > reflected)
        continue;
    }
    CellSet ha = minus(h, passes[t].hits[a]);
    bool redundant = false;
    if (k >= 2)
      for (PhaseMask others = passes[t].allowed; others && !redundant; others &= others - 1) {
        int b = std::countr_zero(others);
        if (a == b)
          continue;
        CellSet hb = minus(h, passes[t].hits[b]);
        redundant = minus(hb, ha).empty() && (b < a || !minus(ha, hb).empty());
      }
    if (!redundant) {
      phase[t] = a;
      generateRoots(k + 1, ha, phase);
    }
  }
}

struct Chunk {
  Pass row;
  Patch slotPatch;
  int raw[64];
};
thread_local Chunk wideChunks[maxPasses - firstWidePass][2];
thread_local int chunkCounts[maxPasses - firstWidePass];
void prepareWidePass(int k, const CellSet &h, bool test) {
  // Store at most 64 choices per chunk. Keep ordinary residues in their
  // natural slots. Pack residues above 63 in empty slots or a second chunk.
  const int step = 2 * (k / 2 + 1), p = period[k];
  int low[maxPeriod + 1], extra[maxPeriod + 1], nl = 0, ne = 0, empty = -1;
  auto included = [&](int a, int b) {
    for (int w = 0; w < wordCount; w++)
      if (h.w[w] & legalHits[k][a].w[w] & ~legalHits[k][b].w[w])
        return false;
    return true;
  };
  bool live[maxPeriod + 1]{};
  for (int a = 0; a < p; a++)
    if (legalPhase[k][a]) {
      bool zero = true;
      for (int w = 0; w < wordCount; w++)
        if (h.w[w] & legalHits[k][a].w[w]) {
          zero = false;
          break;
        }
      if (zero) {
        empty = a;
        continue;
      }
      bool dominated = false;
      for (int b : {(a + step) % p, (a + p - step) % p})
        if (legalPhase[k][b] && included(a, b) && (b < a || !included(b, a))) {
          dominated = true;
          break;
        }
      if (!dominated)
        live[a] = true;
    }
  for (int a = 0; a < p; a++)
    if (live[a]) {
      if (a < 64)
        low[nl++] = a;
      else
        extra[ne++] = a;
    }
  if (!nl && !ne) {
    if (empty < 0)
      std::abort();
    if (empty < 64)
      low[nl++] = empty;
    else
      extra[ne++] = empty;
  }
  int ix = 0, c = 0;
  do {
    auto &z = wideChunks[k - firstWidePass][c];
    PhaseMask occupied = 0, mask = 0, bits[maxPeriod + 1]{};
    alignas(64) std::uint16_t indices[64]{};
    auto add = [&](int slot, int raw) {
      occupied |= 1ull << slot;
      bits[raw] = 1ull << slot;
      z.raw[slot] = raw;
      z.row.hits[slot] = legalHits[k][raw];
      if (raw != slot) {
        if (raw < 64)
          std::abort();
        indices[slot] = static_cast<std::uint16_t>(raw - 64);
        mask |= 1ull << slot;
      }
    };
    if (!c)
      for (int j = 0; j < nl; j++)
        add(low[j], low[j]);
    while (ix < ne && occupied != ~0ULL) {
      int slot = std::countr_zero(~occupied);
      add(slot, extra[ix++]);
    }
    z.row.allowed = occupied;
    z.slotPatch.replaced = mask;
    z.slotPatch.left = _mm512_load_si512(indices);
    z.slotPatch.right = _mm512_load_si512(indices + 32);
    int lo = 0, hi = p - step;
    for (int x = 0; x < length; x++) {
      z.row.choices[x] = bits[lo] | bits[hi];
      if (++lo == p)
        lo = 0;
      if (++hi == p)
        hi = 0;
    }
    if (test) {
      alignas(64) std::uint16_t weights[paddedLength]{};
      for (int x = 0; x < length; x++)
        weights[x] = (x * 13 + 17) % 47;
      slotPatch[k] = &z.slotPatch;
      Scores sc;
      int cap = histogram(k, weights, occupied, sc), maxScore = 0;
      alignas(64) std::uint16_t got[64];
      _mm512_store_si512(got, sc.lo);
      _mm512_store_si512(got + 32, sc.hi);
      for (PhaseMask m = occupied; m; m &= m - 1) {
        int slot = std::countr_zero(m), raw = z.raw[slot], sum = 0;
        for (int x = 0; x < length; x++) {
          int r = (x + p - raw) % p;
          bool hit = (r == 0 || r == step);
          if (hit)
            sum += weights[x];
          if (hit != !!(z.row.choices[x] & (1ull << slot)))
            std::abort();
        }
        if (sum != got[slot])
          std::abort();
        maxScore = std::max(maxScore, sum);
      }
      if (cap != maxScore)
        std::abort();
      slotPatch[k] = nullptr;
    }
    c++;
  } while (ix < ne);
  chunkCounts[k - firstWidePass] = c;
}
void worker() {
  for (int k = 0; k < passCount; k++)
    passRows[k] = &passes[k];
  while (!found && !stopRequested) {
    int j = work.fetch_add(1);
    if (j >= int(jobs.size()))
      return;
    const Job &t = jobs[j];
    unsigned mask = ((1u << passCount) - 1) ^ fixedMask;
    CellSet h = t.holes;
    int combinations = 1;
    PhaseMask dom[maxPasses]{};
    for (unsigned m = mask; m; m &= m - 1) {
      int k = std::countr_zero(m);
      if (k >= firstWidePass) {
        prepareWidePass(k, h, j % 10007 == 0);
        combinations *= chunkCounts[k - firstWidePass];
        continue;
      }
      PhaseMask start = passes[k].allowed, keep = start;
      auto included = [&](int a, int b) {
        for (int w = 0; w < wordCount; w++)
          if (h.w[w] & passes[k].hits[a].w[w] & ~passes[k].hits[b].w[w])
            return false;
        return true;
      };
      for (PhaseMask opts = start; opts; opts &= opts - 1) {
        int a = std::countr_zero(opts), step = 2 * (1 + k / 2);
        for (int b : {(a + step) % period[k], (a + period[k] - step) % period[k]})
          if (b < 64 && ((start >> b) & 1) && included(a, b) && (b < a || !included(b, a))) {
            keep &= ~(1ull << a);
            break;
          }
      }
      dom[k] = keep;
    }
    // Enumerate the Cartesian product of the retained wide-pass chunks.
    for (int c = 0; c < combinations; c++) {
      int ix = c;
      const Chunk *chunk[maxPasses]{};
      Phases phase = t.phase;
      for (int k = 0; k < passCount; k++)
        if ((mask >> k) & 1) {
          if (k >= firstWidePass) {
            auto &z = wideChunks[k - firstWidePass][ix % chunkCounts[k - firstWidePass]];
            ix /= chunkCounts[k - firstWidePass];
            chunk[k] = &z;
            passRows[k] = &z.row;
            slotPatch[k] = &z.slotPatch;
            dom[k] = z.row.allowed;
          }
          phase[k] = std::countr_zero(dom[k]);
        }

      if (search(h, mask, phase, dom, nullptr)) {
        for (int k = firstWidePass; k < passCount; k++)
          if (chunk[k])
            phase[k] = chunk[k]->raw[phase[k]];
        for (int k = 0; k < passCount; ++k)
          if (phase[k] < 0 || phase[k] >= period[k])
            std::abort();
        for (int x = -1; x <= length; x++) {
          bool hit = false;
          for (int k = 0; k < passCount; k++) {
            int r = (x - phase[k] + 2 * period[k]) % period[k];
            if (r == 0 || r == 2 * (k / 2 + 1))
              hit = true;
          }
          if ((x >= 0 && x < length && !hit) || (x == -1 && hit) || (island && x == length && hit))
            std::abort();
        }
        for (int k : fixedPasses)
          if (phase[k] != t.phase[k])
            std::abort();
        recordJob(j, &phase);
        if (!found.exchange(true)) {
          printf("FOUND");
          for (int k = 0; k < passCount; k++)
            printf(" %d", phase[k]);
          puts("");
          fflush(stdout);
        }
        return;
      }
    }
    recordJob(j, nullptr);
    int num = done.fetch_add(1) + 1;
    if (num % 200 == 0) {
      printf("done %d/%zu nodes(thread) %llu\n", num, jobs.size(), visited);
      fflush(stdout);
    }
  }
}
bool readInt(std::string_view text, int &value) {
  auto end = text.data() + text.size();
  auto [stop, error] = std::from_chars(text.data(), end, value);
  return error == std::errc{} && stop == end;
}
int usage() {
  std::fputs("Usage: fork_search_12 LENGTH FORKS left|both THREADS ROUNDS WORK_LIST LEDGER "
             "[--verify-only | --stop-file PATH]\n"
             "LENGTH 1..576, FORKS 8..12. The ledger path must be new.\n",
             stderr);
  return 2;
}
void initializePasses() {
  for (int x = 0; x < length; x++)
    interval.set(x);
  for (int i = 0; i < maxPasses; i++) {
    int step = 2 * (i / 2 + 1);
    for (int a = 0; a < 64; a++) {
      secondTooth[i][a] = static_cast<std::uint16_t>((a + step) % period[i]);
      if (secondTooth[i][a] >= 64)
        tailLanes[i] |= 1ull << a;
    }
    for (int a = 0; a < 32; a++)
      wrappedTooth[i][a] = static_cast<std::uint16_t>((64 + a + step) % period[i]);
    for (int a = 0; a < period[i]; a++) {
      legalPhase[i][a] =
          a != period[i] - 1 && a != period[i] - 1 - step &&
          (!island || (a != length % period[i] && a != (length + period[i] - step) % period[i]));
      if (!legalPhase[i][a])
        continue;
      for (int residue : {a, (a + step) % period[i]}) {
        for (int x = residue; x < length; x += period[i]) {
          legalHits[i][a].set(x);
          if (a < 64)
            passes[i].choices[x] |= 1ull << a;
        }
      }
      if (a < 64) {
        passes[i].hits[a] = legalHits[i][a];
        passes[i].allowed |= 1ull << a;
      }
    }
  }
  // Independent direct tests of the weighted AVX residue histograms.
  for (int seed = 1; seed <= 5; ++seed) {
    alignas(64) std::uint16_t cell[paddedLength]{};
    for (int x = 0; x < length; x++)
      cell[x] = ((x * x + 17 * seed * x + seed) % 29 < 9) ? (x % 13 + 1) : 0;
    for (int k = 0; k < maxPasses; k++) {
      Scores sc;
      int cap = histogram(k, cell, passes[k].allowed, sc), maxScore = 0;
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
          maxScore = std::max(v, maxScore);
      }
      if (maxScore != cap)
        std::abort();
    }
  }
}
void initializeRoots() {
  Phases phase{};
  for (int k : fixedPasses)
    fixedMask |= 1u << k;
  generateRoots(0, interval, phase);
  // The GPU generates phases in increasing order and reverses the stable
  // descending hole-count sort. Replicate its tie order exactly.
  std::stable_sort(jobs.begin(), jobs.end(),
                   [](auto &a, auto &b) { return a.holes.size() > b.holes.size(); });
  std::reverse(jobs.begin(), jobs.end());
}
} // namespace
int main(int argc, char **argv) {
  if (argc != 8 && argc != 9 && argc != 10)
    return usage();
  int forks;
  if (!readInt(argv[1], length) || length < 1 || length > maxLength || !readInt(argv[2], forks) ||
      forks < 8 || forks > 12 || !readInt(argv[4], threadCount) || threadCount < 1 ||
      !readInt(argv[5], rounds) || rounds < 0)
    return usage();
  const std::string mode = argv[3];
  bool verifyOnly = argc == 9 && std::string_view(argv[8]) == "--verify-only";
  const std::string stopPath =
      (argc == 10 && std::string_view(argv[8]) == "--stop-file") ? argv[9] : "";
  if ((mode != "left" && mode != "both") || (argc == 9 && !verifyOnly) ||
      (argc == 10 && stopPath.empty()))
    return usage();
  passCount = 2 * forks;
  island = mode == "both";
  initializePasses();
  initializeRoots();
  taskHeader = "FORK_GPU_ROOTS_V1 " + std::to_string(passCount / 2) + " " + std::to_string(length) +
               " " + mode + " " + std::to_string(jobs.size());
  if (!selectWorkList(argv[6])) {
    std::fprintf(stderr, "invalid work list, expected %s\n", taskHeader.c_str());
    return 2;
  }
  std::printf("verified %zu GPU root IDs, phases and hole counts\n", jobs.size());
  std::fflush(stdout);
  if (verifyOnly)
    return 0;
// Exclusive creation also protects simultaneous runs using the same output path.
#ifdef _MSC_VER
  if (fopen_s(&ledger, argv[7], "wx") != 0)
    ledger = nullptr;
#else
  ledger = std::fopen(argv[7], "wx");
#endif
  if (!ledger) {
    std::perror("cannot create new output ledger");
    return 2;
  }
  if (std::fprintf(ledger, "%s\n", taskHeader.c_str()) < 0 || std::fflush(ledger) != 0)
    return 2;
  std::mutex monitorMutex;
  std::condition_variable changed;
  bool workersFinished = false;
  std::thread monitor;
  if (!stopPath.empty()) {
    if (std::ifstream(stopPath).good())
      stopRequested = true;
    monitor = std::thread([&] {
      std::unique_lock<std::mutex> lock(monitorMutex);
      while (!workersFinished && !stopRequested) {
        if (std::ifstream(stopPath).good()) {
          stopRequested = true;
          break;
        }
        changed.wait_for(lock, std::chrono::milliseconds(400), [&] { return workersFinished; });
      }
    });
  }
  auto clock = std::chrono::steady_clock::now();
  std::vector<std::thread> threads;
  bool startupFailed = false;
  try {
    int count = std::min(threadCount, int(jobs.size()));
    for (int j = 0; j < count; ++j)
      threads.emplace_back([] {
        try {
          worker();
        } catch (const StopRequested &) {
        }
      });
  } catch (const std::system_error &error) {
    std::fprintf(stderr, "cannot start search thread: %s\n", error.what());
    stopRequested = true;
    startupFailed = true;
  }
  for (auto &t : threads)
    t.join();
  {
    std::lock_guard<std::mutex> lock(monitorMutex);
    workersFinished = true;
  }
  changed.notify_one();
  if (monitor.joinable())
    monitor.join();
  bool interrupted = stopRequested && !found && int(done) < int(jobs.size());
  printf("%s %d jobs found %d time %.2f sec\n", interrupted ? "stopped" : "complete", int(done),
         int(found),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - clock).count());
  if (std::fclose(ledger) != 0 || startupFailed)
    return 2;
  return interrupted ? 3 : 0;
}
