// Check a single five-pass root for a left-anchored run of thirteen free forks.
// A solution covers [0, length) and leaves -1 free. The root file contains
// rows of seven integers: length, index, a5, a7, a25, a35, a49.
// With --pivot the five phases are a5, a7, a25, a11, a13. A separate file
// specifies five domains for periods 35, 49, 55, 65, 77 in that order. Each
// domain consists of two unsigned decimal integers, the low 64 and high 32 bits.
// Requires C++20 with AVX-512F/BW. Optional FORK_AUDIT_HIST and FORK_AUDIT_DOM
// compare weighted histograms and dominance decisions with scalar checks.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#ifdef _MSC_VER
#define FORK_INLINE __forceinline
#define FORK_NOINLINE __declspec(noinline)
#else
#define FORK_INLINE inline __attribute__((always_inline))
#define FORK_NOINLINE __attribute__((noinline))
#endif
namespace {
using PhaseMask = unsigned long long;
constexpr int wordCount = 11, maxLength = 64 * wordCount, maxPeriod = 79;
constexpr int paddedLength = maxLength + 128;

struct Domain {
  PhaseMask lo;
  unsigned hi;
  constexpr Domain(PhaseMask low = 0, unsigned high = 0) : lo(low), hi(high) {}
  explicit operator bool() const { return (lo | hi) != 0; }
  Domain operator~() const { return {~lo, ~hi}; }
  Domain operator&(Domain k) const { return {lo & k.lo, hi & k.hi}; }
  void clearFirst() {
    if (lo)
      lo &= lo - 1;
    else
      hi &= hi - 1;
  }
  Domain &operator&=(Domain k) {
    lo &= k.lo;
    hi &= k.hi;
    return *this;
  }
  Domain &operator|=(Domain k) {
    lo |= k.lo;
    hi |= k.hi;
    return *this;
  }
};
inline Domain single(int n) { return n < 64 ? Domain{1ull << n} : Domain{0, 1u << (n - 64)}; }
inline int slotFirst(Domain d) { return d.lo ? std::countr_zero(d.lo) : 64 + std::countr_zero(d.hi); }
inline int popSlots(Domain d) { return std::popcount(d.lo) + std::popcount(d.hi); }
template <class I> inline int slotFirst(I n) { return std::countr_zero(n); }
template <class I> inline int popSlots(I n) { return std::popcount(n); }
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
      count += popSlots(word);
    return count;
  }
  int first() const {
    for (int j = 0; j < wordCount; j++)
      if (w[j])
        return 64 * j + slotFirst(w[j]);
    return -1;
  }
};
CellSet minus(CellSet a, const CellSet &b) {
  for (int j = 0; j < wordCount; j++)
    a.w[j] &= ~b.w[j];
  return a;
}
constexpr int maxPasses = 26;
static_assert(maxPasses < std::numeric_limits<unsigned>::digits);
constexpr int period[maxPasses] = {5,  7,  11, 13, 17, 19, 23, 25, 29, 31, 35, 37, 41,
                                   43, 47, 49, 53, 55, 59, 61, 65, 67, 71, 73, 77, 79};
struct Pass {
  CellSet hits[maxPeriod];
  Domain choices[maxLength]{}, allowed{};
};

alignas(64) std::uint16_t wrappedTooth[maxPasses][32]{};
alignas(64) Pass passes[maxPasses];
using Phases = std::array<int, maxPasses>;
using Root = std::array<int, 5>;
constexpr Root originalPrefix = {0, 1, 7, 10, 15}, pivotPrefix = {0, 1, 7, 2, 3};
constexpr std::array<int, 5> pivotDomainPasses = {10, 15, 17, 20, 24};
constexpr unsigned compositeMask = [] {
  unsigned bits = 0;
  for (int k : pivotDomainPasses)
    bits |= 1u << k;
  return bits;
}();
bool preferPrimes = false;
using Domains = std::array<Domain, maxPasses>;
using Clock = std::chrono::steady_clock;
int length, rounds, topRounds, rareDepth;
constexpr int initialWeight = 160, weightCap = 400;
// The two smallest periods (5 and 7) are fixed at the root. Among all other
// passes, period 11 has the most hits, even before intersecting with holes.
static_assert(2 * ((maxLength + 10) / 11) * weightCap <= std::numeric_limits<std::uint16_t>::max());
Clock::time_point deadline = Clock::time_point::max();
PhaseMask visited = 0;
struct TimeLimit {};
CellSet interval;
struct alignas(64) Scores {
  __m512i lo, hi, extra;
};
alignas(64) std::uint16_t secondTooth[maxPasses][64];
PhaseMask tailLanes[maxPasses]{};
// The low and high vectors contain sums by left-tooth residue. The second
// tooth is a permutation of the same bins. Periods above 64 use a third
// vector for phases 64 through 78.
inline int finishHistogram(int k, int p, __m512i lo, __m512i hi, __m512i ex, Domain allowed, Scores &out) {
  auto ix = _mm512_load_si512(secondTooth[k]), jx = _mm512_load_si512(secondTooth[k] + 32);
  auto at0 = _mm512_permutex2var_epi16(lo, ix, hi), at1 = _mm512_permutex2var_epi16(lo, jx, hi);
  if (p > 64) {
    at0 = _mm512_mask_mov_epi16(at0, (__mmask32)tailLanes[k], _mm512_permutexvar_epi16(ix, ex));
    at1 = _mm512_mask_mov_epi16(at1, (__mmask32)(tailLanes[k] >> 32), _mm512_permutexvar_epi16(jx, ex));
  }
  out.lo = _mm512_add_epi16(lo, at0);
  out.hi = p > 32 ? _mm512_add_epi16(hi, at1) : _mm512_setzero_si512();

  out.extra = _mm512_setzero_si512();
  auto maxScore = _mm512_max_epu16(_mm512_maskz_mov_epi16((__mmask32)allowed.lo, out.lo),
                                   _mm512_maskz_mov_epi16((__mmask32)(allowed.lo >> 32), out.hi));
  if (p > 64) {
    out.extra = _mm512_add_epi16(ex, _mm512_permutexvar_epi16(_mm512_load_si512(wrappedTooth[k]), lo));
    maxScore = _mm512_max_epu16(maxScore, _mm512_maskz_mov_epi16(allowed.hi, out.extra));
  }
  __m512i pair =
      _mm512_and_si512(_mm512_max_epu16(maxScore, _mm512_srli_epi32(maxScore, 16)), _mm512_set1_epi32(65535));
  return _mm512_reduce_max_epi32(pair);
}
// Four interleaved residue sums. Their 16-bit additions give exactly the same
// values as summing a scalar array by residue, with zero padding at the end.
template <int P, int Offset, int Stride> FORK_INLINE __m512i foldResidues(const std::uint16_t *cells) {
  if constexpr (Offset >= maxLength)
    return _mm512_setzero_si512();
  else
    return _mm512_add_epi16(_mm512_loadu_si512(cells + Offset),
                            foldResidues<P, Offset + Stride, Stride>(cells));
}
template <int P> FORK_INLINE __m512i residueSums(const std::uint16_t *cells) {
  return _mm512_add_epi16(
      _mm512_add_epi16(foldResidues<P, 0, 4 * P>(cells), foldResidues<P, P, 4 * P>(cells)),
      _mm512_add_epi16(foldResidues<P, 2 * P, 4 * P>(cells), foldResidues<P, 3 * P, 4 * P>(cells)));
}
template <int K, int P>
FORK_NOINLINE int fixedHistogram(const std::uint16_t *cells, Domain allowed, Scores &out) {
  __m512i lo = residueSums<P>(cells), hi = _mm512_setzero_si512(), ex = hi;
  if constexpr (P > 32)
    hi = residueSums<P>(cells + 32);
  if constexpr (P > 64)
    ex = residueSums<P>(cells + 64);
  return finishHistogram(K, P, lo, hi, ex, allowed, out);
}
template <std::size_t... K> constexpr auto specializedHistograms(std::index_sequence<K...>) {
  using Function = int (*)(const std::uint16_t *, Domain, Scores &);
  return std::array<Function, sizeof...(K)>{&fixedHistogram<K, period[K]>...};
}
inline int histogram(int k, const std::uint16_t *cells, Domain allowed, Scores &out) {
  static constexpr auto histograms = specializedHistograms(std::make_index_sequence<maxPasses>{});
  const int best = histograms[k](cells, allowed, out);
#ifdef FORK_AUDIT_HIST
  alignas(64) std::uint16_t scores[96];
  _mm512_store_si512(scores, out.lo);
  _mm512_store_si512(scores + 32, out.hi);
  _mm512_store_si512(scores + 64, out.extra);
  int referenceMax = 0;
  for (Domain opts = allowed; opts; opts.clearFirst()) {
    const int a = slotFirst(opts), q = period[k], step = 2 * (k / 2 + 1);
    int sum = 0;
    for (int r : {a, (a + step) % q})
      for (int x = r; x < length; x += q)
        sum += cells[x];
    if (scores[a] != sum)
      std::abort();
    referenceMax = std::max(referenceMax, sum);
  }
  if (best != referenceMax)
    std::abort();
#endif
  return best;
}

inline Domain candidates(const Scores &s, int threshold, Domain allowed) {
  if (threshold <= 0)
    return allowed;
  // The rebased 16-bit phase scores are unsigned. The intrinsic accepts signed lanes.
  auto t = _mm512_set1_epi16(std::bit_cast<std::int16_t>(static_cast<std::uint16_t>(threshold)));
  return allowed & Domain{PhaseMask(_mm512_cmpge_epu16_mask(s.lo, t)) |
                              (PhaseMask(_mm512_cmpge_epu16_mask(s.hi, t)) << 32),
                          _mm512_cmpge_epu16_mask(s.extra, t)};
}

inline bool dominatedFast(const CellSet &h, int k, int a, Domain allowed) {
  const CellSet &mine = passes[k].hits[a];
  int x = -1;
  for (int w = 0; w < wordCount; ++w) {
    PhaseMask xs = h.w[w] & mine.w[w];
    if (xs) {
      x = 64 * w + slotFirst(xs);
      break;
    }
  }
  if (x == -1)
    return a != slotFirst(allowed);
  Domain others = passes[k].choices[x] & allowed & ~single(a);
  if (!others)
    return false;
  int b = slotFirst(others);
  const CellSet &theirs = passes[k].hits[b];
  auto h0 = _mm512_loadu_si512(h.w), ma = _mm512_loadu_si512(mine.w), mb = _mm512_loadu_si512(theirs.w);
  PhaseMask loss = 0, gain = 0;
  for (int w = 8; w < wordCount; w++) {
    loss |= h.w[w] & mine.w[w] & ~theirs.w[w];
    gain |= h.w[w] & theirs.w[w] & ~mine.w[w];
  }
  if (loss || _mm512_test_epi64_mask(_mm512_andnot_si512(mb, ma), h0))
    return false;
  return b < a || gain || _mm512_test_epi64_mask(_mm512_andnot_si512(ma, mb), h0);
}
// Removing a phase is sound if another allowed phase leaves a subset
// of its holes. For equal hit sets the lower slot wins. Every nonempty phase
// has at most one possible dominator besides itself: at its first hit only
// the two phases aligning either tooth can contribute.
inline bool dominatedAtBranch(const CellSet &h, int k, int a, Domain allowed) {
  const bool discarded = dominatedFast(h, k, a, allowed);
#ifdef FORK_AUDIT_DOM
  if (discarded) {
    bool verified = false;
    const CellSet &from = passes[k].hits[a];
    for (Domain m = allowed & ~single(a); m && !verified; m.clearFirst()) {
      int b = slotFirst(m);
      const CellSet &to = passes[k].hits[b];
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

bool search(CellSet h, unsigned mask, Phases &phase, const Domain *domains, const std::uint16_t *warm,
            const int *prior = nullptr) {
  ++visited;
  if ((visited & 4095u) == 0 && (Clock::now() >= deadline))
    throw TimeLimit{};
  int holeCount = h.size();
  if (!holeCount)
    return true;
  if (!mask)
    return false;
  int n = popSlots(mask);
  if (n == 1) {
    int k = slotFirst(mask);
    Domain options = passes[k].choices[h.first()] & domains[k];
    while (options) {
      int a = slotFirst(options);
      options.clearFirst();
      if (minus(h, passes[k].hits[a]).empty()) {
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
  alignas(64) __m512i avg[2 * wordCount];
  int maxScore[maxPasses];
  Domain allowed[maxPasses];
  for (auto m = mask; m; m &= m - 1) {
    int k = slotFirst(m);
    allowed[k] = domains[k];
  }
  int fewestOptions = maxPeriod + 1, branchPass = -1;
  int weightedNeed = _mm512_reduce_add_epi32(totalInitial);
  // At the top of the tree many phases still fit the bound. Branch early
  // there and spend the remaining iterations on the more constrained nodes.
  const int maxRounds = n >= 14 ? std::min(rounds, topRounds) : rounds;
  // Each pass contributes at most its best weighted score. A phase losing
  // more than the total slack cannot appear in any completion of this node.
  for (int it = 0;; ++it) {
    if (it != 0 && (it & 127) == 0 && Clock::now() >= deadline)
      throw TimeLimit{};
    int sum = 0;
    if (prior && it == 0) {
      int residual = -weightedNeed;
      for (unsigned m = mask; m; m &= m - 1)
        residual += prior[slotFirst(m)];
      if (residual < 0)
        return false;
      for (unsigned m = mask; m; m &= m - 1) {
        int k = slotFirst(m);
        maxScore[k] = histogram(k, cells, allowed[k], scores[k]);
        residual += maxScore[k] - prior[k];
        if (residual < 0)
          return false;
        sum += maxScore[k];
      }
    } else {
      for (unsigned m = mask; m; m &= m - 1) {
        int k = slotFirst(m);
        maxScore[k] = histogram(k, cells, allowed[k], scores[k]);
        sum += maxScore[k];
      }
    }
    int slack = sum - weightedNeed;
    if (slack < 0)
      return false;
    for (auto m = mask; m; m &= m - 1) {
      int k = slotFirst(m);
      allowed[k] = candidates(scores[k], maxScore[k] - slack, allowed[k]);
      int sz = popSlots(allowed[k]);
      if (sz < fewestOptions) {
        fewestOptions = sz;
        branchPass = k;
      }
    }
    if (it >= maxRounds || fewestOptions <= 1 || n < 8)
      break;
    // Increase weights on missed cells and decrease them on overlapping hits.
    // Count hits on 512 cells in parallel and handle the remaining words separately.
    // These bitwise operations are independent per cell, so intersecting with
    // the holes once at the end gives the same counts as masking every pass.
    auto seen = zero, repeated = zero, again = zero;
    PhaseMask seenLast[wordCount]{}, repeatedLast[wordCount]{}, againLast[wordCount]{};
    for (auto m = mask; m; m &= m - 1) {
      int k = slotFirst(m);
      Domain opts = candidates(scores[k], maxScore[k], allowed[k]);
      int a = slotFirst(opts);
      const auto &hits = passes[k].hits[a];
      auto cover = _mm512_loadu_si512(hits.w);
      again = _mm512_or_si512(again, _mm512_and_si512(repeated, cover));
      repeated = _mm512_or_si512(repeated, _mm512_and_si512(seen, cover));
      seen = _mm512_or_si512(seen, cover);
      for (int w = 8; w < wordCount; w++) {
        againLast[w] |= repeatedLast[w] & hits.w[w];
        repeatedLast[w] |= seenLast[w] & hits.w[w];
        seenLast[w] |= hits.w[w];
      }
    }
    auto active = _mm512_loadu_si512(h.w);
    CellSet once, multi, triple;
    _mm512_storeu_si512(once.w, _mm512_and_si512(seen, active));
    _mm512_storeu_si512(multi.w, _mm512_and_si512(repeated, active));
    _mm512_storeu_si512(triple.w, _mm512_and_si512(again, active));
    for (int w = 8; w < wordCount; w++) {
      once.w[w] = seenLast[w] & h.w[w];
      multi.w[w] = repeatedLast[w] & h.w[w];
      triple.w[w] = againLast[w] & h.w[w];
    }
    int mass = holeCount - once.size() + multi.size() + 3 * triple.size();
    if (!mass)
      break;
    int step = std::clamp(((it < 8 ? 20 : 14) * slack + 5 * mass) / (10 * mass), 1, 80);
    auto ds = _mm512_set1_epi16(static_cast<std::int16_t>(step)), cap = _mm512_set1_epi16(weightCap),
         total = zero;
    // Polyak steps may progressively drive weights toward zero.
    // Avoid losing resolution to integer rounding. Re-evaluate the exact
    // weighted bound before any further pruning or inheritance by children.
    const bool rescale = weightedNeed < 110 * holeCount;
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
        if (rescale)
          cv = _mm512_min_epu16(_mm512_add_epi16(cv, cv), cap);
        // Accumulate the last four iterates (lanes <= 1600), then use
        // their rounded average as the final weight vector. No signed
        // lane overflows, and weights of covered cells stay zero.
        if (maxRounds >= 4 && it >= maxRounds - 4) {
          auto &av = avg[2 * w + b];
          if (it == maxRounds - 4)
            av = cv;
          else
            av = _mm512_add_epi16(av, cv);
          if (it == maxRounds - 1)
            cv = _mm512_srli_epi16(_mm512_add_epi16(av, _mm512_set1_epi16(2)), 2);
        }
        _mm512_store_si512(cells + 64 * w + 32 * b, cv);
        total = _mm512_add_epi32(total, _mm512_madd_epi16(cv, one));
      }
    }
    weightedNeed = _mm512_reduce_add_epi32(total);
  }

  // The composite passes have small domains already at the pivot root.
  // Delay them slightly, but always process singleton domains first.
  // Keep the true child count for the comparison with branching on a cell.
  if (preferPrimes && fewestOptions > 1) {
    int smallestRank = maxPeriod + 8;
    for (unsigned m = mask; m; m &= m - 1) {
      const int k = slotFirst(m);
      const int count = popSlots(allowed[k]);
      const int rank = count + ((compositeMask & (1u << k)) ? 7 : 0);
      if (rank < smallestRank) {
        smallestRank = rank;
        branchPass = k;
        fewestOptions = count;
      }
    }
  }
  int rare = -1;
  unsigned rarePasses = 0;
  if (n <= rareDepth) {
    for (int wi = 0; wi < wordCount; wi++)
      for (PhaseMask bits = h.w[wi]; bits; bits &= bits - 1) {
        int x = wi * 64 + slotFirst(bits), cnt = 0;
        unsigned whose = 0;
        for (auto m = mask; m && cnt < fewestOptions; m &= m - 1) {
          int k = slotFirst(m);
          Domain opt = passes[k].choices[x] & allowed[k];
          if (opt) {
            cnt += popSlots(opt);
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
    for (Domain opt = allowed[k]; opt; opt.clearFirst()) {
      int a = slotFirst(opt);
      if (dominatedAtBranch(h, k, a, allowed[k]))
        continue;
      phase[k] = a;
      if (search(minus(h, passes[k].hits[a]), mask ^ (1u << k), phase, allowed, cells, maxScore))
        return true;
    }
  } else {
    // Enforce an ordering among passes which could take care of x.
    for (auto m = rarePasses; m; m &= m - 1) {
      int k = slotFirst(m);
      Domain opt = allowed[k] & passes[k].choices[rare];
      for (Domain t = opt; t; t.clearFirst()) {
        int a = slotFirst(t);
        if (dominatedAtBranch(h, k, a, allowed[k]))
          continue;
        phase[k] = a;
        if (search(minus(h, passes[k].hits[a]), mask ^ (1u << k), phase, allowed, cells, maxScore))
          return true;
      }
      allowed[k] &= ~opt;
      if (!allowed[k])
        return false;
    }
  }
  return false;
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
      if (a == period[i] - 1 || a == period[i] - 1 - step)
        continue;
      passes[i].allowed |= single(a);
      for (int residue : {a, (a + step) % period[i]}) {
        for (int x = residue; x < length; x += period[i]) {
          passes[i].hits[a].set(x);
          passes[i].choices[x] |= single(a);
        }
      }
    }
  }
}

bool validPhase(int k, int a) { return a >= 0 && a < period[k] && bool(passes[k].allowed & single(a)); }

template <typename Integer = int> Integer parseInt(std::string_view text, const char *name) {
  Integer value = 0;
  const char *end = text.data() + text.size();
  const auto [last, error] = std::from_chars(text.data(), end, value);
  if (error != std::errc{} || last != end)
    throw std::invalid_argument(std::string("invalid ") + name);
  return value;
}

Root readRoot(const char *path, int index, const Root &fixedPasses) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error(std::string("cannot read root file: ") + path);
  Root result{};
  bool found = false;
  std::string line;
  std::size_t lineNumber = 0;
  while (std::getline(input, line)) {
    ++lineNumber;
    std::istringstream row(line);
    row >> std::ws;
    if (row.eof())
      continue;
    auto malformed = [&] {
      return std::invalid_argument("invalid root file at line " + std::to_string(lineNumber));
    };
    int rowLength, rowIndex;
    if (!(row >> rowLength >> rowIndex) || rowLength < 1 || rowIndex < 0)
      throw malformed();
    Root prefix;
    for (std::size_t j = 0; j < prefix.size(); ++j)
      if (!(row >> prefix[j]) || !validPhase(fixedPasses[j], prefix[j]))
        throw malformed();
    row >> std::ws;
    if (!row.eof())
      throw malformed();
    if (rowLength != length || rowIndex != index)
      continue;
    if (found)
      throw std::invalid_argument("duplicate index for requested length");
    result = prefix;
    found = true;
  }
  if (input.bad())
    throw std::runtime_error("error reading root file");
  if (!found)
    throw std::invalid_argument("index not found for requested length");
  return result;
}

void readPivotDomains(const char *path, Domains &domains) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error(std::string("cannot read pivot masks: ") + path);
  std::string line;
  if (!std::getline(input, line))
    throw std::invalid_argument("missing pivot mask line");
  std::istringstream row(line);
  for (int k : pivotDomainPasses) {
    std::string low, high;
    if (!(row >> low >> high))
      throw std::invalid_argument("pivot masks require five low/high pairs");
    const Domain allowed{parseInt<PhaseMask>(low, "low 64-bit mask"),
                         parseInt<std::uint32_t>(high, "high 32-bit mask")};
    if (!allowed || bool(allowed & ~passes[k].allowed))
      throw std::invalid_argument("empty or illegal pivot mask for period " + std::to_string(period[k]));
    domains[k] = allowed;
  }
  row >> std::ws;
  input >> std::ws;
  if (!row.eof() || !input.eof() || input.bad())
    throw std::invalid_argument("extra or unreadable pivot mask data");
}

void checkWitness(const Phases &phase, const Root &root, const Root &fixedPasses, const Domains &permitted) {
  for (std::size_t j = 0; j < root.size(); ++j)
    if (phase[fixedPasses[j]] != root[j])
      throw std::logic_error("solution changed a root phase");
  for (int k = 0; k < maxPasses; ++k)
    if (!validPhase(k, phase[k]) || !(permitted[k] & single(phase[k])))
      throw std::logic_error("solution has an invalid phase");
  for (int x = -1; x < length; ++x) {
    bool hit = false;
    for (int k = 0; k < maxPasses; ++k) {
      const int r = (x - phase[k] + period[k]) % period[k];
      if (r == 0 || r == 2 * (k / 2 + 1)) {
        hit = true;
        break;
      }
    }
    if (hit != (x >= 0))
      throw std::logic_error("solution failed direct cell verification");
  }
}

int solve(int argc, char **argv) {
  const bool pivot = argc > 1 && std::string_view(argv[1]) == "--pivot";
  preferPrimes = pivot;
  if (pivot) {
    --argc;
    ++argv;
  }
  const int indexArg = pivot ? 4 : 3;
  const int extraArg = indexArg + 5;
  if (argc < extraArg)
    throw std::invalid_argument("usage: fork_search_13 [--pivot] LENGTH ROOT_FILE [MASK_FILE in pivot mode] "
                                "INDEX ROUNDS TOP_ROUNDS RARE_DEPTH SECONDS [pass:phase ...]");
  length = parseInt(argv[1], "length");
  const int index = parseInt(argv[indexArg], "index");
  rounds = parseInt(argv[indexArg + 1], "round count");
  topRounds = parseInt(argv[indexArg + 2], "top round count");
  rareDepth = parseInt(argv[indexArg + 3], "rare depth");
  const int seconds = parseInt(argv[indexArg + 4], "seconds");
  if (length < 1 || length > maxLength || index < 0 || rounds < 1 || topRounds < 1 || rareDepth < 0 ||
      rareDepth > maxPasses || seconds < 0)
    throw std::invalid_argument("parameter out of range (length 1..704, index and seconds nonnegative, "
                                "rounds positive, rare depth 0..26)");

  initializePasses();
  const Root &fixedPasses = pivot ? pivotPrefix : originalPrefix;
  const Root root = readRoot(argv[2], index, fixedPasses);
  Domains permitted;
  for (int k = 0; k < maxPasses; ++k)
    permitted[k] = passes[k].allowed;
  if (pivot)
    readPivotDomains(argv[3], permitted);
  Phases phase{};
  CellSet holes = interval;
  unsigned mask = (1u << maxPasses) - 1;
  for (std::size_t j = 0; j < root.size(); ++j) {
    const int k = fixedPasses[j];
    phase[k] = root[j];
    holes = minus(holes, passes[k].hits[root[j]]);
    mask &= ~(1u << k);
  }

  unsigned extraPasses = 0;
  for (int j = extraArg; j < argc; ++j) {
    const std::string_view flag(argv[j]);
    const auto separator = flag.find(':');
    if (separator == std::string_view::npos)
      throw std::invalid_argument("expected pass:phase");
    const int k = parseInt(flag.substr(0, separator), "pass");
    const int a = parseInt(flag.substr(separator + 1), "phase");
    if (k < 0 || k >= maxPasses || !(mask & (1u << k)) || !validPhase(k, a) || !(permitted[k] & single(a)) ||
        (extraPasses & (1u << k)))
      throw std::invalid_argument("invalid or duplicate extra phase restriction");
    extraPasses |= 1u << k;
    permitted[k] = single(a);
  }
  Domains domains{};
  for (unsigned m = mask; m; m &= m - 1) {
    const int k = std::countr_zero(m);
    const Domain original = permitted[k];
    Domain remaining = original;
    for (Domain opts = original; opts; opts.clearFirst()) {
      const int a = slotFirst(opts);
      if (dominatedAtBranch(holes, k, a, original))
        remaining &= ~single(a);
    }
    if (!remaining)
      throw std::logic_error("dominance removed the entire domain");
    domains[k] = remaining;
    phase[k] = slotFirst(remaining);
  }

  const auto start = Clock::now();
  if (seconds > 0)
    deadline = start + std::chrono::seconds(seconds);
  bool timedOut = false;
  try {
    if (search(holes, mask, phase, domains.data(), nullptr)) {
      checkWitness(phase, root, fixedPasses, permitted);
      std::printf("FREE13 YES index=%d length=%d phases=", index, length);
      for (int k = 0; k < maxPasses; ++k)
        std::printf("%s%d", k ? " " : "", phase[k]);
      std::putchar('\n');
      return 0;
    }
  } catch (const TimeLimit &) {
    timedOut = true;
  }
  const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
  const char *status = timedOut ? "TIME" : extraPasses == 0 ? "NO" : "PARTIAL_NO";
  std::printf("FREE13 %s index=%d length=%d holes=%d nodes=%llu sec=%.4f prefix=%d %d %d %d %d\n", status,
              index, length, holes.size(), visited, elapsed, root[0], root[1], root[2], root[3], root[4]);
  return timedOut ? 3 : 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    return solve(argc, argv);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
  }
}
