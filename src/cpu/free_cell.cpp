// Finite certificate for arbitrary fork phases. See docs/free-cell-300m.md.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <charconv>
#include <string_view>
#include <exception>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace {
using U = std::uint64_t;
constexpr int K = 300'000'000, N = 6 * K + 1;
constexpr U unit = 10'000'000'000'000'000ULL, tiny = 1000;
// Counts and their increments are bounded by the number of d <= N/7.
static_assert(N < 2'000'000'000);
std::vector<int> primes;

int cap(int p) {
    if (p <= 7) return 200;
    if (p <= 13) return 167;
    if (p <= 43) return 160;
    if (p <= 73) return 172;
    if (p <= 109) return 190;
    if (p <= 157) return 210;
    if (p <= 211) return 245;
    if (p <= 307) return 300;
    return 350;
}

int cutoff(int p) {
    if (p < 100) return 55;
    if (p < 160) return 90;
    if (p < 450) return 135;
    if (p < 900) return 150;
    return 100;
}

U add(U x, U y) {
    if (x + y < x) throw std::overflow_error("addition");
    return x + y;
}
U mul(U x, U y) {
    if (y && x > ~U(0) / y) throw std::overflow_error("multiplication");
    return x * y;
}
// Exact ceil(a*b/d).
U weighted(U a, U b, U d) {
#if defined(_MSC_VER) && defined(_M_X64)
    U hi, rem, lo = _umul128(a, b, &hi);
    if (hi >= d) throw std::overflow_error("quotient");
    U q = _udiv128(hi, lo, d, &rem);
    return add(q, rem != 0);
#else
    __uint128_t v = __uint128_t(a) * b;
    if ((v >> 64) >= d) throw std::overflow_error("quotient");
    return add(U(v / d), v % d != 0);
#endif
}

struct Hash {
    std::size_t operator()(U k) const {
        k *= 0x9e3779b97f4a7c15ULL;
        return std::size_t(k ^ (k >> 31));
    }
};
// Count d in (1,x] having all prime factors among the first i primes.
thread_local std::unordered_map<U, int, Hash> memo;
int smooth(int i, int x) {
    if (!i || x < 5) return 0;
    if (primes[i-1] >= x) return (x + 1) / 6 + (x + 5) / 6 - 1;
    U key = U(i) << 32 | U(x);
    auto it = memo.find(key);
    if (it != memo.end()) return it->second;
    // Group the last primes into one loop to bound the recursion depth.
    int start = std::min(i - 1, 200);
    int count = smooth(start, x);
    for (int j = start; j < i; ++j)
        for (int v = x / primes[j]; v; v /= primes[j])
            count += 1 + smooth(j, v);
    memo.emplace(key, count);
    return count;
}

struct Bound {
    int count;
    bool small;
    int limit(int z, int y) const { return std::min(count, small ? y : z); }
};
struct Power {
    Bound large, small;
    bool present;
};
using Distribution = std::unordered_map<U, U, Hash>;
U pack(int z, int y) { return (U(z) << 32) | U(y); }
int large(U key) { return int(key >> 32); }
int small(U key) { return int(key & 0xffffffffULL); }

// For 5 we only need thresholds for pure powers: 1/2, then 10/(3*5^r).
Distribution initial(int m, int b) {
    Distribution states;
    U d = 6;
    for (int t = m / 5; t; t /= 5) d *= 5;
    U rem = d, denom = 3;
    int z = 0, y = 0;
    for (int t = m / 5, w = b / 5; t; t /= 5, w /= 5) {
        denom *= 5;
        U threshold = z == 0 ? d / 2 : 10 * (d / denom);
        states[pack(z, y)] = weighted(unit, rem - threshold, d);
        ++z;
        if (w) ++y;
        rem = threshold;
    }
    states[pack(z, y)] = weighted(unit, rem, d);
    return states;
}

void advance(int i, int m, int b, Distribution &dist, Distribution &next, U &debt) {
    int q = primes[i];
    std::vector<Power> powers;
    U den = 100;
    for (int v = m / q, w = b / q; v; v /= q, w /= q) {
        powers.push_back({{smooth(i, v), v <= b}, {smooth(i, w), true}, w > 0});
        den *= q;
    }
    // A discarded branch carries a bound on its mass times (Z+2).
    debt = add(debt, weighted(debt, cap(q), 100ULL * (q - 1)));
    next.clear();
    if (next.bucket_count() < dist.size()) next.reserve(2 * dist.size());
    for (auto [key, mass] : dist) {
        const int z = large(key), y = small(key);
        int nz = z, ny = y;
        auto put = [&](U width) {
            if (!width) return;
            U amount = weighted(mass, width, den);
            if (amount <= tiny) debt = add(debt, mul(amount, nz + 2));
            else {
                U &dest = next[pack(nz, ny)];
                dest = add(dest, amount);
            }
        };
        U remaining = den, threshold = (den / 100) * cap(q);
        for (auto power : powers) {
            threshold /= q;
            if (2 * threshold > remaining) throw std::logic_error("unordered thresholds");
            put(remaining - 2 * threshold);
            ++nz;
            if (power.present) ++ny;
            put(threshold);
            nz += power.large.limit(z, y);
            ny += power.small.limit(z, y);
            remaining = threshold;
        }
        put(remaining);
    }
    dist.swap(next);
}

struct Group { int first, last; };

// Overestimate a block using its smallest prime for denominators and
// its largest prime for the list of earlier primes.
U loss(Group g) {
    const int p = primes[g.first], i = g.last;
    const int m = N / p, b = m / cutoff(p);
    if (cap(primes[i]) != cap(p)) throw std::logic_error("inconsistent caps");
    std::vector<Bound> bounds;
    U power = 1;
    for (int v = m; v; v /= p) {
        bounds.push_back({smooth(i, v), v <= b});
        power *= p;
    }
    const U den = 100 * power;
    auto numerator = [&](int z, int y) {
        U blocked = 0;
        for (auto bound : bounds)
            blocked = add(mul(p, blocked), 2 + bound.limit(z, y));
        U a = mul(cap(p), blocked), offset = (cap(p) - 100) * power;
        return a > offset ? a - offset : 0ULL;
    };
    if (!numerator(m, b)) return 0;
    Distribution dist = initial(m, b), next;
    U debt = 0;
    for (int j = 1; j < i && primes[j] <= m; ++j)
        advance(j, m, b, dist, next, debt);
    U sum = weighted(debt, cap(p), 100ULL * (p - 1));
    for (auto [key, mass] : dist)
        sum = add(sum, weighted(mass, numerator(large(key), small(key)), den));
    return mul(sum, 1 + g.last - g.first);
}

int solve(int threads) {
    for (int p = 5; U(p - 1) * (p - 1) <= N; p += 2) {
        if (p % 3 == 0) continue;
        bool prime = true;
        for (int q : primes) {
            if (q * q > p) break;
            if (p % q == 0) { prime = false; break; }
        }
        if (prime) primes.push_back(p);
    }
    std::vector<Group> groups;
    for (int i = 1; i < int(primes.size());) {
        int p = primes[i], end = i;
        int span = p < 317 ? 0 : p < 500 ? p/30 : p < 1000 ? p/15 : p < 2000 ? p/8 : p/5;
        while (end + 1 < int(primes.size()) && primes[end+1] <= p + span) ++end;
        groups.push_back({i, end});
        i = end+1;
    }
    std::vector<U> terms(groups.size());
    std::vector<std::exception_ptr> errors(threads);
    std::atomic<std::size_t> cursor{0};
    std::vector<std::jthread> workers;
    for (int t = 0; t < threads; ++t)
        workers.emplace_back([&, t] {
            try {
                for (;;) {
                    std::size_t i = cursor.fetch_add(1);
                    if (i >= groups.size()) break;
                    terms[i] = loss(groups[i]);
                }
            } catch (...) { errors[t] = std::current_exception(); }
        });
    for (auto &worker : workers) worker.join();
    for (const auto &error : errors) if (error) std::rethrow_exception(error);
    U total = 0;
    for (std::size_t i = 0; i < groups.size(); i++) {
        total = add(total, terms[i]);
        std::printf("%d %d %llu %llu\n", primes[groups[i].first], primes[groups[i].last],
                    static_cast<unsigned long long>(terms[i]),
                    static_cast<unsigned long long>(total));
    }
    std::printf("k=%d N=%d primes=%zu loss <= %llu / %llu\n", K, N, primes.size(),
                static_cast<unsigned long long>(total), static_cast<unsigned long long>(unit));
    if (total >= unit) throw std::runtime_error("inconclusive certificate");
    std::puts("Every placement has an uncovered integer.");
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        int threads = 6;
        if (argc == 2) {
            std::string_view arg(argv[1]);
            auto end = arg.data() + arg.size();
            auto result = std::from_chars(arg.data(), end, threads);
            if (result.ec != std::errc{} || result.ptr != end) threads = 0;
        }
        if (argc > 2 || threads < 1 || threads > 128)
            throw std::invalid_argument("Usage: free_cell [threads (1..128)]");
        return solve(threads);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
