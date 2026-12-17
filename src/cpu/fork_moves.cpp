// Exact breadth-first search of the component of a covering. A move changes
// one phase and at most maxHoles cells of the original interval can remain uncovered.
// See README for the memory budget and the optional AVX-512 build.
#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(FORK_VPOPCNT)
#include <immintrin.h>
#endif
using namespace std;
namespace {
using U = std::uint64_t;
static_assert(sizeof(unsigned) == 4);
constexpr int maxPasses = 40, words = 32, tailSize = 12;
// Store all but the last 12 phases once for every distinct prefix. The high
// byte of pre records which pass generated this node. It is not part
// of the state identity.
constexpr unsigned reservedBucket = ~0u, prefixIdMask = (1u << 24) - 1;
struct State {
    unsigned pre;
    unsigned char suffix[tailSize];
};
static_assert(sizeof(State) == 16);
struct Head {
    unsigned char value[maxPasses - tailSize];
};
struct Key {
    unsigned char a[maxPasses];
};
struct alignas(64) Bits {
    U w[words];
    void add(int x) { w[x / 64] |= 1ull << (x % 64); }
};
int k, passes, length, maxHoles, period[maxPasses], gap[maxPasses], split;
Bits missMask[maxPasses][122], start;
unsigned char leftPhase[maxPasses][2048], rightPhase[maxPasses][2048];
unsigned hashId[maxPasses][122], tableMask, hashTag, limit;
unique_ptr<atomic<unsigned>[]> slots, prefixSlots;
unique_ptr<State[]> rows;
unique_ptr<Head[]> heads;
atomic<unsigned> rowCount{0}, prefixCount{0};
atomic<bool> limited{false};
unsigned prefixMask;
struct Local {
    long long hist[10]{};
    bool changed[maxPasses]{};
    int best = 0;
};
// A worker reserves a bucket before appending to the next BFS layer.
// A release store publishes the immutable row to other threads.
inline unsigned ready(atomic<unsigned> &cell) {
    unsigned z;
    while ((z = cell.load(memory_order_acquire)) == reservedBucket) {
#ifdef FORK_VPOPCNT
        _mm_pause();
#else
        this_thread::yield();
#endif
    }
    return z;
}
unsigned intern(const unsigned char *a) {
    unsigned h = 0;
    for (int i = 0; i < split; ++i)
        h ^= hashId[i][a[i]];
    h &= prefixMask;
    for (;;) {
        auto &b = prefixSlots[h];
        unsigned z = ready(b);
        if (!z) {
            if (!b.compare_exchange_strong(z, reservedBucket, memory_order_relaxed)) continue;
            unsigned i = prefixCount.fetch_add(1, memory_order_relaxed);
            if (i >= min(prefixIdMask, prefixMask * 4 / 5)) {
                limited = true;
                b.store(0);
                return 0;
            }
            memcpy(heads[i].value, a, split);
            b.store(i + 1, memory_order_release);
            return i;
        }
        if (!memcmp(heads[z - 1].value, a, split)) return z - 1;
        h = (h + 1) & prefixMask;
    }
}
// The low bits address the table. The other bits only filter mismatches.
// Even identical hashes must pass a suffix comparison and an exact check
// of the prefix (interned ID or byte-for-byte comparison).
inline void put(const unsigned char *a, unsigned hash, int j, unsigned pre) {
    unsigned h = hash & tableMask;
    for (;;) {
        auto &b = slots[h];
        unsigned z = ready(b);
        if (!z) {
            if (!b.compare_exchange_strong(z, reservedBucket, memory_order_relaxed)) continue;
            unsigned i = rowCount.fetch_add(1, memory_order_relaxed);
            if (i >= limit) {
                limited = true;
                b.store(0);
                return;
            }
            auto &st = rows[i];
            unsigned id = j < split ? intern(a) : pre;
            st.pre = id | (unsigned(j) << 24);
            memcpy(st.suffix, a + split, tailSize);
            b.store((i + 1) | (hash & hashTag), memory_order_release);
            return;
        }
        if (((z ^ hash) & hashTag) == 0) {
            const State &s = rows[(z & tableMask) - 1];
            if (!memcmp(s.suffix, a + split, tailSize)) {
                if (j >= split) {
                    if ((s.pre & prefixIdMask) == pre) return;
                } else if (!memcmp(heads[s.pre & prefixIdMask].value, a, split))
                    return;
            }
        }
        h = (h + 1) & tableMask;
    }
}
// Every edge can be traversed in either direction. A neighbour of a vertex
// at distance d+1 has distance at least d. After finishing layer d we can
// discard everything before it. Rebuild occasionally, with all workers idle.
void compact(unsigned discard) {
    const unsigned kept = rowCount.load() - discard;
    memmove(rows.get(), rows.get() + discard, size_t(kept) * sizeof(State));
    for (unsigned h = 0; h <= tableMask; ++h)
        slots[h].store(0, memory_order_relaxed);
    for (unsigned i = 0; i < kept; ++i) {
        const State &s = rows[i];
        const Head &head = heads[s.pre & prefixIdMask];
        unsigned hash = 0;
        for (int j = 0; j < split; ++j)
            hash ^= hashId[j][head.value[j]];
        for (int j = 0; j < tailSize; ++j)
            hash ^= hashId[split + j][s.suffix[j]];
        unsigned h = hash & tableMask;
        while (slots[h].load(memory_order_relaxed)) h = (h + 1) & tableMask;
        slots[h].store((i + 1) | (hash & hashTag), memory_order_relaxed);
    }
    rowCount = kept;
}
inline Bits both(const Bits &a, const Bits &b) {
    Bits z;
    for (int i = 0; i < words; i++)
        z.w[i] = a.w[i] & b.w[i];
    return z;
}
inline int pop(const Bits &a) {
#if defined(FORK_VPOPCNT)

    __m512i acc = _mm512_setzero_si512();
    for (int i = 0; i < words; i += 8)
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_load_si512(a.w + i)));
    return int(_mm512_reduce_add_epi64(acc));
#else
    int result = 0;
    for (auto word : a.w)
        result += std::popcount(word);
    return result;
#endif
}
inline int popBoth(const Bits &a, const Bits &b) {
#if defined(FORK_VPOPCNT)

    __m512i acc = _mm512_setzero_si512();
    for (int i = 0; i < words; i += 8)
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_and_si512(
                                        _mm512_load_si512(a.w + i), _mm512_load_si512(b.w + i))));
    return int(_mm512_reduce_add_epi64(acc));
#else
    return pop(both(a, b));
#endif
}
bool covered(Key &v, int x) {
    for (int i = 0; i < passes; i++) {
        int r = (x - v.a[i]) % period[i];
        if (r < 0) r += period[i];
        if (!r || r == gap[i]) return true;
    }
    return false;
}
mutex output;
Key root{};
void overlap(Local &info, Key &v, int h, int *holes) {
    int lo = h ? holes[0] : length, hi = h ? length - 1 - holes[h - 1] : length;
    // Each run overlapping the original interval can only extend beyond an end.
    int add = 0;
    if (lo > 0)
        while (add < length - lo + 1 && covered(v, -1 - add))
            add++;
    int after = 0;
    if (hi > 0)
        while (after < length - hi + 1 && covered(v, length + after))
            after++;
    int len = h ? max(lo + add, hi + after) : length + add + after;
    if (len > length && len > info.best) {
        int off = !h || lo + add >= hi + after ? -add : holes[h - 1] + 1;
        lock_guard<mutex> lock(output);
        printf("WIN %d %d", k, len);
        for (int j = 0; j < passes; j++)
            printf(" %d", ((int(v.a[j]) - off) % period[j] + period[j]) % period[j]);
        puts("");
        fflush(stdout);
        info.best = len;
    }
}
void explore(const State &st, Local &info) {
    Key v;
    int last = st.pre >> 24;
    unsigned pre = st.pre & prefixIdMask;
    memcpy(v.a, heads[pre].value, split);
    memcpy(v.a + split, st.suffix, tailSize);
    alignas(64) Bits pref[maxPasses + 1];
    pref[0] = start;
    unsigned hash = 0;
    for (int j = 0; j < passes; j++) {
        pref[j + 1] = both(pref[j], missMask[j][v.a[j]]);
        hash ^= hashId[j][v.a[j]];
        info.changed[j] |= v.a[j] != root.a[j];
    }
    int h = 0, miss[10];
    for (int i = 0; i < words; i++)
        for (U bits = pref[passes].w[i]; bits; bits &= bits - 1) {
            if (h >= maxHoles) abort();
            miss[h++] = 64 * i + countr_zero(bits);
        }
    info.hist[h]++;
    overlap(info, v, h, miss);
    Bits suffix = start;
    for (int j = passes - 1; j >= 0; j--) {
        int a = v.a[j];
        Bits need = both(pref[j], suffix);
        suffix = both(suffix, missMask[j][a]);
        // All legal phases of the incoming pass were already offered by
        // the parent, with exactly these phases at the other passes.
        if (j == last) continue;
        // need is the set of holes after temporarily removing pass j.
        const int required = pop(need);
        auto tryphase = [&](int b, bool all) {
            if (a == b) return;
            if (!all && popBoth(need, missMask[j][b]) > maxHoles) return;
            v.a[j] = (unsigned char)b;
            put(v.a, hash ^ hashId[j][a] ^ hashId[j][b], j, pre);
        };
        if (required <= maxHoles) {
            for (int b = 0; b < period[j]; b++)
                tryphase(b, true);
        } else {
            // A legal replacement must cover some cell in need.
            // Reusing one of the removed teeth gives the two gap shifts.
            // All other replacements lose required-h private cells and must
            // cover at least one of the h previously uncovered cells.
            int b = a - gap[j];
            if (b < 0) b += period[j];
            tryphase(b, false);
            b = a + gap[j];
            if (b >= period[j]) b -= period[j];
            tryphase(b, false);
            if (required <= maxHoles + h)
                for (int i = 0; i < h; i++) {
                    int x = miss[i];
                    tryphase(leftPhase[j][x], false);
                    tryphase(rightPhase[j][x], false);
                }
        }
        v.a[j] = (unsigned char)a;
    }
}
int number(const char *arg) {
    string_view s(arg);
    int value;
    auto result = from_chars(s.data(), s.data() + s.size(), value);
    if (result.ec != errc{} || result.ptr != s.data() + s.size())
        throw invalid_argument("invalid integer: " + string(s));
    return value;
}

int solve(int argc, char **argv) {
    if (argc < 3 || argc > 6)
        throw invalid_argument("Usage: fork_moves k holes [table_bits [threads [records_file]]]");
    k = number(argv[1]);
    maxHoles = number(argv[2]);
    int tableBits = argc > 3 ? number(argv[3]) : 23;
    int threads = argc > 4 ? number(argv[4]) : 8;
    if (k < 13 || k > 20 || maxHoles < 0 || maxHoles > 6 || tableBits < 10 || tableBits > 28 ||
        threads < 1 || threads > 128)
        throw invalid_argument("Expected k=13..20, holes=0..6, table_bits=10..28, threads=1..128");
    limit = unsigned((1ull << tableBits) * 78 / 100);
    tableMask = (1u << tableBits) - 1;
    hashTag = ~tableMask;
    prefixMask = (1u << min(24, tableBits)) - 1;
    ifstream in(argc > 5 ? argv[5] : "data/lower_bounds.txt");
    int prev;
    while (in >> prev >> length) {
        if (prev != k) {
            string line;
            getline(in, line);
            continue;
        }
        break;
    }
    if (!in || length > 2048 || length <= 0)
        throw invalid_argument("missing record or length outside 1..2048");
    passes = 2 * k;
    split = passes - tailSize;
    for (int x = 0; x < length; x++)
        start.add(x);
    mt19937 gen(782342);
    unsigned hash = 0;
    for (int j = 0; j < passes; j++) {
        period[j] = 6 * (j / 2 + 1) + (j % 2 ? 1 : -1);
        gap[j] = 2 * (j / 2 + 1);
        int initial;
        if (!(in >> initial) || initial < 0 || initial >= period[j])
            throw invalid_argument("invalid phase in starting record");
        root.a[j] = static_cast<unsigned char>(initial);
        for (int x = 0; x < length; x++) {
            leftPhase[j][x] = static_cast<unsigned char>(x % period[j]);
            rightPhase[j][x] = static_cast<unsigned char>((x + period[j] - gap[j]) % period[j]);
        }
        for (int a = 0; a < period[j]; a++) {
            hashId[j][a] = gen();
            for (int x = 0; x < length; x++)
                if (leftPhase[j][x] != a && rightPhase[j][x] != a) missMask[j][a].add(x);
        }
        hash ^= hashId[j][root.a[j]];
    }
    for (int x = 0; x < length; x++)
        if (!covered(root, x))
            throw invalid_argument("starting placement does not cover the interval");
    printf("k=%d length=%d holes<=%d max_rows=%u threads=%d\n", k, length, maxHoles, limit,
           threads);
    printf("depth processed discovered prefixes counts_by_holes_at_depth(0..%d) seconds\n",
           maxHoles);
    slots.reset(new atomic<unsigned>[tableMask + 1]());
    prefixSlots.reset(new atomic<unsigned>[prefixMask + 1]());
    heads.reset(new Head[prefixMask + 1]);
    rows.reset(new State[limit]);
    put(root.a, hash, 255, intern(root.a));
    auto t0 = chrono::steady_clock::now();
    unsigned begin = 0;
    unsigned long long discarded = 0;
    long long totals[10]{};
    bool changed[maxPasses]{};
    int best = length;
    for (int depth = 0; begin < rowCount && !limited; depth++) {
        unsigned end = rowCount;
        vector<Local> counts(threads);
        atomic<unsigned> next{begin};
        vector<jthread> workers;
        workers.reserve(threads);
        for (int t = 0; t < threads; t++)
            workers.emplace_back([&, t] {
                Local info{};
                while (!limited) {
                    unsigned from = next.fetch_add(256, memory_order_relaxed);
                    if (from >= end) break;
                    for (unsigned i = from; i < min(from + 256, end) && !limited; i++)
                        explore(rows[i], info);
                }
                counts[t] = info;
            });
        for (auto &th : workers)
            th.join();
        // The last layer was processed only in part if a table filled up.
        // Its counters include failed reservations, so do not report them.
        if (limited) break;
        printf("%d %llu %llu %u", depth, discarded + end, discarded + rowCount.load(),
               prefixCount.load());
        for (int r = 0; r <= maxHoles; r++) {
            long long val = 0;
            for (auto &c : counts)
                val += c.hist[r];
            totals[r] += val;
            printf(" %lld", val);
        }
        for (auto &c : counts) {
            best = max(best, c.best);
            for (int j = 0; j < passes; j++)
                changed[j] |= c.changed[j];
        }
        printf(" %.3f\n", chrono::duration<double>(chrono::steady_clock::now() - t0).count());
        fflush(stdout);
        if (begin && end < rowCount && rowCount >= limit / 2) {
            compact(begin);
            discarded += begin;
            end -= begin;
        }
        begin = end;
    }
    if (limited) {
        fprintf(stderr,
                "Incomplete search: table limit reached. Increase table_bits if memory permits.\n");
        return 5;
    }
    printf("EXACT k=%d H=%d rows=%llu holes", k, maxHoles, discarded + rowCount.load());
    for (int r = 0; r <= maxHoles; r++)
        printf(" %lld", totals[r]);
    printf("\nMovable periods:");
    for (int j = 0; j < passes; j++)
        if (changed[j]) printf(" %d", period[j]);
    puts("");
    if (best == length) puts("No longer overlapping interval is reachable.");
    return 0;
}

} // namespace
int main(int argc, char **argv) {
    try {
        return solve(argc, argv);
    } catch (const exception &error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
