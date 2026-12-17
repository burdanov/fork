// Generate starting phases for the local search. These rows need not cover
// the interval. Each row is: minimum slack, prefix holes, final holes, phases.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace {
constexpr int maxForks = 20, maxPeriod = 6 * maxForks + 1;
constexpr int maxLength = 8192, maxSeeds = 5000;
using Phases = std::array<int, 2 * maxForks>;

struct Candidate {
    int slack, holes, missing;
    Phases phases;

    int rank() const { return 15 * holes + 4 * missing - slack; }

    bool operator<(const Candidate& other) const {
        if (rank() != other.rank()) return rank() < other.rank();
        return phases < other.phases;
    }
};

struct Pass {
    int period, gap;
    // At cell x, either of these phases covers x.
    std::uint8_t left[maxLength], right[maxLength];

    explicit Pass(int j, int length) {
        int i = j / 2 + 1;
        period = 6 * i + (j % 2 ? 1 : -1);
        gap = 2 * i;
        for (int x = 0; x < length; ++x) {
            left[x] = static_cast<std::uint8_t>(x % period);
            right[x] = static_cast<std::uint8_t>((x + period - gap) % period);
        }
    }

    int second(int a) const {
        int x = a + gap;
        return x < period ? x : x - period;
    }
};

class Generator {
    int length, prefix, total;
    std::mt19937 rng;
    std::vector<Pass> passes;
    int count[maxLength], holes[maxLength], weight[maxLength], hits[maxLength];

    void update(const Pass& pass, int phase, int delta) {
        for (int r : {phase, pass.second(phase)})
            for (int x = r; x < length; x += pass.period) count[x] += delta;
    }

    int greedy(const Pass& pass, int noise, int previous = -1) {
        int bins[maxPeriod]{};
        for (int x = 0; x < length; ++x) bins[pass.left[x]] += count[x] == 0;
        int peak = -1, best = 0;
        for (int a = 0; a < pass.period; ++a) {
            int gain = bins[a] + bins[pass.second(a)];
            int score = 64 * gain + static_cast<int>(rng() % noise);
            if (score > peak || (score == peak && a == previous)) {
                peak = score;
                best = a;
            }
        }
        return best;
    }

    void buildPrefix(Phases& phases) {
        std::fill_n(count, length, 0);
        Phases order;
        std::iota(order.begin(), order.end(), 0);
        // Start with 5 and 7, then the composite periods 25, 35, 49 when present.
        int first = 2;
        for (int j : {7, 10, 15})
            if (j < prefix) std::swap(order[first++], order[j]);
        std::shuffle(order.begin() + first, order.begin() + prefix, rng);
        int noise = 32 + static_cast<int>(rng() % 240);
        for (int i = 0; i < prefix; ++i) {
            int j = order[i];
            const Pass& pass = passes[j];
            bool random = i < 2 || (rng() % 11 == 0 && j < 7);
            phases[j] = random ? static_cast<int>(rng() % pass.period) : greedy(pass, noise);
            update(pass, phases[j], 1);
        }
        int rounds = static_cast<int>(rng() % 5);
        for (int round = 0; round < rounds; ++round) {
            std::shuffle(order.begin() + 2, order.begin() + prefix, rng);
            for (int i = 2; i < prefix; ++i) {
                int j = order[i];
                const Pass& pass = passes[j];
                update(pass, phases[j], -1);
                phases[j] = greedy(pass, round + 1 == rounds ? 64 : noise, phases[j]);
                update(pass, phases[j], 1);
            }
        }
    }

    Candidate chooseTail(Phases& phases) {
        int n = 0;
        for (int x = 0; x < length; ++x)
            if (!count[x]) holes[n++] = x;
        std::fill_n(weight, n, 16);
        Candidate best{std::numeric_limits<int>::max(), n, n + 1, {}};
        for (int round = 0; round < 24; ++round) {
            // Each remaining pass independently maximizes its weighted hits.
            // Negative slack rules out a full cover for this particular prefix.
            int slack = -std::accumulate(weight, weight + n, 0);
            std::fill_n(hits, n, 0);
            for (int j = prefix; j < total; ++j) {
                const Pass& pass = passes[j];
                int scores[maxPeriod]{};
                for (int i = 0; i < n; ++i) {
                    int x = holes[i];
                    scores[pass.left[x]] += weight[i];
                    scores[pass.right[x]] += weight[i];
                }
                int a = static_cast<int>(std::max_element(scores, scores + pass.period) - scores);
                phases[j] = a;
                slack += scores[a];
                for (int i = 0; i < n; ++i) {
                    int x = holes[i];
                    hits[i] += pass.left[x] == a || pass.right[x] == a;
                }
            }
            best.slack = std::min(best.slack, slack);
            int missing = 0, unbalanced = 0;
            for (int i = 0; i < n; ++i) {
                missing += hits[i] == 0;
                unbalanced += hits[i] != 1;
            }
            if (missing < best.missing) {
                best.missing = missing;
                best.phases = phases;
            }
            if (best.slack < -5 || !missing) break;
            // Favor missed cells and lower the price of duplicate hits.
            int step = std::clamp((2 * slack + unbalanced / 2) / (unbalanced + 1), 1, 11);
            for (int i = 0; i < n; ++i) {
                int direction = std::clamp(1 - hits[i], -1, 1);
                weight[i] = std::clamp(weight[i] + step * direction, 0, 100);
            }
        }
        return best;
    }

public:
    Generator(int k, int b, int target, std::uint32_t seed)
        : length(target), prefix(2 * b), total(2 * k), rng(seed) {
        passes.reserve(total);
        for (int j = 0; j < total; ++j) passes.emplace_back(j, length);
    }

    void run(std::uint32_t trials) {
        // Keep only the best rows so memory use is independent of trials.
        std::vector<Candidate> pool;
        pool.reserve(maxSeeds);
        for (std::uint32_t i = 0; i < trials; ++i) {
            Phases phases{};
            buildPrefix(phases);
            Candidate row = chooseTail(phases);
            // Keep a small sample of infeasible prefixes for walks that can
            // also modify the early passes.
            if (row.slack < 0 && i % 100 != 0) continue;
            if (pool.size() < maxSeeds) {
                pool.push_back(row);
            } else {
                if (!(row < pool.front())) continue;
                std::pop_heap(pool.begin(), pool.end());
                pool.back() = row;
            }
            std::push_heap(pool.begin(), pool.end());
        }
        std::sort_heap(pool.begin(), pool.end());
        for (const auto& row : pool) {
            std::cout << row.slack << ' ' << row.holes << ' ' << row.missing;
            for (int j = 0; j < total; ++j) std::cout << ' ' << row.phases[j];
            std::cout << '\n';
        }
    }
};

template<class T>
bool parse(std::string_view text, T& value) {
    const char* end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}
}  // namespace

int main(int argc, char** argv) {
    int k, b, length;
    std::uint32_t count, seed;
    if (argc != 6 || !parse(argv[1], k) || !parse(argv[2], b) || !parse(argv[3], length) ||
        !parse(argv[4], count) || !parse(argv[5], seed) || k < 13 || k > maxForks ||
        b < 1 || b >= k || length < 1 || length > maxLength || count == 0) {
        std::cerr << "Usage: fork_seeds k b L count seed\n"
                  << "13 <= k <= 20, 1 <= b < k, 1 <= L <= 8192, "
                  << "count > 0 and seed >= 0 (unsigned 32-bit)\n";
        return 2;
    }
    Generator(k, b, length, seed).run(count);
    std::cout.flush();
    return std::cout ? 0 : 1;
}
