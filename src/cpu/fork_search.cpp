#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Decide whether an interval [0, length) can be covered by n forks.
// Each printed phase is the residue of the left tooth modulo the pass period.
using Word = std::uint64_t;

enum class Periods { all, primePasses, primeForks };

bool prime(int n) {
    for (int d = 2; d * d <= n; ++d)
        if (n % d == 0) return false;
    return n >= 2;
}

template<int words>
struct Cells {
    std::array<Word, words> bits{};

    void set(int x) { bits[x / 64] |= Word{1} << (x % 64); }

    bool empty() const {
        for (Word w : bits) if (w) return false;
        return true;
    }

    int first() const {
        for (int j = 0; j < words; ++j)
            if (bits[j]) return 64 * j + std::countr_zero(bits[j]);
        return -1;
    }

    Cells without(const Cells& covered) const {
        Cells result;
        for (int j = 0; j < words; ++j) result.bits[j] = bits[j] & ~covered.bits[j];
        return result;
    }

    int common(const Cells& other) const {
        int count = 0;
        for (int j = 0; j < words; ++j) count += std::popcount(bits[j] & other.bits[j]);
        return count;
    }

    void unite(const Cells& other) {
        for (int j = 0; j < words; ++j) bits[j] |= other.bits[j];
    }
};

template<int words>
class Search {
    struct Pass {
        int period, distance, index;
        std::vector<Cells<words>> hits;
        std::vector<std::array<int, 2>> choices;
        bool sharedFactor = false;
    };
    std::vector<Pass> passes;
    Cells<words> interval;
    int length;
    std::vector<std::vector<Cells<words>>> pairs;

    bool impossible(const Cells<words>& missing, int i, int& required) const {
        // A single pass cannot hit two members of a pairwise incompatible set.
        auto candidates = missing;
        for (int j = i; j < int(passes.size()); ++j) {
            int x = candidates.first();
            if (x == -1) break;
            candidates = candidates.without(pairs[i][x]);
        }
        if (candidates.first() != -1) return true;

        // Even if each later pass achieves its maximum, the current pass
        // must still cover at least 'required' cells.
        required = missing.common(missing);
        for (int j = i + 1; j < int(passes.size()); ++j) {
            int best = 0;
            for (const auto& mask : passes[j].hits) best = std::max(best, missing.common(mask));
            required -= best;
            if (required <= 0) return false;
        }
        for (const auto& mask : passes[i].hits)
            if (missing.common(mask) >= required) return false;
        return true;
    }

    bool visit(const Cells<words>& missing, unsigned available, std::vector<int>& phases) const {
        int x = missing.first();
        if (x == -1) return true;
        if (available == 0) return false;
        // Every completion hits x in at least one of the available passes.
        // For each such pass there are exactly two possible phases.
        for (auto options = available; options; options &= options - 1) {
            int i = std::countr_zero(options);
            unsigned rest = available ^ (1u << i);
            for (int phase : passes[i].choices[x]) {
                phases[passes[i].index] = phase;
                if (visit(missing.without(passes[i].hits[phase]), rest, phases)) return true;
            }
        }
        return false;
    }

    // For identical sets of holes keep the smaller phase. A strict subset is
    // always at least as easy to cover, whatever the remaining passes do.
    bool dominated(const Cells<words>& missing, const Pass& pass,
                   int phase, const Cells<words>& next) const {
        for (int other = 0; other < pass.period; ++other) {
            if (other == phase) continue;
            auto alternative = missing.without(pass.hits[other]);
            if (alternative.without(next).empty() &&
                (other < phase || !next.without(alternative).empty())) return true;
        }
        return false;
    }

    bool prefix(const Cells<words>& missing, int i, std::vector<int>& phases) const {
        int required = 0;
        if (i >= 3 && impossible(missing, i, required)) return false;
        if (passes.size() - i <= 4) {
            unsigned available = ((1u << passes.size()) - 1) & ~((1u << i) - 1);
            return visit(missing, available, phases);
        }
        const auto& pass = passes[i];
        for (int phase = 0; phase < pass.period; ++phase) {
            if (required > 0 && missing.common(pass.hits[phase]) < required) continue;
            auto next = missing.without(pass.hits[phase]);
            if (pass.sharedFactor && dominated(missing, pass, phase, next)) continue;
            phases[pass.index] = phase;
            if (prefix(next, i + 1, phases)) return true;
        }
        return false;
    }

    bool parallelSearch(std::vector<int>& answer, unsigned threads) const {
        struct Job { std::array<int, 3> phases; Cells<words> missing; };
        std::vector<Job> jobs;
        const auto& first = passes[0];
        for (int a = 0; a < first.period; ++a) {
            // Reflect the entire interval via x -> length-1-x. The left
            // tooth switches sides, so the reflected phase is length-1-a-d.
            int reflected = (length - 1 - a - first.distance + 2 * first.period) % first.period;
            if (a > reflected) continue;
            auto afterFirst = interval.without(first.hits[a]);
            for (int b = 0; b < passes[1].period; ++b) {
                auto afterSecond = afterFirst.without(passes[1].hits[b]);
                for (int c = 0; c < passes[2].period; ++c) {
                    auto missing = afterSecond.without(passes[2].hits[c]);
                    if (!dominated(afterSecond, passes[2], c, missing))
                        jobs.push_back({{a, b, c}, missing});
                }
            }
        }
        std::atomic<unsigned> next{0};
        std::atomic<bool> found{false};
        auto worker = [&] {
            std::vector<int> phases(passes.size());
            while (!found.load()) {
                unsigned index = next.fetch_add(1);
                if (index >= jobs.size()) return;
                const auto& job = jobs[index];
                for (int i = 0; i < 3; ++i) phases[passes[i].index] = job.phases[i];
                if (prefix(job.missing, 3, phases)) {
                    if (!found.exchange(true)) answer = phases;
                    return;
                }
            }
        };
        std::vector<std::thread> pool;
        for (unsigned i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& thread : pool) thread.join();
        return found.load();
    }
public:
    Search(int n, int length, Periods periods) : length(length) {
        for (int x = 0; x < length; ++x) interval.set(x);
        for (int k = 1; k <= n; ++k) {
            if (periods == Periods::primeForks && (!prime(6*k-1) || !prime(6*k+1))) continue;
            for (int p : {6 * k - 1, 6 * k + 1}) {
                if (periods == Periods::primePasses && !prime(p)) continue;
                Pass pass{p, 2 * k, int(passes.size())};
                pass.hits.resize(p);
                for (int x = 0; x < length; ++x) {
                    int left = x % p, right = (x + p - pass.distance) % p;
                    pass.choices.push_back({left, right});
                    pass.hits[left].set(x);
                    pass.hits[right].set(x);
                }
                passes.push_back(std::move(pass));
            }
        }
        // Handling related periods together exposes redundant phases early.
        for (auto& pass : passes)
            for (const auto& other : passes)
                if (pass.index != other.index && std::gcd(pass.period, other.period) > 1)
                    pass.sharedFactor = true;
        std::stable_partition(passes.begin(), passes.end(),
                              [](const Pass& pass) { return pass.sharedFactor; });
        pairs.assign(passes.size() + 1, std::vector<Cells<words>>(length));
        for (int i = int(passes.size()) - 1; i >= 0; --i) {
            for (int x = 0; x < length; ++x) {
                pairs[i][x] = pairs[i + 1][x];
                for (int phase : passes[i].choices[x]) pairs[i][x].unite(passes[i].hits[phase]);
            }
        }
    }

    void run(unsigned threads) {
        std::vector<int> phases(passes.size());
        bool covered = passes.size() >= 16 ? parallelSearch(phases, threads) : prefix(interval, 0, phases);
        if (!covered) { std::cout << "uncoverable\n"; return; }
        std::cout << "covered, left-tooth phases:";
        for (int p : phases) std::cout << ' ' << p;
        std::cout << '\n';
    }
};

int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "usage: fork_search n length [threads] [all|prime-passes|prime-forks]\n";
        return 2;
    }
    int n = std::stoi(argv[1]), length = std::stoi(argv[2]);
    int threads = int(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
    Periods periods = Periods::all;
    for (int i = 3; i < argc; ++i) {
        std::string option = argv[i];
        if (option == "prime-passes") periods = Periods::primePasses;
        else if (option == "prime-forks") periods = Periods::primeForks;
        else if (option == "all") periods = Periods::all;
        else if (option.find_first_not_of("0123456789") == std::string::npos && option.size() <= 3 && !option.empty())
            threads = std::stoi(option);
        else return 2;
    }
    if (n < 1 || n > 12 || length < 1 || length > 512 || threads < 1 || threads > 128) return 2;
    if (length <= 64) Search<1>(n, length, periods).run(threads);
    else if (length <= 128) Search<2>(n, length, periods).run(threads);
    else if (length <= 192) Search<3>(n, length, periods).run(threads);
    else if (length <= 256) Search<4>(n, length, periods).run(threads);
    else if (length <= 320) Search<5>(n, length, periods).run(threads);
    else if (length <= 384) Search<6>(n, length, periods).run(threads);
    else Search<8>(n, length, periods).run(threads);
}
