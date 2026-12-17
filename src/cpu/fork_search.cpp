#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Decide whether an interval [0, length) can be covered by n forks.
// Each printed phase is the residue of the left tooth modulo the pass period.
using Word = std::uint64_t;

enum class Periods { all, primePasses, primeForks, twoCenters, twoPassCenters };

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

    int size() const {
        int count = 0;
        for (Word w : bits) count += std::popcount(w);
        return count;
    }

    bool contains(int x) const { return (bits[x / 64] >> (x % 64)) & 1; }

    Cells without(const Cells& covered) const {
        Cells result;
        for (int j = 0; j < words; ++j) result.bits[j] = bits[j] & ~covered.bits[j];
        return result;
    }
};

template<int words>
class Search {
    static constexpr std::array fixedPeriods{5, 7, 25, 35, 49};
    static constexpr int maxPasses = 32, maxPeriod = 97, blockSize = 8;
    Periods mode;
    bool twoCenters() const {
        return mode == Periods::twoCenters || mode == Periods::twoPassCenters;
    }
    using Weights = std::array<std::uint16_t, 64 * words + blockSize>;
    using Scores = std::array<std::uint16_t, maxPeriod + blockSize>;

    struct Pass {
        int period, distance, index;
        std::vector<Cells<words>> hits;

        bool leavesLeftFree(int a) const {
            return a != period - 1 && a != period - 1 - distance;
        }
    };

    // At fixed B mod 35, the 55/77 and 65/91 pairs have at most 11 and
    // 13 joint choices. A worker owns these masks throughout the recursion.
    struct LinkedPass {
        int partner;
        std::array<int, 13> first, second;
        std::array<Cells<words>, 13> hits;
    };

    struct Domain {
        std::uint8_t values[maxPeriod]{};
        int count = 0, best = 0;
        const LinkedPass* link = nullptr;

        const Cells<words>& hits(const Pass& pass, int a) const {
            return link ? link->hits[a] : pass.hits[a];
        }

        void assign(const Pass& pass, int a, std::vector<int>& phases) const {
            phases[pass.index] = link ? link->first[a] : a;
            if (link) phases[link->partner] = link->second[a];
        }

        // Filtering keeps every phase attaining the maximum.
        int bestIndex(const Scores& scores) const {
            int pos = 0;
            while (scores[values[pos]] != best) ++pos;
            return pos;
        }

        void filter(const Scores& scores, int slack) {
            int minimum = best - slack;
            if (minimum <= 0) return;
            int kept = 0;
            for (int j = 0; j < count; ++j) {
                auto a = values[j];
                values[kept] = a;
                kept += scores[a] >= minimum;
            }
            count = kept;
        }
    };
    using Domains = std::array<Domain, maxPasses>;

    std::vector<Pass> passes;
    Cells<words> interval;
    int length, fixedCount;
    Domains initial;
    std::atomic<bool> found{false};

    // Sum adjacent residue classes in blocks so the compiler can vectorize the
    // additions. The zero padding permits the last block to cross the interval.
    // Periods 5 and 7 are fixed. At most 2*ceil(896/11) = 164 weights
    // contribute to any phase. Cap weights at 384 above length 832 so
    // even a full bin pair fits in an unsigned 16-bit integer.
    int scorePass(const Pass& pass, const Domain& domain, const Weights& weights,
                  Scores& scores) const {
        if (domain.link) {
            // Count overlaps only once. Even 55/77 has at most
            // 2*ceil(896/55) + 2*ceil(896/77) = 58 hits.
            int best = 0;
            for (int j = 0; j < domain.count; ++j) {
                int a = domain.values[j], sum = 0;
                const auto& hits = domain.link->hits[a];
                for (int w = 0; w < words; ++w)
                    for (Word bits = hits.bits[w]; bits; bits &= bits - 1)
                        sum += weights[64*w + std::countr_zero(bits)];
                scores[a] = static_cast<std::uint16_t>(sum);
                best = std::max(best, sum);
            }
            return best;
        }
        std::uint16_t bins[2 * maxPeriod + blockSize];
        for (int r = 0; r < pass.period; r += blockSize) {
            std::uint16_t block[blockSize]{};
            for (int x = r; x < length; x += pass.period)
                for (int k = 0; k < blockSize; ++k)
                    block[k] += weights[x + k];
            std::copy_n(block, blockSize, bins + r);
        }
        // Repeat the first bins so the second tooth wraps without a modulo.
        std::copy_n(bins, pass.distance, bins + pass.period);
        std::fill_n(bins + pass.period + pass.distance, blockSize, std::uint16_t{0});
        for (int r = 0; r < pass.period; r += blockSize)
            for (int k = 0; k < blockSize; ++k)
                scores[r + k] = bins[r + k] + bins[r + k + pass.distance];
        std::uint16_t best = 0;
        for (int j = 0; j < domain.count; ++j)
            best = std::max(best, scores[domain.values[j]]);
        return best;
    }

    bool search(const Cells<words>& missing, unsigned available, std::vector<int>& phases,
                const Domains& parent, const Weights* inherited = nullptr) const {
        if (missing.empty()) return true;
        if (!available || found.load(std::memory_order_relaxed)) return false;
        int holes[64 * words], count = 0, need = 0;
        Weights weights{};
        for (int j = 0; j < words; ++j) {
            for (Word bits = missing.bits[j]; bits; bits &= bits - 1) {
                int x = 64 * j + std::countr_zero(bits);
                holes[count++] = x;
                weights[x] = inherited ? (*inherited)[x] : 80;
                need += weights[x];
            }
        }

        Domains domains = parent;
        Scores scores[maxPasses];
        int branch = -1, fewest = maxPeriod + 1, bestRank = maxPeriod + 31;
        const int remaining = std::popcount(available);
        for (int round = 0;; ++round) {
            // On the first round we only removed holes, so the parent's maxima
            // bound the passes that have not yet been rescored.
            bool reuse = inherited && round == 0;
            int slack = -need;
            if (reuse)
                for (auto m = available; m; m &= m - 1)
                    slack += domains[std::countr_zero(m)].best;
            for (auto m = available; m; m &= m - 1) {
                int i = std::countr_zero(m);
                auto& domain = domains[i];
                int best = scorePass(passes[i], domain, weights, scores[i]);
                slack += best - (reuse ? domain.best : 0);
                if (reuse && slack < 0) return false;
                domain.best = best;
            }
            if (slack < 0) return false;

            // Every cover must reach the total weight of the holes. Even with
            // all other passes at their best, a phase may lose at most slack.
            for (auto m = available; m; m &= m - 1) {
                int i = std::countr_zero(m);
                domains[i].filter(scores[i], slack);
                // A short phase list can come from the fixed center modulo 5.
                // A linked choice covers two passes, so delay it less.
                // Rank changes the search order, never the number of children.
                int rank = domains[i].count;
                if (rank > 1 && twoCenters() && passes[i].period % 5 == 0)
                    rank += domains[i].link ? 10 : 30;
                if (rank < bestRank) {
                    bestRank = rank;
                    fewest = domains[i].count;
                    branch = i;
                }
            }
            // A forced choice can be applied immediately. With few passes
            // left, branching is cheaper than refining the weights.
            if (fewest == 1 || remaining < 6 || round >= 12) break;

            // As in the AVX solvers, increase the weight of holes missed by the
            // best phases and reduce it on overlaps. Only the bound prunes.
            Cells<words> once, twice, triple;
            for (auto m = available; m; m &= m - 1) {
                int i = std::countr_zero(m);
                const auto& d = domains[i];
                int phase = d.values[d.bestIndex(scores[i])];
                const auto& hits = d.hits(passes[i], phase);
                for (int j = 0; j < words; ++j) {
                    Word hit = hits.bits[j] & missing.bits[j];
                    triple.bits[j] |= hit & twice.bits[j];
                    twice.bits[j] |= hit & once.bits[j];
                    once.bits[j] |= hit;
                }
            }
            int mass = count - once.size() + twice.size() + 3 * triple.size();
            if (!mass) break;
            int step = std::clamp((17 * slack + 5 * mass) / (10 * mass), 1, 80);
            need = 0;
            for (int j = 0; j < count; ++j) {
                int x = holes[j];
                int change = 1 - once.contains(x) - twice.contains(x) - triple.contains(x);
                int updated = std::clamp(weights[x] + step * change, 0, words > 13 ? 384 : 400);
                weights[x] = static_cast<std::uint16_t>(updated);
                need += weights[x];
            }
        }
        const auto& pass = passes[branch];
        auto& choices = domains[branch];
        std::swap(choices.values[0], choices.values[choices.bestIndex(scores[branch])]);
        for (int j = 0; j < fewest; ++j) {
            int a = choices.values[j];
            choices.assign(pass, a, phases);
            if (search(missing.without(choices.hits(pass, a)), available ^ (1u << branch),
                       phases, domains, &weights)) return true;
        }
        return false;
    }

    struct Job {
        std::array<int, fixedPeriods.size()> prefix{};
        Cells<words> missing;
    };

    // Two-center normal form (docs/centers.md): all composites share
    // center B. The only common factors within the prefix are 5,7.
    // The prime partners of composites are free to join B in this range.
    static bool compatiblePrefix(const Job& job, int i) {
        const auto& a = job.prefix;
        switch (fixedPeriods[i]) {
        case 25: {
            // Reflect before anchoring so (B-A) mod 5 is 1 or 2.
            int delta = (a[2]+4 - (a[0]+1)) % 5;
            return delta == 1 || delta == 2;
        }
        case 35:
            return (a[3]+6 - (a[2]+4)) % 5 == 0 &&
                   (a[3]+6 - (a[1]+1)) % 7 != 0;
        case 49:
            return (a[4]+8 - (a[3]+6)) % 7 == 0;
        default:
            return true;
        }
    }

    void buildJobs(int i, const Job& job, std::vector<Job>& jobs) const {
        if (i == fixedCount) {
            jobs.push_back(job);
            return;
        }
        const auto& pass = passes[i];
        const auto& domain = initial[i];
        for (int j = 0; j < domain.count; ++j) {
            int a = domain.values[j];
            auto next = job.missing.without(pass.hits[a]);
            // A legal alternative leaving a subset of the holes subsumes this phase.
            // Break ties by phase, so at least one representative survives.
            bool dominated = false;
            for (int k = 0; k < domain.count; ++k) {
                int b = domain.values[k];
                if (a == b) continue;
                // Changing a center modulo a shared prime could invalidate a coloring.
                if (twoCenters() && (a-b) % (pass.period == 25 ? 5 :
                                            pass.period == 49 ? 7 : pass.period)) continue;
                auto other = job.missing.without(pass.hits[b]);
                if (other.without(next).empty() && (b < a || !next.without(other).empty())) {
                    dominated = true;
                    break;
                }
            }
            if (dominated) continue;
            Job child{job.prefix, next};
            child.prefix[i] = a;
            if (twoCenters() && !compatiblePrefix(child, i)) continue;
            buildJobs(i + 1, child, jobs);
        }
    }

    // For p = 11 or 13 the lifts of B modulo 35p enumerate every compatible
    // pair exactly once. The two lifts are independent by CRT. Keep them in
    // ordinary domains so that the weighted bound filters them before branching.
    static void linkPasses(const Pass& left, const Pass& right, int center35,
                           LinkedPass& link, Domain& domain) {
        link.partner = right.index;
        domain.link = &link;
        domain.count = 0;
        for (int j = 0; j < left.period / 5; ++j) {
            int t = center35 + 35*j;
            int a = (t + left.period - left.distance / 2) % left.period;
            int b = (t + right.period - right.distance / 2) % right.period;
            if (!left.leavesLeftFree(a) || !right.leavesLeftFree(b)) continue;
            link.first[j] = a;
            link.second[j] = b;
            for (int w = 0; w < words; ++w)
                link.hits[j].bits[w] = left.hits[a].bits[w] | right.hits[b].bits[w];
            domain.values[domain.count++] = static_cast<std::uint8_t>(j);
        }
    }

    bool parallelSearch(std::vector<int>& answer, unsigned threads) {
        found = false;
        std::vector<Job> jobs;
        buildJobs(0, Job{{}, interval}, jobs);
        std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
            return a.missing.size() < b.missing.size();
        });
        unsigned available = unsigned((Word{1} << passes.size()) - 1) & ~((1u << fixedCount) - 1);
        std::atomic<unsigned> next{0};
        auto worker = [&] {
            std::vector<int> phases(passes.size());
            Domains filtered;
            LinkedPass pair11, pair13;
            while (!found.load(std::memory_order_relaxed)) {
                unsigned index = next.fetch_add(1);
                if (index >= jobs.size()) return;
                const auto& job = jobs[index];
                for (int i = 0; i < fixedCount; ++i) phases[passes[i].index] = job.prefix[i];
                bool restrictTail = twoCenters() && passes.size() >= 18;
                unsigned active = available;
                if (restrictTail) {
                    int center35 = job.prefix[3] + 6;
                    filtered = initial;
                    for (int i = fixedCount; i < int(passes.size()); ++i) {
                        const auto& pass = passes[i];
                        if (pass.period % 5 != 0) continue;
                        auto& d = filtered[i];
                        // All fixed periods precede 55 in the original order,
                        // so stable_partition leaves these tail indices intact.
                        constexpr int p77 = 24, p91 = 29;
                        if (pass.period == 55 && passes.size() > p77) {
                            linkPasses(pass, passes[p77], center35, pair11, d);
                            active &= ~(1u << p77);
                        } else if (pass.period == 65 && passes.size() > p91) {
                            linkPasses(pass, passes[p91], center35, pair13, d);
                            active &= ~(1u << p91);
                        } else {
                            d.count = 0;
                            for (int j = 0; j < initial[i].count; ++j) {
                                auto a = initial[i].values[j];
                                if ((a + pass.distance / 2) % 5 == center35 % 5)
                                    d.values[d.count++] = a;
                            }
                        }
                        // Even if other passes suffice, return a compatible phase.
                        d.assign(pass, d.values[0], phases);
                    }
                }
                bool covered = search(job.missing, active, phases, restrictTail ? filtered : initial);
                if (covered) {
                    if (!found.exchange(true)) answer = phases;
                    return;
                }
            }
        };
        std::vector<std::jthread> pool;
        for (unsigned i = 1; i < threads && i < jobs.size(); ++i) pool.emplace_back(worker);
        worker();
        for (auto& thread : pool) thread.join();
        return found.load();
    }
public:
    Search(int n, int length, Periods periods) : mode(periods), length(length) {
        for (int x = 0; x < length; ++x) interval.set(x);
        for (int k = 1; k <= n; ++k) {
            if (periods == Periods::primeForks && (!prime(6*k-1) || !prime(6*k+1))) continue;
            for (int p : {6 * k - 1, 6 * k + 1}) {
                if (periods == Periods::primePasses && !prime(p)) continue;
                Pass pass{p, 2 * k, int(passes.size()), {}};
                pass.hits.resize(p);
                for (int x = 0; x < length; ++x) {
                    pass.hits[x % p].set(x);
                    pass.hits[(x + p - pass.distance) % p].set(x);
                }
                passes.push_back(std::move(pass));
            }
        }

        // Fix the related periods first, just as in the specialized solvers.
        auto tail = std::stable_partition(passes.begin(), passes.end(), [](const Pass& pass) {
            return std::find(fixedPeriods.begin(), fixedPeriods.end(), pass.period) != fixedPeriods.end();
        });
        fixedCount = int(tail - passes.begin());

        // Every assignment leaves a gap on the line (docs/free-cell.md).
        // Translation and deleting passes preserve the center restrictions.
        // Shift a covered run to start after a gap, leaving cell -1 uncovered.
        for (int i = 0; i < int(passes.size()); ++i) {
            auto& domain = initial[i];
            const auto& pass = passes[i];
            for (int a = 0; a < pass.period; ++a)
                if (pass.leavesLeftFree(a))
                    domain.values[domain.count++] = static_cast<std::uint8_t>(a);
        }
    }

    void run(unsigned threads) {
        std::vector<int> phases(passes.size());
        bool covered = parallelSearch(phases, passes.size() >= 12 ? threads : 1);
        if (!covered) { std::cout << "uncoverable\n"; return; }
        std::cout << "covered, left-tooth phases:";
        for (int p : phases) std::cout << ' ' << p;
        std::cout << '\n';
    }
};

int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "usage: fork_search n length [threads] "
                     "[all|prime-passes|prime-forks|two-centers|two-pass-centers]\n";
        return 2;
    }
    int n = std::stoi(argv[1]), length = std::stoi(argv[2]);
    int threads = int(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
    Periods periods = Periods::all;
    for (int i = 3; i < argc; ++i) {
        std::string option = argv[i];
        if (option == "prime-passes") periods = Periods::primePasses;
        else if (option == "prime-forks") periods = Periods::primeForks;
        else if (option == "two-centers") periods = Periods::twoCenters;
        else if (option == "two-pass-centers") periods = Periods::twoPassCenters;
        else if (option == "all") periods = Periods::all;
        else if (option.find_first_not_of("0123456789") == std::string::npos && option.size() <= 3 && !option.empty())
            threads = std::stoi(option);
        else return 2;
    }
    bool two = periods == Periods::twoCenters || periods == Periods::twoPassCenters;
    int maxN = periods == Periods::primePasses || two ? 16 : 12;
    int maxLength = two ? 896 : 512;
    if (n < 1 || n > maxN || length < 1 || length > maxLength || threads < 1 || threads > 128) return 2;
    if (length <= 64) Search<1>(n, length, periods).run(threads);
    else if (length <= 128) Search<2>(n, length, periods).run(threads);
    else if (length <= 192) Search<3>(n, length, periods).run(threads);
    else if (length <= 256) Search<4>(n, length, periods).run(threads);
    else if (length <= 320) Search<5>(n, length, periods).run(threads);
    else if (length <= 384) Search<6>(n, length, periods).run(threads);
    else if (length <= 512) Search<8>(n, length, periods).run(threads);
    else if (length <= 576) Search<9>(n, length, periods).run(threads);
    else if (length <= 704) Search<11>(n, length, periods).run(threads);
    else if (length <= 832) Search<13>(n, length, periods).run(threads);
    else Search<14>(n, length, periods).run(threads);
}
