// The host supplies Words, PassCount and Length for this decision problem.
// A state contains its uncovered cells, a 64-bit phase domain per pass, and
// one word packing the root index and unassigned-pass mask, and four bit planes
// of nonnegative cell weights inherited from the parent search node.
// One warp handles the complete set of feasible phases for one search node.
typedef unsigned long long Word;
enum {
    WeightBits = 4,
    MetadataWords = Words + PassCount + 1,
    StateWords = MetadataWords + WeightBits * Words,
    BlockSize = 128,
    WarpsPerBlock = BlockSize / 32
};
// Narrow passes share a table. Wide passes can have different phase lists per root.
static __device__ int table_index(int pass, unsigned root) {
    return pass < PassCount - DynamicPasses ? pass : pass + root * DynamicPasses;
}
static __device__ int min_warp(int x) {
    for (int d = 16; d; d /= 2)
        x = min(x, __shfl_down_sync(0xffffffff, x, d));
    return __shfl_sync(0xffffffff, x, 0);
}
static __device__ void record_solution(int lane, Word value, int *winner, Word *winning_state) {
    int prior = lane == 0 ? atomicCAS(winner, 0, 1) : 1;
    if (__shfl_sync(0xffffffff, prior, 0) == 0 && lane < MetadataWords)
        winning_state[lane] = value;
}
extern "C" __global__ void advance(const Word *input, int count, const Word *columns,
                                   const Word *supports, Word *output, unsigned *out_count,
                                   int *winner, Word *winning_state) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int index = blockIdx.x * WarpsPerBlock + warp;
    if (index >= count)
        return;
    const Word *state = input + index * StateWords;
    unsigned mask = unsigned(state[Words + PassCount]);
    const unsigned root = state[Words + PassCount] >> 32;
    __shared__ unsigned short score[WarpsPerBlock][PassCount][64];
    __shared__ Word domains[WarpsPerBlock][PassCount];
    __shared__ int maxGain[WarpsPerBlock][PassCount];
    int need = lane < Words ? __popcll(state[lane]) : 0;
    for (int d = 16; d; d /= 2)
        need += __shfl_down_sync(0xffffffff, need, d);
    need = __shfl_sync(0xffffffff, need, 0);
    if (!need) {
        record_solution(lane, lane < MetadataWords ? state[lane] : 0, winner, winning_state);
        return;
    }
    if (!mask)
        return;
    if ((mask & (mask - 1)) == 0) {
        int p = __ffs(mask) - 1;
        Word h = lane < Words ? state[lane] : 0;
        int first = min_warp(h ? 64 * lane + __ffsll(h) - 1 : Length);
        Word choices = state[Words + p] & supports[table_index(p, root) * Length + first];
        for (Word options = choices; options; options &= options - 1) {
            int a = __ffsll(options) - 1;
            Word hit = lane < Words ? columns[(table_index(p, root) * Words + lane) * 64 + a] : 0;
            if (__all_sync(0xffffffff, (h & ~hit) == 0)) {
                Word value = lane == Words + p ? 1ull << a : lane < MetadataWords ? state[lane] : 0;
                record_solution(lane, value, winner, winning_state);
                break;
            }
        }
        return;
    }

    Word weights[WeightBits];
    const Word currentHoles = lane < Words ? state[lane] : 0;
    int demand = 0;
#pragma unroll
    for (int bit = 0; bit < WeightBits; ++bit) {
        weights[bit] =
            lane < Words ? (state[MetadataWords + bit * Words + lane] & currentHoles) : 0;
        demand += __popcll(weights[bit]) << bit;
    }
    for (int k = 16; k; k /= 2)
        demand += __shfl_down_sync(0xffffffff, demand, k);
    demand = __shfl_sync(0xffffffff, demand, 0);
    int sum = 0;
    for (int p = 0; p < PassCount; ++p) {
        Word allowed = state[Words + p];
        if (!(mask & (1u << p))) {
            if (lane == 0)
                domains[warp][p] = allowed;
            continue;
        }
        int a = 0, b = 0;
#pragma unroll
        for (int w = 0; w < Words; ++w) {
            Word h = state[w];
            const Word *col = columns + (table_index(p, root) * Words + w) * 64;
            Word c0 = col[lane], c1 = col[lane + 32];
#pragma unroll
            for (int bit = 0; bit < WeightBits; ++bit) {
                Word plane = state[MetadataWords + bit * Words + w] & h;
                a += __popcll(plane & c0) << bit;
                b += __popcll(plane & c1) << bit;
            }
        }
        score[warp][p][lane] = a;
        score[warp][p][lane + 32] = b;
        int best = max(((allowed >> lane) & 1) ? a : 0, ((allowed >> (lane + 32)) & 1) ? b : 0);
        for (int d = 16; d; d /= 2)
            best = max(best, __shfl_down_sync(0xffffffff, best, d));
        if (lane == 0) {
            maxGain[warp][p] = best;
            sum += best;
        }
    }
    int slack = __shfl_sync(0xffffffff, sum, 0) - demand;
    if (slack < 0)
        return;
    __syncwarp();
    int chosen_pass = -1, branching = 65;
    for (int p = 0; p < PassCount; ++p)
        if (mask & (1u << p)) {
            int threshold = maxGain[warp][p] - slack;
            Word allowed = state[Words + p];
            if (threshold > 0) {
                unsigned lo = __ballot_sync(0xffffffff, score[warp][p][lane] >= threshold);
                unsigned hi = __ballot_sync(0xffffffff, score[warp][p][lane + 32] >= threshold);
                allowed &= (Word(hi) << 32) | lo;
            }
            if (lane == 0)
                domains[warp][p] = allowed;
            int size = __popcll(allowed);
            if (size < branching) {
                branching = size;
                chosen_pass = p;
            }
        }
    __syncwarp();
    if (branching == 0)
        return;
    // Every nonnegative weighting of the holes gives another necessary bound:
    // total demand <= sum of the best weighted contribution of each pass.
    if (__popc(mask) >= 7 && slack >= 2 && branching >= 2) {
        constexpr int rounds = PassCount >= 17 ? 32 : 12;
        __shared__ Word up[WarpsPerBlock][Words], down[WarpsPerBlock][Words];
        for (int iter = 0; iter < rounds && branching >= 2; ++iter) {
            Word h = lane < Words ? state[lane] : 0, uncovered = h, twice = 0;
            Word candidate = lane < MetadataWords ? state[lane] : 0;
            for (int p = 0; p < PassCount; ++p)
                if (mask & (1u << p)) {
                    int target = maxGain[warp][p];
                    unsigned lo = __ballot_sync(0xffffffff, score[warp][p][lane] == target);
                    unsigned hi = __ballot_sync(0xffffffff, score[warp][p][lane + 32] == target);
                    Word opt = ((Word(hi) << 32) | lo) & domains[warp][p];
                    int best_phase = __ffsll(opt) - 1;
                    if (lane == Words + p)
                        candidate = 1ull << best_phase;
                    if (lane < Words) {
                        Word hit = columns[(table_index(p, root) * Words + lane) * 64 + best_phase];
                        twice |= hit & (h & ~uncovered);
                        uncovered &= ~hit;
                    }
                }
            if (__all_sync(0xffffffff, uncovered == 0)) {
                record_solution(lane, candidate, winner, winning_state);
                return;
            }
            // Add one on cells missed by all maximizing phases, subtract one where
            // two or more overlap, then project onto [0, 15]. Each resulting
            // weighting gives a valid bound, independent of convergence.
            Word positive = 0;
            for (int bit = 0; bit < WeightBits; ++bit)
                positive |= weights[bit];
            Word saturated = currentHoles;
#pragma unroll
            for (int bit = 0; bit < WeightBits; ++bit)
                saturated &= weights[bit];
            uncovered &= ~saturated;
            twice &= positive;
            Word add = uncovered, subtract = twice;
#pragma unroll
            for (int bit = 0; bit < WeightBits; ++bit) {
                Word old = weights[bit];
                weights[bit] = old ^ (add | subtract);
                add &= old;
                subtract &= ~old;
            }
            if (lane < Words) {
                up[warp][lane] = uncovered;
                down[warp][lane] = twice;
            }
            int delta = __popcll(uncovered) - __popcll(twice);
            for (int d = 16; d; d /= 2)
                delta += __shfl_down_sync(0xffffffff, delta, d);
            demand += __shfl_sync(0xffffffff, delta, 0);
            __syncwarp();
            sum = 0;
            for (int p = 0; p < PassCount; ++p)
                if (mask & (1u << p)) {
                    int a = score[warp][p][lane], b = score[warp][p][lane + 32];
#pragma unroll
                    for (int w = 0; w < Words; ++w) {
                        const Word *col = columns + (table_index(p, root) * Words + w) * 64;
                        Word c0 = col[lane], c1 = col[lane + 32];
                        a += __popcll(c0 & up[warp][w]) - __popcll(c0 & down[warp][w]);
                        b += __popcll(c1 & up[warp][w]) - __popcll(c1 & down[warp][w]);
                    }
                    score[warp][p][lane] = a;
                    score[warp][p][lane + 32] = b;
                    Word allowed = domains[warp][p];
                    int best = max(((allowed >> lane) & 1) ? a : 0,
                                   ((allowed >> (lane + 32)) & 1) ? b : 0);
                    for (int d = 16; d; d /= 2)
                        best = max(best, __shfl_down_sync(0xffffffff, best, d));
                    if (lane == 0) {
                        maxGain[warp][p] = best;
                        sum += best;
                    }
                }
            int room = __shfl_sync(0xffffffff, sum, 0) - demand;
            if (room < 0)
                return;
            __syncwarp();
            for (int p = 0; p < PassCount; ++p)
                if (mask & (1u << p)) {
                    int threshold = maxGain[warp][p] - room;
                    Word allowed = domains[warp][p];
                    if (threshold > 0) {
                        unsigned lo = __ballot_sync(0xffffffff, score[warp][p][lane] >= threshold);
                        unsigned hi =
                            __ballot_sync(0xffffffff, score[warp][p][lane + 32] >= threshold);
                        allowed &= (Word(hi) << 32) | lo;
                    }
                    if (lane == 0)
                        domains[warp][p] = allowed;
                    int size = __popcll(allowed);
                    if (size < branching) {
                        branching = size;
                        chosen_pass = p;
                    }
                }
            __syncwarp();
        }
    }
    int rare = 0x7fffffff;
    if (branching > 1) {
        for (int x = lane; x < Length; x += 32) {
            if (!((state[x >> 6] >> (x & 63)) & 1))
                continue;
            int ways = 0;
            for (unsigned m = mask; m && ways < branching; m &= m - 1) {
                int p = __ffs(m) - 1;
                ways += __popcll(domains[warp][p] & supports[table_index(p, root) * Length + x]);
            }
            if (ways < branching)
                rare = min(rare, ways * Length + x);
        }
        rare = min_warp(rare);
    }
    if (rare < Length)
        return;
    bool use_cell = rare != 0x7fffffff;
    int x = rare % Length;
    int childCount = branching;
    if (use_cell) {
        childCount = 0;
        for (int p = 0; p < PassCount; ++p)
            if (mask & (1u << p)) {
                Word opt = domains[warp][p] & supports[table_index(p, root) * Length + x];
                childCount += __popcll(opt);
                if (opt == domains[warp][p])
                    break;
            }
    }
    unsigned offset = lane == 0 ? atomicAdd(out_count, childCount) : 0;
    offset = __shfl_sync(0xffffffff, offset, 0);
    for (int p = 0; p < PassCount; ++p) {
        if (!(mask & (1u << p)) || (!use_cell && p != chosen_pass))
            continue;
        Word available = domains[warp][p];
        Word options = use_cell ? available & supports[table_index(p, root) * Length + x] : available;
        for (Word t = options; t; t &= t - 1) {
            int a = __ffsll(t) - 1;
            Word *child = output + size_t(offset++) * StateWords;
            if (lane < Words)
                child[lane] = state[lane] & ~columns[(table_index(p, root) * Words + lane) * 64 + a];
            else if (lane < Words + PassCount) {
                int j = lane - Words;
                Word next = domains[warp][j];
                if (j == p)
                    next = 1ull << a;
                else if (use_cell && j < p && (mask & (1u << j)))
                    next &= ~supports[table_index(j, root) * Length + x];
                child[lane] = next;
            } else if (lane == Words + PassCount)
                child[lane] = (Word(root) << 32) | (mask ^ (1u << p));
            if (lane < Words) {
#pragma unroll
                for (int bit = 0; bit < WeightBits; ++bit)
                    child[MetadataWords + bit * Words + lane] = weights[bit];
            }
        }
        if (use_cell && options == available)
            break;
    }
}
