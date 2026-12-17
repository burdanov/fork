// Every pass chooses one phase from a domain containing at most 96 phases.
// One CUDA warp examines one node of the exact covering search.
// The state packs hole words, low phase masks, the root/pass metadata, high
// phase masks and six bit planes of nonnegative weights on the remaining holes.
typedef unsigned long long Word;
constexpr int WeightBits = 6, Extra = Words + PassCount + 1, WeightBase = Extra + PassCount;
constexpr int StateWords = WeightBase + WeightBits * Words;
struct Domain {
    Word low, high;
    __device__ int size() const { return __popcll(low) + __popcll(high); }
    __device__ int first() const { return low ? __ffsll(low) - 1 : 63 + __ffsll(high); }
    __device__ void pop() {
        if (low)
            low &= low - 1;
        else
            high &= high - 1;
    }
    __device__ bool empty() const { return !(low | high); }
    __device__ bool operator==(Domain b) const { return low == b.low && high == b.high; }
    __device__ Domain operator&(Domain b) const { return {low & b.low, high & b.high}; }
    __device__ Domain without(Domain b) const { return {low & ~b.low, high & ~b.high}; }
};
static __device__ Domain singleton(int a) {
    return {a < 64 ? 1ull << a : 0, a >= 64 ? 1ull << (a - 64) : 0};
}
static __device__ int sum_warp(int x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffff, x);
#else
    for (int k = 16; k; k /= 2)
        x += __shfl_down_sync(0xffffffff, x, k);
    return __shfl_sync(0xffffffff, x, 0);
#endif
}
static __device__ int min_warp(int x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffff, x);
#else
    for (int k = 16; k; k /= 2)
        x = min(x, __shfl_down_sync(0xffffffff, x, k));
    return __shfl_sync(0xffffffff, x, 0);
#endif
}
static __device__ Domain qualifying(const unsigned short *s, int t, int lane, bool wide) {
    unsigned x = __ballot_sync(0xffffffff, s[lane] >= t),
             y = __ballot_sync(0xffffffff, s[32 + lane] >= t);
    unsigned z = wide ? __ballot_sync(0xffffffff, s[64 + lane] >= t) : 0;
    return {(Word(y) << 32) | x, z};
}
// A single reduction returns the score and the first maximizing phase.
// Invert the seven-bit phase index to break ties in favor of lower slots.
static __device__ int ranked(int score, int slot) {
    return (score << 7) + 127 - slot;
}
static __device__ int maximum(int a, int b, int c, Domain v, int lane) {
    int best = max(((v.low >> lane) & 1) ? ranked(a, lane) : 0,
                   ((v.low >> (32 + lane)) & 1) ? ranked(b, 32 + lane) : 0);
    best = max(best, ((v.high >> lane) & 1) ? ranked(c, 64 + lane) : 0);
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffff, best);
#else
    for (int k = 16; k; k /= 2)
        best = max(best, __shfl_down_sync(0xffffffff, best, k));
    return __shfl_sync(0xffffffff, best, 0);
#endif
}
static __device__ void save(const Word *state, Domain chosen, int lane, int *winner, Word *out) {
    int prior = lane == 0 ? atomicCAS(winner, 0, 1) : 1;
    if (__shfl_sync(0xffffffff, prior, 0))
        return;
    if (lane < PassCount) {
        out[Words + lane] = chosen.low;
        out[Extra + lane] = chosen.high;
    }
    if (lane == 0)
        out[Words + PassCount] = state[Words + PassCount];
}
extern "C" __global__ void advance(const Word *input, int count, const Word *columns,
                                   const Domain *supports, Word *output, unsigned *outCount,
                                   int *winner, Word *solution) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, index = blockIdx.x * 4 + warp;
    if (index >= count)
        return;
    const Word *state = input + size_t(index) * StateWords;
    unsigned mask = unsigned(state[Words + PassCount]), root = state[Words + PassCount] >> 32;
#if PackedRoots
    // In a packed state, bits refer to the original holes of this root.
    columns += root * PassCount * Words * 96;
    supports += root * PassCount * Length;
#endif
    Word holes = lane < Words ? state[lane] : 0;
    Domain own = lane < PassCount ? Domain{state[Words + lane], state[Extra + lane]} : Domain{};
    if (!__any_sync(0xffffffff, holes != 0)) {
        save(state, own, lane, winner, solution);
        return;
    }
    if (!mask)
        return;
    __shared__ unsigned short scores[4][PassCount][96];
    __shared__ Domain domains[4][PassCount];
    __shared__ int maxima[4][PassCount];
    __shared__ Word initial[4][WeightBits][Words], up[4][Words], down[4][Words];
    if (lane < PassCount)
        domains[warp][lane] = own;
    Word weights[WeightBits];
    int demand = 0;
#pragma unroll
    for (int bit = 0; bit < WeightBits; ++bit) {
        weights[bit] = lane < Words ? state[WeightBase + bit * Words + lane] & holes : 0;
        demand += __popcll(weights[bit]) << bit;
        if (lane < Words)
            initial[warp][bit][lane] = weights[bit];
    }
    demand = sum_warp(demand);
    __syncwarp();
    int branch = 97, chosenPass = -1;
    const int rounds = PassCount >= 17 ? 32 : 12;
    int step = 1;
    for (int iter = 0;; ++iter) {
        int sum = 0;
        for (int p = 0; p < PassCount; ++p)
            if (mask & (1u << p)) {
                bool wide = p >= PassCount - DynamicPasses;
                unsigned short *sc = scores[warp][p];
                int a = iter ? sc[lane] : 0, b = iter ? sc[lane + 32] : 0,
                    c = iter && wide ? sc[lane + 64] : 0;
#pragma unroll
                for (int w = 0; w < Words; ++w) {
                    const Word *col = columns + (p * Words + w) * 96;
                    Word c0 = col[lane], c1 = col[32 + lane], c2 = wide ? col[64 + lane] : 0;
                    if (iter == 0) {
#pragma unroll
                        for (int bit = 0; bit < WeightBits; ++bit) {
                            Word plane = initial[warp][bit][w];
                            a += __popcll(plane & c0) << bit;
                            b += __popcll(plane & c1) << bit;
                            if (wide)
                                c += __popcll(plane & c2) << bit;
                        }
                    } else {
                        Word u = up[warp][w], d = down[warp][w];
                        a += step * (__popcll(u & c0) - __popcll(d & c0));
                        b += step * (__popcll(u & c1) - __popcll(d & c1));
                        if (wide)
                            c += step * (__popcll(u & c2) - __popcll(d & c2));
                    }
                }
                sc[lane] = a;
                sc[lane + 32] = b;
                if (wide)
                    sc[lane + 64] = c;
                int best = maximum(a, b, c, domains[warp][p], lane);
                if (lane == 0)
                    maxima[warp][p] = best;
                sum += best >> 7;
            }
        // A cover must meet the weighted demand even if each unassigned pass
        // attains its best gain. A phase losing more than the slack cannot occur.
        int slack = sum - demand;
        if (slack < 0)
            return;
        __syncwarp();
        for (int p = 0; p < PassCount; ++p)
            if (mask & (1u << p)) {
                int threshold = (maxima[warp][p] >> 7) - slack;
                Domain dom = domains[warp][p];
                if (threshold > 0)
                    dom = dom & qualifying(scores[warp][p], threshold, lane,
                                           p >= PassCount - DynamicPasses);
                if (lane == 0)
                    domains[warp][p] = dom;
                int size = dom.size();
                if (size < branch) {
                    branch = size;
                    chosenPass = p;
                }
            }
        __syncwarp();
        if (!branch)
            return;
        if (iter == rounds || branch == 1 || __popc(mask) < 7 || (iter == 0 && slack < 2))
            break;
        Word unhit = holes, twice = 0;
        Domain candidate = own;
        for (int p = 0; p < PassCount; ++p)
            if (mask & (1u << p)) {
                // Slack filtering preserves every maximizing phase.
                int a = 127 - (maxima[warp][p] & 127);
                if (lane == p)
                    candidate = singleton(a);
                if (lane < Words) {
                    Word hit = columns[(p * Words + lane) * 96 + a];
                    twice |= hit & (holes & ~unhit);
                    unhit &= ~hit;
                }
            }
        if (!__any_sync(0xffffffff, unhit != 0)) {
            save(state, candidate, lane, winner, solution);
            return;
        }
        // Take a larger step when the capacity surplus is large relative to
        // the number of cells that request a weight change. Ignore requests
        // that would cross the representable range of nonnegative weights.
        int mass = sum_warp(__popcll(unhit) + __popcll(twice));
        int shift = (3 * slack >= 7 * mass) ? 2 : (3 * slack >= 3 * mass) ? 1 : 0;
        step = 1 << shift;
        Word nonzero = 0, saturated = holes;
#pragma unroll
        for (int bit = 0; bit < WeightBits; ++bit)
            if (bit >= shift) {
                nonzero |= weights[bit];
                saturated &= weights[bit];
            }
        unhit &= ~saturated;
        twice &= nonzero;
        Word add = unhit, sub = twice;
#pragma unroll
        for (int bit = 0; bit < WeightBits; ++bit) {
            if (bit < shift)
                continue;
            Word old = weights[bit];
            weights[bit] = old ^ (add | sub);
            add &= old;
            sub &= ~old;
        }
        if (lane < Words) {
            up[warp][lane] = unhit;
            down[warp][lane] = twice;
        }
        demand += step * sum_warp(__popcll(unhit) - __popcll(twice));
        __syncwarp();
    }
    int rare = 0x7fffffff;
    if (branch > 1) {
        for (int x = lane; x < Length; x += 32) {
            if (!((state[x / 64] >> (x % 64)) & 1))
                continue;
            int n = 0;
            for (unsigned m = mask; m && n < branch; m &= m - 1) {
                int p = __ffs(m) - 1;
                n += (domains[warp][p] & supports[p * Length + x]).size();
            }
            if (n < branch)
                rare = min(rare, n * Length + x);
        }
        rare = min_warp(rare);
    }
    if (rare < Length)
        return;
    // Branch either on one pass or on the first pass assigned to cover the
    // chosen hole. Excluding that hole from earlier passes makes children disjoint.
    bool useCell = rare != 0x7fffffff;
    int x = rare % Length, children = branch;
    if (useCell) {
        children = 0;
        for (int p = 0; p < PassCount; ++p)
            if (mask & (1u << p)) {
                Domain avail = domains[warp][p], opt = avail & supports[p * Length + x];
                children += opt.size();
                if (opt == avail)
                    break;
            }
    }
    // A hole has at most two supporting phases per unassigned pass. We
    // choose a hole when that gives fewer children than branching by pass.
    // This bounds scratch space independently of the size of phase domains.
    if (children > 2 * PassCount) {
        if (lane == 0)
            atomicExch(winner, 2);
        return;
    }
    unsigned offset = lane == 0 ? atomicAdd(outCount, children) : 0;
    offset = __shfl_sync(0xffffffff, offset, 0);
    for (int p = 0; p < PassCount; ++p) {
        if (!(mask & (1u << p)) || (!useCell && p != chosenPass))
            continue;
        Domain avail = domains[warp][p], opt = useCell ? (avail & supports[p * Length + x]) : avail;
        for (Domain it = opt; !it.empty(); it.pop()) {
            int a = it.first();
            Word *child = output + size_t(offset++) * StateWords;
            if (lane < Words) {
                child[lane] = holes & ~columns[(p * Words + lane) * 96 + a];
#pragma unroll
                for (int bit = 0; bit < WeightBits; ++bit)
                    child[WeightBase + bit * Words + lane] = weights[bit];
            }
            if (lane < PassCount) {
                Domain next = domains[warp][lane];
                if (lane == p)
                    next = singleton(a);
                else if (useCell && lane < p && (mask & (1u << lane)))
                    next = next.without(supports[lane * Length + x]);
                child[Words + lane] = next.low;
                child[Extra + lane] = next.high;
            }
            if (lane == 0)
                child[Words + PassCount] = (Word(root) << 32) | (mask ^ (1u << p));
        }
        if (useCell && opt == avail)
            break;
    }
}
