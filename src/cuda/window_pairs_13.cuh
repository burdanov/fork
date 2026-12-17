// Optional final check after the weighted bound. If exactly two early
// passes still have multiple choices, each lane is one slot of the first
// pass and each bit of its word is a slot of the second.
static __device__ unsigned pair_union(unsigned x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_or_sync(0xffffffff, x);
#else
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        x |= __shfl_xor_sync(0xffffffff, x, d);
    return x;
#endif
}

static __device__ bool filter_pair(int lane, Domain &own, Domain *domains,
                                   const unsigned short (*scores)[96], const int *maxima,
                                   int slack, int &branch) {
    const bool early = (EarlyLanes >> lane) & 1u;
    unsigned pair = __ballot_sync(0xffffffff, early && own.size() > 1);
    if (__popc(pair) != 2)
        return false;
    int x = __ffs(pair)-1, y = 31-__clz(pair);
    unsigned xs = __shfl_sync(0xffffffff, unsigned(own.low), x);
    unsigned ys = __shfl_sync(0xffffffff, unsigned(own.low), y);
    const unsigned slot = 1u << lane;
    unsigned fixed = 0;
#if AllRight
    if (!early)
        fixed = right_forced(lane, own);
#endif
    if (early && !(pair & slot)) {
#pragma unroll
        for (int bit = 0; bit < 8; ++bit)
            if (selector_table[bit * PassCount + lane] & unsigned(own.low))
                fixed |= 1u << bit;
    }
    fixed = pair_union(fixed);
    const unsigned left = selector_table[8 * PassCount];
    const unsigned reject = selector_table[8 * PassCount + 1];
    unsigned fullLeft = ~0u, badChain = 0;
#pragma unroll
    for (int bit = 7; bit >= 0; --bit) {
        const unsigned one = 1u << bit;
        bool covered = (fixed & one) || (selector_table[bit * PassCount + x] & slot);
        unsigned hit = covered ? ~0u : selector_table[bit * PassCount + y];
        if (left & one)
            fullLeft &= hit;
        else if (reject & one)
            badChain |= ~hit;
        else
            badChain &= hit;
    }
    unsigned row = (slot & xs) ? ys & ~(fullLeft | badChain) : 0u;

#if PairScores
    // The pair can lose at most the slack of the final weighted iteration.
    // Read the same score planes as its maxima, including the two-weight
    // sum on round 24. Thresholds differ between lanes. A higher unequal
    // bit overrides comparison of all lower bits, with ties admitted.
    static_assert(4 * 63 * Words * 64 < 65536, "pair sum needs more than 16 bits");
    int required = (maxima[x] >> 7) + (maxima[y] >> 7) - slack;
    if (required > 0) {
        unsigned threshold = unsigned(max(0, required - int(scores[x][lane])));
        unsigned value = scores[y][lane];
        unsigned enough = ~0u;
#pragma unroll
        for (int bit = 0; bit < 16; ++bit) {
            unsigned one = 1u << bit;
            unsigned plane = __ballot_sync(0xffffffff, value & one);
            enough = (threshold & one) ? (enough & plane) : (enough | plane);
        }
        row &= enough;
    }
#endif
    unsigned keepX = __ballot_sync(0xffffffff, row != 0);
    if (!keepX)
        return true;
    unsigned keepY = pair_union(row);
    if (pair & slot) {
        own.low = lane == x ? keepX : keepY;
        domains[lane] = own;
    }
    if (__popc(keepX) == 1 || __popc(keepY) == 1)
        branch = 1;
    __syncwarp();
    return false;
}
