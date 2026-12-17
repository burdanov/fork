// Each early pass has at most 32 phases. For the other six passes use
// optimistic per-cell coverage, then test all slots of this pass in parallel.
extern "C" {
__device__ unsigned selector_table[8 * PassCount + 2];
}

static __device__ bool skip_window(int lane, Domain &own) {
    const unsigned left = selector_table[8 * PassCount];
    const unsigned reject = selector_table[8 * PassCount + 1];
    const bool early = (EarlyLanes >> lane) & 1u;
    unsigned local = 0;
    unsigned support[8];
    if (early) {
        const unsigned choices = unsigned(own.low);
#pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
            support[bit] = selector_table[bit * PassCount + lane];
            bool hit = (reject & (1u << bit)) ? (choices & support[bit]) != 0
                                              : (choices & ~support[bit]) == 0;
            // Each three-bit counter holds at most seven contributions.
            if (hit) local |= 1u << (3*bit);
        }
    }
#if __CUDA_ARCH__ >= 800
    unsigned total = __reduce_add_sync(0xffffffff, local);
#else
    unsigned total = local;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        total += __shfl_xor_sync(0xffffffff, total, d);
#endif
    if (early) {
        unsigned others = total - local;
        unsigned fullLeft = ~0u, badChain = 0;
        // Walk from high to low bits. Each miss replaces the decision for
        // the suffix. The lowest missing chain bit therefore wins.
#pragma unroll
        for (int bit = 7; bit >= 0; --bit) {
            unsigned hit = ((others >> (3*bit)) & 7u) ? ~0u : support[bit];
            if (left & (1u << bit))
                fullLeft &= hit;
            else if (reject & (1u << bit))
                badChain |= ~hit;
            else
                badChain &= hit;
        }
        own.low &= ~(fullLeft | badChain);
    }
    return __any_sync(0xffffffff, early && own.empty());
}
