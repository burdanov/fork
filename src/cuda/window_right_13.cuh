// The first plane holds slots 0..31, then the two selector masks, then
// the planes for slots 32..63 and 64..95. Only B cells use the extra slots.
extern "C" {
__device__ unsigned selector_table[24 * PassCount + 2];
}

static __device__ Domain right_support(int lane, int bit) {
    int index = bit * PassCount + lane;
    return {Word(selector_table[index]) |
            (Word(selector_table[8 * PassCount + 2 + index]) << 32),
            selector_table[16 * PassCount + 2 + index]};
}

static __device__ unsigned right_forced(int lane, Domain own) {
    // At most two phases can hit any individual cell. The projection of
    // negative bits across a dominance replacement can only remove hits.
    unsigned forced = 0;
    if (lane < PassCount && own.size() <= 2) {
#pragma unroll
        for (int bit = 0; bit < 8; ++bit)
            if (own.without(right_support(lane, bit)).empty())
                forced |= 1u << bit;
    }
    return forced;
}

static __device__ bool skip_window(int lane, Domain &own) {
    const unsigned left = selector_table[8 * PassCount];
    const unsigned reject = selector_table[8 * PassCount + 1];
    const bool early = (EarlyLanes >> lane) & 1u;
    unsigned local = 0;
    if (early) {
#pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
            unsigned hit = selector_table[bit * PassCount + lane];
            if ((reject & (1u << bit)) && (unsigned(own.low) & hit))
                local |= 1u << (4*bit);
        }
    }
    // A uses at most nine periods. Four bits suffice per possible-hit
    // count. A forced L or B hit applies to every slot, even its own.
    unsigned total = local;
    unsigned forced = right_forced(lane, own) & ~reject;
#if __CUDA_ARCH__ >= 800
    total = __reduce_add_sync(0xffffffff, local);
    forced = __reduce_or_sync(0xffffffff, forced);
#else
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        total += __shfl_xor_sync(0xffffffff, total, d);
        forced |= __shfl_xor_sync(0xffffffff, forced, d);
    }
#endif
    if ((forced & left) == left)
        return true;
    if (early) {
        unsigned others = total - local, fullLeft = ~0u, badChain = 0;
#pragma unroll
        for (int bit = 7; bit >= 0; --bit) {
            unsigned one = 1u << bit;
            bool hit = (forced & one) || ((others >> (4*bit)) & 15u);
            unsigned mask = hit ? ~0u : selector_table[bit * PassCount + lane];
            if (left & one)
                fullLeft &= mask;
            else if (reject & one)
                badChain |= ~mask;
            else
                badChain &= mask;
        }
        own.low &= ~(fullLeft | badChain);
    } else if (lane < PassCount) {
        // This lane cannot affect L or A. It fails precisely if it covers
        // every still-missing B before the first A with no possible hit.
        unsigned absent = 0;
#pragma unroll
        for (int bit = 0; bit < 8; ++bit)
            if (((total >> (4*bit)) & 15u) == 0)
                absent |= 1u << bit;
        absent &= reject;
        if (absent) {
            unsigned need = ((absent & -absent)-1u) & ~(forced | reject);
            Domain bad = own;
            for (; need && !bad.empty(); need &= need-1)
                bad = bad & right_support(lane, __ffs(need)-1);
            own = own.without(bad);
        }
    }
    return __any_sync(0xffffffff, lane < PassCount && own.empty());
}
