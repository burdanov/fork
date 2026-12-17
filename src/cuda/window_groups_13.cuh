// One byte per phase slot. Each nibble denotes a group that may not be
// completely hit by the assigned passes in a first feasible window.
// The host reloads this table once per grouped window, before any launch.
extern "C" {
__device__ unsigned char boundary_table[PassCount][96];
}

static __device__ bool earlier_window(unsigned mask, int lane, Domain own) {
    unsigned local = 0;
    // Inactive passes have already been assigned a single phase. Using
    // an arbitrary member of an active domain would be unsound.
    if (lane < PassCount && !(mask & (1u << lane)) && own.size() == 1)
        local = boundary_table[lane][own.first()];
#if __CUDA_ARCH__ >= 800
    unsigned hits = __reduce_or_sync(0xffffffff, local);
#else
    unsigned hits = local;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        hits |= __shfl_xor_sync(0xffffffff, hits, d);
#endif
    return (hits & 15u) == 15u || (hits & 240u) == 240u;
}
