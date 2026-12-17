// Included in advance() for k=15, after the last weighted capacity test.
// Each forced pass must use its sole surviving column. If two of them
// hit the same remaining cell, its weight is counted at least once too
// often in the sum of their capacities. Counting each such cell just
// once gives a lower bound on the loss from overlap.
if (branch == 1) {
    unsigned forced = __ballot_sync(0xffffffff,
        lane < PassCount && ((mask >> lane) & 1u) && domains[warp][lane].size() == 1);
    Word rest = holes, repeated = 0;
    if (lane < Words) {
        for (unsigned m = forced; m; m &= m - 1) {
            int p = __ffs(m) - 1;
            int a = domains[warp][p].first();
            Word hit = columns[(p * Words + lane) * 96 + a];
            repeated |= hit & holes & ~rest;
            rest &= ~hit;
        }
    }
    int overlap = 0;
#pragma unroll
    for (int bit = 0; bit < WeightBits; ++bit)
        overlap += __popcll(weights[bit] & repeated) << bit;
    if (sum_warp(overlap) > lastSlack)
        return;

    unsigned place = lane == 0 ? atomicAdd(outCount, 1) : 0;
    place = __shfl_sync(0xffffffff, place, 0);
    Word *child = output + size_t(place) * StateWords;
    if (lane < Words) {
        child[lane] = rest;
#pragma unroll
        for (int bit = 0; bit < WeightBits; ++bit)
            child[WeightBase + bit * Words + lane] = weights[bit];
    }
    if (lane < PassCount) {
        Domain next = domains[warp][lane];
        child[Words + lane] = next.low;
        child[Extra + lane] = next.high;
    }
    if (lane == 0)
        child[Words + PassCount] = (Word(root) << 32) | (mask ^ forced);
    return;
}
