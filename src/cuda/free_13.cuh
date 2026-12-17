// Main weighted bound for one packed M(13) root, inside advance().
// The caller supplies three words of holes and up to 21 active passes.
    static_assert(Words == 3 && PassCount <= 21 && WeightBits == 6);
    static_assert(2 * 63 * Words * 64 < 65536, "scores must fit in unsigned short");
    int branch = 97, chosenPass = -1;
    const int rounds = 24;
    int step = 1, lastSlack = 0;
    int prevDemand = 0;
    for (int iter = 0;; ++iter) {
        int sum = 0;
        for (int p = 0; p < PassCount; ++p)
            if (mask & (1u << p)) {
                Domain active = domains[warp][p];
                bool wide = p >= PassCount - DynamicPasses && active.high;
                bool mid = (active.low >> 32) != 0;
                unsigned short *sc = scores[warp][p];
                int a = iter ? sc[lane] : 0, b = iter ? sc[lane + 32] : 0,
                    c = iter && wide ? sc[lane + 64] : 0;
                int pa = a, pb = b, pc = c;
#pragma unroll
                for (int w = 0; w < Words; ++w) {
                    const Word *col = columns + (p * Words + w) * 96;
                    Word c0 = col[lane], c1 = mid ? col[32 + lane] : 0, c2 = wide ? col[64 + lane] : 0;
                    if (iter == 0) {
#pragma unroll
                        for (int bit = 0; bit < WeightBits; ++bit) {
                            Word plane = initial[warp][bit][w];
                            a += __popcll(plane & c0) << bit;
                            if (mid) b += __popcll(plane & c1) << bit;
                            if (wide)
                                c += __popcll(plane & c2) << bit;
                        }
                    } else {
                        Word u = up[warp][w], d = down[warp][w];
                        a += step * (__popcll(u & c0) - __popcll(d & c0));
                        if (mid) b += step * (__popcll(u & c1) - __popcll(d & c1));
                        if (wide)
                            c += step * (__popcll(u & c2) - __popcll(d & c2));
                    }
                }
                // The final bound uses w[t] + w[t-1]. Compute each phase's
                // sum BEFORE the max. No new scores are needed afterwards.
                if (iter == rounds) {
                    a += pa;
                    b += pb;
                    c += pc;
                }
                sc[lane] = a;
                sc[lane + 32] = b;
                if (wide)
                    sc[lane + 64] = c;
                int best = maximum(a, b, c, active, lane);
                if (lane == 0)
                    maxima[warp][p] = best;
                sum += best >> 7;
            }
        // A cover must meet the weighted demand even if each unassigned pass
        // attains its best gain. A phase losing more than the slack cannot occur.
        int slack = sum - demand - (iter == rounds ? prevDemand : 0);
        lastSlack = slack;
        if (slack < 0)
            return;
        __syncwarp();
        for (int p = 0; p < PassCount; ++p)
            if (mask & (1u << p)) {
                int threshold = (maxima[warp][p] >> 7) - slack;
                Domain dom = domains[warp][p];
                if (threshold > 0)
                    dom = dom & qualifying(scores[warp][p], threshold, lane,
                                           p >= PassCount - DynamicPasses && dom.high);
                if (lane == p)
                    own = dom;
            }
        // Every reader must finish before the owning lane publishes its domain.
        __syncwarp();
        int key = 0x7fffffff;
        bool activeLane = lane < PassCount && (mask & (1u << lane));
        if (activeLane) {
            domains[warp][lane] = own;
            key = own.size() * 32 + lane;
        }
        key = min_warp(key);
        branch = key >> 5;
        chosenPass = key & 31;
        __syncwarp();
        if (!branch)
            return;
        if (iter == rounds || branch == 1 || __popc(mask) < 7 || (iter == 0 && slack < 2))
            break;

        // Merge disjoint groups of passes. A bit is repeated if either
        // group already repeated it, or if both groups hit it.
        Word unhit = holes, twice = 0;
        Domain candidate = own;
        int slot = activeLane ? 127 - (maxima[warp][lane] & 127) : 0;
        if (activeLane)
            candidate = singleton(slot);
#pragma unroll
        for (int w = 0; w < Words; ++w) {
            Word seen = activeLane ? columns[(lane * Words + w) * 96 + slot] : 0, many = 0;
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                Word x = __shfl_xor_sync(0xffffffff, seen, j);
                many |= __shfl_xor_sync(0xffffffff, many, j) | (seen & x);
                seen |= x;
            }
            if (lane == w) {
                unhit &= ~seen;
                twice = many & holes;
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
        prevDemand = demand;
        demand += step * sum_warp(__popcll(unhit) - __popcll(twice));
        __syncwarp();
    }

    // Ordering only. If every pass is too wide, keep the minimum size
    // and let the existing rare-cell branch enforce the frontier bound.
    if (branch > 1) {
        int rank = 0x7fffffff;
        if (lane < PassCount && (mask & (1u << lane))) {
            int n = own.size();
            int score = maxima[warp][lane] >> 7;
            if (n <= 2 * PassCount)
                rank = (32768 + 3 * n - score) * 32 + lane;
        }
        rank = min_warp(rank);
        if (rank != 0x7fffffff) {
            chosenPass = rank & 31;
            branch = domains[warp][chosenPass].size();
        }
    }

    // Children inherit w[t]. On the last round, forced.cuh counts
    // overlaps with w[t] only, a lower bound for w[t] + w[t-1].
