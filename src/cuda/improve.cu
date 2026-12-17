// Each warp repairs an independent candidate. Lane j controls one mutable pass.
// A move aligning either tooth with the chosen hole has exactly three possible
// new residues across its two options. The cost of losing each old tooth
// is maintained incrementally.
// The low byte of a cell stores the number of hits. The high byte stores
// how often it has been left uncovered, saturating at 255.
constexpr unsigned All = 0xffffffffu;
constexpr int WordsPerWarp = (Length + 31) / 32;

__device__ unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

__device__ int period(int j) {
    return 6 * (j / 2 + 1) + (j & 1 ? 1 : -1);
}

__device__ int wrap(int x, int p) {
    return x < 0 ? x + p : x >= p ? x - p : x;
}

struct Prices {
    int bias, shift;
    __device__ int operator()(int cell) const { return 16 + bias * (cell >> shift); }
};

__device__ int score(const unsigned short *cells, int length, int r, int p, Prices price) {
    int sum = 0;
    for (int x = r; x < length; x += p) {
        int cell = cells[x];
        if ((cell & 255) == 0) sum += price(cell);
    }
    return sum;
}

__device__ void update(unsigned short *cells, unsigned *holes, int length, int r, int p,
                       int delta, int lane, unsigned char *owners, int *loss, int id, Prices price) {
    for (int x = r + lane * p; x < length; x += 32 * p) {
        int old = cells[x];
        // XOR identifies the sole owner when exactly one tooth hits this cell.
        // Changes to hole age occur at count zero, so only transitions into or
        // out of count one affect a tooth's cached loss.
        int owner = owners[x];
        int weight = price(old);
        if ((old & 255) == 1) atomicAdd(loss + owner, -weight);
        owner ^= id;
        owners[x] = owner;
        cells[x] = old + delta;
        if (((old + delta) & 255) == 1) atomicAdd(loss + owner, weight);
        if ((old & 255) == 0) atomicAnd(holes + x / 32, ~(1u << (x % 32)));
        if (((old + delta) & 255) == 0) atomicOr(holes + x / 32, 1u << (x % 32));
    }
}

extern "C" __global__ void advance(const unsigned char *initial, int *out, int length, int steps,
                                   unsigned salt, int mode) {
    const bool explore = mode == 1;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    // Each row contains one byte per phase followed by a signed 16-bit shift.
    const unsigned char *input = initial + row * (PassCount + 2);
    int shift = int(input[PassCount]) + 256 * int(input[PassCount + 1]);
    if (shift >= 32768) shift -= 65536;
    __shared__ int start[PassCount];
    for (int i = lane; i < PassCount; i += 32) {
        int q = period(i), value = (int(input[i]) - shift) % q;
        start[i] = value < 0 ? value + q : value;
    }
    unsigned seed = mix(salt + row);
    Prices price{int(seed % 4), explore ? 10 : 11};
    // Allocate just the active window so that short walks use less shared memory.
    extern __shared__ unsigned short cells[];
    __shared__ unsigned holes[WordsPerWarp];
    // Tooth IDs are in [0, 2 * PassCount). Store their XOR per cell.
    unsigned char *owners = reinterpret_cast<unsigned char *>(cells + length);
    __shared__ int loss[2 * PassCount], open[32], found;
    for (int i = lane; i < 2 * PassCount; i += 32) loss[i] = 0;
    __syncwarp();
    // Break out of recurring families by changing some early phases too.
    // Moving by one gap preserves one tooth. Other mutations replace both.
    if (explore) {
        unsigned rate = row % 11 == 0 ? 0 : mix(seed ^ 3391u) % 16;
        for (int i = lane; i < PassCount; i += 32) {
            unsigned bits = mix(seed + 118811u * (i + 8));
            int q = period(i);
            if (row % 8 == 1 && i >= PassCount / 2) {
                start[i] = mix(bits) % q;
            } else if (i >= 2 && (bits & 63) < rate) {
                int gap = 2 * (i / 2 + 1);
                if ((bits & 128) && i >= 7)
                    start[i] = wrap(start[i] + ((bits & 64) ? -gap : gap), q);
                else
                    start[i] = mix(bits) % q;
            }
        }
        __syncwarp();
    }
    unsigned noise = explore ? mix(seed + 331) % 12 : 0;
    int first = explore ? (PassCount > 36 ? PassCount - 32 : 4)
                        : (PassCount > 38 ? PassCount - 32 : 6);
    // For large k let a few earlier passes trade places with higher-period
    // passes so successive walks can change the relative phase of the prefix.
    int tail = first + lane;
    bool swapPass = lane >= (explore ? 2 : 6) && lane < first && (mix(seed ^ lane) & 7) == 0;
    int j = swapPass ? lane : tail;
    bool active = j < PassCount;
    int p = period(j), gap = 2 * (j / 2 + 1);
    int phase = active ? start[j] : 0;
    // ceil(2^32 / p) gives exact quotients via multiply-high here because
    // all cell indices x satisfy x * p < 2^32.
    unsigned inv = 0xffffffffu / p + 1;
    int id = 2 * j;
    int best = phase, minimum = length + 1;
    int last = -1, prev = -1, lastStep = -100, prevStep = -100;
    for (int block = 0; block < length; block += 32) {
        int x = block + lane, count = 0, owner = 0;
        if (x < length) {
            #pragma unroll 1
            for (int i = 0; i < PassCount; ++i) {
                int q = period(i), a = start[i], d = 2 * (i / 2 + 1);
                int r = x % q;
                bool second = r == wrap(a + d, q);
                if (r == a || second) {
                    count++;
                    owner ^= 2 * i + second;
                }
            }
            cells[x] = count;
            owners[x] = owner;
            if (count == 1) atomicAdd(loss + owner, 16);
        }
        unsigned word = __ballot_sync(All, x < length && count == 0);
        if (!lane) holes[block / 32] = word;
    }
    __syncwarp();
    for (int step = 0; step <= steps; ++step) {
        unsigned key = mix(seed + step * 0x9e3779b9u);
        int selected = -1, count = 0;
        unsigned rank = 0;
        if (!lane) found = 0;
        __syncwarp();
        for (int w = lane; w < (length + 31) / 32; w += 32) {
            unsigned bits = holes[w];
            count += __popc(bits);
            for (; bits; bits &= bits - 1) {
                int x = 32 * w + __ffs(bits) - 1;
                int age = cells[x] >> 8;
                if (age < 255 && (step & 3) == 0) cells[x] += 256;
                int at = atomicAdd(&found, 1);
                if (at < 32) open[at] = x + price(cells[x]) * 65536;
                unsigned value = mix(key ^ (x * 0x85ebca6bu));
                if (key & 1) value = (value & 0x00ffffff) | (unsigned(age) << 24);
                if (selected == -1 || value > rank) {
                    rank = value;
                    selected = x;
                }
            }
        }
        count = __reduce_add_sync(All, count);
        if (count < minimum) {
            best = phase;
            minimum = count;
        }
        if (!count || step == steps) break;
        unsigned highest = __reduce_max_sync(All, rank);
        int leader = __ffs(__ballot_sync(All, selected >= 0 && rank == highest)) - 1;
        int target = __shfl_sync(All, selected, leader);
        __syncwarp();
        int a = target - __umulhi(inv, unsigned(target)) * p;
        int b = wrap(a - gap, p);
        int c = wrap(a + gap, p);
        int right = wrap(phase + gap, p);
        int option = 0x7fffffff;
        if (active) {
            // The chosen cell is uncovered, so residue a is always new.
            // If the other tooth stays put, cancel its loss exactly once.
            int leftLoss = loss[id];
            int rightLoss = loss[id ^ 1];
            // Almost all late moves see only a few holes. Sum each hole's
            // weight for the three possible residues, with a dense fallback.
            int ga = 0, gb = 0, gc = 0;
            if (count <= 32) {
                for (int i = 0; i < count; ++i) {
                    int packed = open[i], x = packed & 65535, v = packed >> 16;
                    int residue = x - __umulhi(inv, unsigned(x)) * p;
                    ga += residue == a ? v : 0;
                    gb += residue == b ? v : 0;
                    gc += residue == c ? v : 0;
                }
            } else {
                ga = score(cells, length, a, p, price);
                gb = score(cells, length, b, p, price);
                gc = score(cells, length, c, p, price);
            }
            int common = leftLoss + rightLoss - ga;
            // Short-term memory discourages undoing either of the last two moves.
            int tenure = explore ? 4 + seed % 35 : 6 + seed % 19;
            #pragma unroll
            for (int tooth = 0; tooth < 2; ++tooth) {
                int newPhase = tooth ? b : a;
                int r = tooth ? b : c;
                int cost = common - (r == phase ? leftLoss : r == right ? rightLoss :
                                     (tooth ? gb : gc));
                unsigned tie = mix(key + (2 * lane + tooth) * 0xc2b2ae35u) & 255;
                if ((key >> 24) < noise) cost += int(mix(key ^ lane) % 69) - 34;
                // Low 6 bits identify the lane and tooth. The next 8 break ties.
                int value = cost * 16384 + int(tie) * 64 + 2 * lane + tooth;
                if ((newPhase == last && step - lastStep < tenure) ||
                    (newPhase == prev && step - prevStep < tenure)) value += 1 << 29;
                option = min(option, value);
            }
        }
        int move = __reduce_min_sync(All, option) & 63;
        // In mode 2, occasionally put a second tooth on a cell that the
        // proposed move would expose. Reconsider the proposal next step.
        if (mode == 2 && count < 11 && (mix(key ^ 31415) & 15u) < 1u + seed % 4) {
            int pivot = move / 2;
            int pp = __shfl_sync(All, p, pivot);
            int pd = __shfl_sync(All, gap, pivot);
            int pa = __shfl_sync(All, phase, pivot);
            int pb = wrap(pa + pd, pp);
            int pn = __shfl_sync(All, (move & 1) ? b : a, pivot);
            int pt = wrap(pn + pd, pp);
            // Low 14 bits hold index+1 for lengths <=8192. Zero means
            // that no private cell of either tooth would be lost.
            unsigned choice = 0;
            for (int tooth = 0; tooth < 2; ++tooth) {
                int r = tooth ? pb : pa;
                if (r == pn || r == pt) continue;
                for (int x = r + lane * pp; x < length; x += 32 * pp) {
                    if ((cells[x] & 255) == 1)
                        choice = max(choice, (mix(key + x) & 0xffffc000u) | unsigned(x + 1));
                }
            }
            int protect = int(__reduce_max_sync(All, choice) & 16383u) - 1;
            if (protect >= 0) {
                int t = protect - __umulhi(inv, unsigned(protect)) * p;
                int u = wrap(t - gap, p), v = wrap(t + gap, p);
                int alternative = 0x7fffffff;
                if (active && lane != pivot) {
                    int r1 = loss[id], r2 = loss[id ^ 1];
                    for (int tooth = 0; tooth < 2; ++tooth) {
                        int r = tooth ? u : v;
                        int cost = r == phase ? r2 : r == right ? r1 : r1 + r2;
                        for (int z = 0; z < count; ++z) {
                            int data = open[z], x = data & 65535;
                            int res = x - __umulhi(inv, unsigned(x)) * p;
                            if (res == t || res == r) cost -= data >> 16;
                        }
                        int np = tooth ? u : t;
                        int tie = int(mix(key + lane + 387 * tooth) & 255u);
                        int val = cost * 16384 + tie * 64 + 2 * lane + tooth;
                        if ((np == last && step - lastStep < 12) ||
                            (np == prev && step - prevStep < 12)) val += 1 << 29;
                        alternative = min(alternative, val);
                    }
                }
                move = __reduce_min_sync(All, alternative) & 63;
                a = t;
                b = u;
            }
        }
        int who = move / 2;
        int q = __shfl_sync(All, p, who);
        int d = __shfl_sync(All, gap, who);
        int prevLeft = __shfl_sync(All, phase, who);
        int prevRight = wrap(prevLeft + d, q);
        int newLeft = __shfl_sync(All, (move & 1) ? b : a, who);
        int newRight = wrap(newLeft + d, q);
        int oldId = __shfl_sync(All, id, who);
        // When one tooth stays in place but changes sides, swap IDs to
        // preserve its ownership and cached loss without revisiting its cells.
        int newId = oldId ^ int(prevLeft == newRight || prevRight == newLeft);
        if (who == lane) {
            id = newId;
            prev = last;
            prevStep = lastStep;
            last = phase;
            lastStep = step;
            phase = newLeft;
        }
        __syncwarp();
        if (prevLeft != newLeft && prevLeft != newRight)
            update(cells, holes, length, prevLeft, q, -1, lane, owners, loss, oldId, price);
        if (prevRight != newLeft && prevRight != newRight)
            update(cells, holes, length, prevRight, q, -1, lane, owners, loss, oldId ^ 1, price);
        if (newLeft != prevLeft && newLeft != prevRight)
            update(cells, holes, length, newLeft, q, 1, lane, owners, loss, newId, price);
        if (newRight != prevLeft && newRight != prevRight)
            update(cells, holes, length, newRight, q, 1, lane, owners, loss, newId ^ 1, price);
        __syncwarp();
    }
    int *result = out + row * (PassCount + 1);
    if (!lane) result[0] = minimum;
    if (lane < first) {
        int fixed = swapPass ? tail : lane;
        result[1 + fixed] = start[fixed];
    }
    if (active) result[1 + j] = best;
}
