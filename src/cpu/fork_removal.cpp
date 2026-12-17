// Universal removal for two whole-fork centers. See docs/two-removal.md.
#include <charconv>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

class Removal {
    // All queried periods are 6i-1 or 6i+1, so division by three is injective.
    // Store any prime divisor of a composite. Zero denotes a prime.
    std::vector<std::uint16_t> factor;
    std::vector<std::int8_t> color;
    std::vector<int> touched;

    bool conflict(int n, int wanted) {
        if (!factor[n / 3]) return false;
        int divisors[2048];
        divisors[0] = 1;
        int count = 1;
        for (int m = n; m > 1; ) {
            int p = factor[m / 3];
            if (!p) p = m;
            const int previous = count;
            for (int f = 1; m % p == 0; ) {
                m /= p;
                f *= p;
                if (count + previous > 2048) throw std::overflow_error("too many divisors");
                for (int j = 0; j < previous; ++j) divisors[count++] = divisors[j] * f;
            }
        }
        // Exclude the first (1) and last (n). Every child forces the
        // opposite color on its partner's divisors, strictly earlier forks.
        for (int j = 1; j < count - 1; ++j) {
            const int d = divisors[j], i = (d + 1) / 6;
            if (color[i] == -wanted) return true;
            if (!color[i]) {
                touched.push_back(i);
                color[i] = static_cast<std::int8_t>(wanted);
            }
            if (factor[d / 3] && conflict(12*i - d, -wanted)) return true;
        }
        return false;
    }

public:
    explicit Removal(int steps) : factor(2*steps + 1), color(steps/5 + 2) {
        const int limit = 6*steps + 1;
        for (int p = 5; p*p <= limit; p += 2) {
            if (p % 3 == 0 || factor[p / 3]) continue;
            const int next = p + (p % 6 == 5 ? 2 : 4);
            for (int start : {p*p, p*next}) {
                for (int q = start; q <= limit; q += p*6)
                    factor[q / 3] = static_cast<std::uint16_t>(p);
            }
        }
    }

    bool removable(int n) {
        const int p = factor[n / 3];
        if (!p || !factor[(n / p) / 3]) return false;
        bool result = conflict(n, 1);
        for (int i : touched) color[i] = 0;
        touched.clear();
        return result;
    }
};

int main(int argc, char** argv) {
    std::string_view input = argc == 2 ? argv[1] : "";
    int steps = 0;
    auto parsed = std::from_chars(input.data(), input.data() + input.size(), steps);
    if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size()
            || steps < 2 || steps > 100000000) {
        std::cerr << "Usage: fork_removal STEPS (2 to 100000000)\n";
        return 2;
    }
    Removal test(steps);
    int count = 0, streak = 0, best = 0;
    for (int i = 2; i <= steps; ++i) {
        if (test.removable(6*i-1) && test.removable(6*i+1)) {
            ++count;
            if (++streak > best) {
                best = streak;
                std::cout << "Length " << best << ": " << i-best+1 << ".." << i << std::endl;
            }
        } else {
            streak = 0;
        }
    }
    std::cout << "Removable steps through " << steps << ": " << count << '\n';
}
