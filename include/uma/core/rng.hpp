#pragma once

#include <cstdint>
#include <type_traits>

namespace uma {

// Fast, trivially copyable PRNG (SplitMix64 + Xoroshiro128+) with zero heap allocation.
struct Rng {
    uint64_t s0 = 0x9E3779B97F4A7C15ULL;
    uint64_t s1 = 0xBF58476D1CE4E5B9ULL;

    static constexpr uint64_t splitmix64(uint64_t& state) noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    static constexpr uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    constexpr Rng() noexcept = default;

    explicit constexpr Rng(uint64_t seed) noexcept {
        uint64_t x = seed == 0 ? 0x123456789ABCDEF0ULL : seed;
        s0 = splitmix64(x);
        s1 = splitmix64(x);
        if ((s0 | s1) == 0) {
            s0 = 0x9E3779B97F4A7C15ULL;
            s1 = 0xBF58476D1CE4E5B9ULL;
        }
    }

    constexpr uint64_t next_u64() noexcept {
        const uint64_t r0 = s0;
        uint64_t r1 = s1;
        const uint64_t result = r0 + r1;
        r1 ^= r0;
        s0 = rotl(r0, 24) ^ r1 ^ (r1 << 16);
        s1 = rotl(r1, 37);
        return result;
    }

    // Returns integer in [0, bound). Returns 0 if bound <= 1.
    constexpr int next_int(int bound) noexcept {
        if (bound <= 1) {
            return 0;
        }
        const uint64_t ubound = static_cast<uint64_t>(bound);
        // Fast Lemire-style multiplication using upper 32 bits for small bounds.
        const uint64_t v = next_u64() >> 32;
        return static_cast<int>((v * ubound) >> 32);
    }

    // Returns uniform double in [0.0, 1.0).
    constexpr double next_double() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    constexpr bool bernoulli(double p) noexcept {
        if (p <= 0.0) return false;
        if (p >= 1.0) return true;
        return next_double() < p;
    }

    constexpr Rng split() noexcept {
        return Rng(next_u64() ^ 0xD6E8FEB86659FD93ULL);
    }
};

static_assert(std::is_trivially_copyable_v<Rng>);

}  // namespace uma
