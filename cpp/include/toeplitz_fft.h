#ifndef TOEPLITZ_FFT_H
#define TOEPLITZ_FFT_H

#include <complex>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <bit>
#include <concepts>
#include <utility>
#include <cstddef>
#include <algorithm>

namespace HermitianToeplitz {

// FFT direction specifier
enum class Direction {ForwardFFT = -1, InverseFFT = 1};

// Selector on whether or not the do bit-reverse permutation
enum class Permutation {No = 0, Yes = 1};

// Selector on whether or not the input is flipped and conjugated.
enum class FlipAndConjugate {No = 0, Yes = 1};

inline uint32_t bitReverse(uint32_t x, uint32_t numBits) {
#if defined(__has_builtin)
  #if __has_builtin(__builtin_bitreverse32)
    return __builtin_bitreverse32(x) >> (32 - numBits);
  #endif
#endif

    // Fallback: portable bit-twiddling (GCC still optimizes the last two lines to `bswap`)
    x = (((x & 0xaaaaaaaa) >> 1) | ((x & 0x55555555) << 1));
    x = (((x & 0xcccccccc) >> 2) | ((x & 0x33333333) << 2));
    x = (((x & 0xf0f0f0f0) >> 4) | ((x & 0x0f0f0f0f) << 4));
    x = (((x & 0xff00ff00) >> 8) | ((x & 0x00ff00ff) << 8));
    x = ((x >> 16) | (x << 16));
    return x >> (32 - numBits);
}

// Work out the cache line length.
#ifdef __cpp_lib_hardware_interference_size
    using std::hardware_constructive_interference_size;
#else  // Make a reasonable guess.
    constexpr std::size_t hardware_constructive_interference_size = 64;
#endif

// Compile-time generated 2^NumBits-element reversal table
template <uint32_t NumBits>
consteval auto make_rev_table() {
    constexpr uint32_t N = 1u<<NumBits;
    std::array<uint32_t, N> t{};
    for (uint32_t i = 0; i < N; ++i) {
        auto x = i;
        x = (((x & 0xaaaaaaaa) >> 1) | ((x & 0x55555555) << 1));
        x = (((x & 0xcccccccc) >> 2) | ((x & 0x33333333) << 2));
        x = (((x & 0xf0f0f0f0) >> 4) | ((x & 0x0f0f0f0f) << 4));
        x = (((x & 0xff00ff00) >> 8) | ((x & 0x00ff00ff) << 8));
        x = ((x >> 16) | (x << 16));
        t[i] = x >> (32 - NumBits);
    }
    return t;
}

/* Cache-Optimal Bit-Reversal Algorithm for bit-reversal permutation.
 * COBRA splits the log2N-bit index into three parts—a top (q bits), a middle (m bits), and a bottom (q bits),
 * where log2N = 2q + m.
 * It uses a small, fast scratchpad buffer of size 2^(2q) that fits entirely inside the L1/L2 CPU cache.
 */
template <typename Range>
requires std::ranges::contiguous_range<Range>
void permuteCobra(Range&& data, uint32_t N, uint32_t log2N) {
    constexpr uint32_t q = 3; // Optimal q may also be larger than 3 if L1 cache is big.

    using T = typename std::ranges::range_value_t<Range>::value_type;
    using Cx = std::complex<T>;

    // Use old-school permutation if the data buffer is smaller than the scratchpad buffer.
    if (log2N < (2*q)) {
        for (uint32_t a = 0; a < N; ++a) {
            auto b = bitReverse(a, log2N);
            if (a < b)
                std::swap(data[a], data[b]);
        }
        return;
    }

    const uint32_t m = log2N - 2 * q;       // Middle bits count
    constexpr uint32_t Q_SIZE = uint32_t(1) << q;    // 2^q
    const uint32_t M_SIZE = uint32_t(1) << m;        // 2^m

    // Precomputed bit-reversals for q-bit numbers to avoid bit-loops in hot paths.
    alignas(hardware_constructive_interference_size) constexpr std::array<uint32_t, Q_SIZE> rev_q = make_rev_table<q>();

    // Small scratchpad buffer of size 2^(2q)*sizeof(Cx) that fits completely in L1/L2 cache.
    // Aligned to standard CPU cache-line size.
    alignas(hardware_constructive_interference_size) std::array<Cx, Q_SIZE * Q_SIZE> buffer;

    // Iterate over all middle-bit blocks B
    for (uint32_t B = 0; B < M_SIZE; ++B) {
        const uint32_t B_rev = bitReverse(B, m);

        // Avoid redundant swaps by only processing pairs where B <= B_rev
        if (B > B_rev)
            continue;

        // Step 1: Copy Block B into scratchpad buffer
        for (uint32_t A = 0; A < Q_SIZE; ++A) {
            uint32_t A_rev = rev_q[A];
            for (uint32_t C = 0; C < Q_SIZE; ++C) {
                // Index format: [A (q bits) | B (m bits) | C (q bits)]
                uint32_t idx = (A << (m + q)) | (B << q) | C;
                buffer[(A_rev << q) | C] = data[idx];
            } // for C
        } // for A

        if (B < B_rev) { // Asymmetric Block Pair
            // Step 2: Read from Block B_rev, place directly into Block B's final spots.
            for (uint32_t C_rev = 0; C_rev < Q_SIZE; ++C_rev) {
                uint32_t C = rev_q[C_rev];
                for (uint32_t A_rev = 0; A_rev < Q_SIZE; ++A_rev) {
                    uint32_t A = rev_q[A_rev];
                    uint32_t src_idx  = (C_rev << (m + q)) | (B_rev << q) | A_rev;
                    uint32_t dest_idx = (A << (m + q)) | (B << q) | C;
                    data[dest_idx] = data[src_idx];
                }
            } // for C_rev
        }

        // Step 3: Write scratchpad buffer back to main memory with transposed & reversed indices
        for (uint32_t A_rev = 0; A_rev < Q_SIZE; ++A_rev) {
            for (uint32_t C = 0; C < Q_SIZE; ++C) {
                uint32_t C_rev = rev_q[C];
                uint32_t dest_idx = (C_rev << (m + q)) | (B_rev << q) | A_rev;
                data[dest_idx] = buffer[(A_rev << q) | C];
            }
        } // for A_rev
    } // for B
}


// Bit-reverse permutation with scaling.
// Note that if you only need N/2 first elements, call with arguments (x, N/2, log2N, T(1.0)/N)
template <typename Range, typename T>
requires std::ranges::contiguous_range<Range>
inline void permuteWithScaling(Range&& x, uint32_t N, uint32_t log2N, T coeff)
{
    permuteCobra(x, N, log2N);
    std::transform(x.data(), x.data() + N, x.data(), [c=coeff](auto x) {return c*x; });
}


// Calculates FFT of the input vector in place.
// That is, the original contents of the vector are replaced by FFT or IFFT, depending on the direction.
// The size of the input vector is assumed to be a power of 2.
template <typename Range>
requires std::ranges::contiguous_range<Range>
void fft(Range&& x,      // Input / output vector. Can be e.g. std::vector, std::span or std::array.
         uint32_t log2N, // log2N = 2-base logarithm of the size of the range. log2N = std::bit_width(x.size()) - 1
         Direction dir,  // Forward or inverse FFT.
         Permutation doPermutation)  // If Yes, permute output from bit-reversed to normal order
{
    // Get the underlying type (e.g., double or float)
    using T = typename std::ranges::range_value_t<Range>::value_type;

    const uint32_t N = uint32_t(1) << log2N;

    if (log2N == 0)
        return;

    uint32_t k = N, step;

    const double theta = int(dir) * std::numbers::pi / N;
    auto phi = std::polar(1.0, theta);

    while (k > 2) {
        step = k;
        k >>= 1;
        phi *= phi; // Double the phase
        std::complex<double> tau = 1.0;
        for (uint32_t l = 0; l < k; ++l) {
            for (uint32_t a = l; a < N; a += step) {
                uint32_t b = a + k;
                auto diff = x[a] - x[b];
                x[a] += x[b];
                x[b] = std::complex<T>(std::complex<double>(diff) * tau);
            } // a
            tau *= phi;
        } // l
    } // k
    // k = 2 --> step = 2, k = 1, tau = 1, no complex multiplication means ~4% speed-up.
    for (uint32_t a = 0; a < N; a += 2) {
        uint32_t b = a + 1;
        auto diff = x[a] - x[b];
        x[a] += x[b];
        x[b] = diff;
    }

    // Undo bit-reversed permutation
    if (doPermutation != Permutation::No) {
        switch(dir) {
            case Direction::ForwardFFT:
                permuteCobra(x, N, log2N);
                break;

            case Direction::InverseFFT:
                permuteWithScaling(x, N, log2N, T(1.0)/N);
                break;
        }
    }
} // fft


// Optimized Forward FFT which inputs a vector of N elements and implicitly assumes that the last N/2 elements are zeros.
// Also, optionally, it flips and conjugates the first N/2 elements of x before fft calculation.
// The size of the input vector is assumed to be a power of 2.
template <typename Range>
requires std::ranges::contiguous_range<Range>
void fftZeroTail(Range&& x,
                 uint32_t log2N, // log2N = 2-base logarithm of the size of the range. log2N = std::bit_width(x.size()) - 1
                 Permutation doPermutation,  // If Yes, permute output from bit-reversed to normal order
                 FlipAndConjugate doFlipAndConjugate = HermitianToeplitz::FlipAndConjugate::No) // If Yes, flip and conjugate the input before FFT.
{
    // Get the underlying type (e.g., double or float)
    using T = typename std::ranges::range_value_t<Range>::value_type;

    const uint32_t N = uint32_t(1) << log2N;

    if (log2N == 0)
        return;
    else if (log2N == 1) {
        // The input vector is {x[0] 0}, so the fft is {x[0] x[0]}
        x[1] = x[0];
        return;
    }
    uint32_t k = N, step;

    const double theta = int(Direction::ForwardFFT) * std::numbers::pi / N;
    auto phi = std::polar(1.0, theta);

    // Do the first round of k-loop (i.e. when step = N and k becomes N/2) assuming that x[N/2...N-1] = 0
    // Also flip and conjugate indices 0...N/2-1 if needed.
    {   // Assume k = N
        k >>= 1;
        phi *= phi; // Double the phase
        std::complex<double> tau = 1.0;
        uint32_t a = 0;
        if (doFlipAndConjugate != HermitianToeplitz::FlipAndConjugate::No) {
            uint32_t aFlip = k-1;
            for (; a < (k >> 1); ++a, --aFlip) {
                uint32_t b = a + k; // Note: x[b] = 0
                auto conjugated = std::conj(x[a]);
                auto flippedConjugated = std::conj(x[aFlip]);
                x[a] = flippedConjugated; // Swap conjugated elements
                x[aFlip] = conjugated;
                x[b] = std::complex<T>(std::complex<double>(flippedConjugated) * tau);
                tau *= phi;
            }
        }
        for (; a < k; ++a) {
            uint32_t b = a + k; // Note: x[b] = 0
            x[b] = std::complex<T>(std::complex<double>(x[a]) * tau);
            tau *= phi;
        }
    }

    while (k > 2) {
        step = k;
        k >>= 1;
        phi *= phi; // Double the phase
        std::complex<double> tau = 1.0;
        for (uint32_t l = 0; l < k; ++l) {
            for (uint32_t a = l; a < N; a += step) {
                uint32_t b = a + k;
                auto diff = x[a] - x[b];
                x[a] += x[b];
                x[b] = std::complex<T>(std::complex<double>(diff) * tau);
            } // a
            tau *= phi;
        } // l
    } // k
    // k = 2 --> step = 2, k = 1, tau = 1, no complex multiplication means ~4% speed-up.
    if (k == 2)
        for (uint32_t a = 0; a < N; a += 2) {
            uint32_t b = a + 1;
            auto diff = x[a] - x[b];
            x[a] += x[b];
            x[b] = diff;
        }

    // Undo bit-reversed permutation
    if (doPermutation != Permutation::No)
        permuteCobra(x,N,log2N);
} // fftZeroTail


}  // toeplitz

#endif
