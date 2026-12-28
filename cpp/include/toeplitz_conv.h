#ifndef TOEPLITZ_CONV_H
#define TOEPLITZ_CONV_H

#include <complex>
#include <cstddef>
#include <algorithm>
#include <span>

#include "toeplitz_fft.h"

namespace HermitianToeplitz {

    // Calculates convolution of vectors vecA and vecB and stores the result in vector vecC.
    // If ufrom > 0 or uTo < length(vecA)+length(vecB)+1, then only elements ufrom...(uTo-1) of the convolution
    // are calculated and stored to the beginning of vecC. That is, element uFrom is stored
    // at vecC[0] and so on.
    // If uFrom == uTo == 0, then the entire convolution of length length(vecA)+length(vecB)-1 is calculated.
    // Returns the number of elements stored in vecC.
    template <typename T>
    uint32_t conv(const std::complex<T>* vecA, // Input A
                  uint32_t NA,                 // Length of vector A
                  const std::complex<T>* vecB, // Input B
                  uint32_t NB,                 // Length of vector b
                  std::complex<T>* vecC,       // Output C
                  uint32_t uFrom = 0,          // Index of first output element
                  uint32_t uTo = 0)            // Index of last output element + 1
    {
        uint32_t ua, ub, uc; // Index variables of vectors A, B, C, respectively.
        if (uTo == 0)  // Do full convolution
            uTo = NA + NB - 1;

        for (uc = uFrom; uc < std::min(uTo, NA); ++uc) {
            std::complex<T> z = {};
            ua = uc;
            for(ub = 0; ub <= std::min(uc, NB-1); ++ub) {
                z = z + vecA[ua] * vecB[ub];
                if (ua == 0)
                    break;
                ua = ua - 1;
            }
            vecC[uc-uFrom] = z;
        }

        for (; uc < uTo; ++uc) {
            std::complex<T> z = {};
            ua = NA-1;
            for (ub = uc-NA+1; ub < NB; ++ub) {
                z = z + vecA[ua] * vecB[ub];
                if (ua == 0)
                    break;
                ua = ua - 1;
            }
            vecC[uc-uFrom] = z;
        }
        return uc - uFrom;
    }


    // Calculates convolution of vectors conj(flip(vecA)) and vecB and stores the result in vector vecC.
    // This is exactly the same as conv above except that it flips and conjugates the first vector
    // during the calculation.
    template <typename T>
    uint32_t flipConjConv(const std::complex<T>* vecA,   // Input A (which will be flipped and conjugated)
                          uint32_t NA,                   // Length of vector A
                          const std::complex<T>* vecB,   // Input B
                          uint32_t NB,                   // Length of vector b
                          std::complex<T>* vecC,         // Output C
                          uint32_t uFrom = 0,            // Index of first output element
                          uint32_t uTo = 0)              // Index of last output element + 1
    {
        uint32_t ua, ub, uc; // Index variables of vectors A, B, C, respectively.
        // Note that compared to conv() above, here ua := (NA-1) - ua
        if (uTo == 0)  // Do full convolution
            uTo = NA + NB - 1;

        for (uc = uFrom; uc < std::min(uTo, NA); ++uc) {
            std::complex<T> z = {};
            ua = (NA-1) - uc;
            for(ub = 0; (ua < NA) && (ub <= std::min(uc, NB-1)) ; ++ub, ++ua) {
                z = z + std::conj(vecA[ua]) * vecB[ub];
            }
            vecC[uc-uFrom] = z;
        }

        for (; uc < uTo; ++uc) {
            std::complex<T> z = {};
            ua = 0;
            for (ub = uc-NA+1; (ub < NB) && (ua < NA); ++ub, ++ua) {
                z = z + std::conj(vecA[ua]) * vecB[ub];
            }
            vecC[uc-uFrom] = z;
        }
        return uc - uFrom;
    }


    // Calculates convolution of vectors vecA and vecB and stores the result in vector vecC.
    // The calculation is done using FFT.
    // The lengths of vectors vecA, vecB and vecC are assumed to be at least 2^(log2N+1).
    // The first 2^uLogN elements of input vectors A and B must contain the data to be convoluted.
    // The remaining elements will be used as workspace for FFT operation.
    // The original contents of the input vectors A and B will be overwritten.
    // The result will be written to 2^(log2N+1)-1 first elements of vector C. The last element will be zero.
    // If flipAndConjugateA == Yes, the first 2^log2N elements of vector A will be flipped and conjugated.
    template <typename T>
    void fftConv(std::complex<T>* vecA,     // Input  A of length 2^(log2N+1)
                 std::complex<T>* vecB,     // Input  B of length 2^(log2N+1)
                 std::complex<T>* vecC,     // Output C of length 2^(log2N+1)
                 unsigned log2N,           // log2(number of data elements in the first half of A and B)
                 HermitianToeplitz::FlipAndConjugate flipAndConjugateA = HermitianToeplitz::FlipAndConjugate::No)
    {
        log2N = log2N + 1; // Log2 of the length of the input vectors
        const unsigned N = (uint32_t(1) << log2N);
        std::span spA(vecA, vecA+N), spB(vecB,vecB+N), spC(vecC,vecC+N);

        HermitianToeplitz::fftZeroTail(spA, log2N, HermitianToeplitz::Permutation::No, flipAndConjugateA);
        HermitianToeplitz::fftZeroTail(spB, log2N, HermitianToeplitz::Permutation::No);

        // Do the convolution
        std::transform(spA.begin(), spA.end(), spB.begin(),
                       spC.begin(), std::multiplies<>{});

        HermitianToeplitz::permuteCobra(spC, N, log2N); // undo reverse permutation
        HermitianToeplitz::fft(spC, log2N, HermitianToeplitz::Direction::InverseFFT, HermitianToeplitz::Permutation::Yes);
    }

}  // toeplitz

#endif // TOEPLITZ_CONV_H