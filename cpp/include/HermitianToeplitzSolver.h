#ifndef HERMITIANTOEPLITZSOLVER_H
#define HERMITIANTOEPLITZSOLVER_H

/* This is a C++20 header-only library for solving linear system T*x = y,
 * where T is a positive definite complex Hermitian Toeplitz matrix of size N-by-N
 * and N=2^n + 1 for n > 0.  x and y are N-by-K matrices.
 * The solver is based on superfast O(N*(log(N)^2)) Schur algorithm.
 * For details, see github.com/tirimatangi/HermitianToeplitz
 */

#include <complex>
#include <array>
#include <vector>
#include <span>
#include <tuple>
#include <numeric>
#include <type_traits>
#include <utility>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <memory_resource>
#include <stdexcept>
#include <bit>
#include <cassert>
#include <atomic>

#include <toeplitz_fft.h>
#include <toeplitz_conv.h>

// Copied from https://github.com/tirimatangi/MultiArena
#include <MultiArena.h>

#ifndef NDEBUG
#include <iostream>  // For debug only.
#include <format>
#endif

namespace HermitianToeplitz {

using SizeType = uint32_t;

// When the the sizes of vectors are >= convolutionWithFFTLimit,
// the convolution will be calculated with FFT instead of direct correlation.
constexpr SizeType convolutionWithFFTLimit = 64;

#ifndef NDEBUG
// Debug helpers
template<typename T>
std::ostream& operator<<(std::ostream& os, std::complex<T> z)
{
    os << std::format("{:+16.8e}", z.real());
    os << std::format("{:+16.8e}", z.imag()) << "i";
    return os;
}

// Print entire container c with "std::cout << c"
template <class C, class = std::void_t<decltype(std::declval<C>().begin()), decltype(std::declval<C>().end())>>
std::ostream& operator<<(std::ostream& os, const C& container)
{
    os << '{';
    unsigned count = 0;
    for (const auto& element : container) {
        if (count > 0)
            os << ' ';
        os <<  "\n<" << count << '>' << element;
        ++count;
    }
    os << " }";
    return os;
}
#endif

// If size = 2^n + 1 for an integer n > 0, return n. Otherwise, return 0.
inline SizeType sizeToLog2(SizeType size)
{
    // The matrix size must 2^n + 1 for some n > 0
    int log2N;
    double mant = std::frexp(double(size-1), &log2N);

    if (mant == 0.5)
        return SizeType(log2N - 1);

    return 0;
}

namespace detail {
/* Super-fast solver for Toeplitz system of linear equations.
 * The complexity of the algorithm is O(N*(log(N)^2)) which is much faster than the usual O(N^3)) for large N.
 * However, the size of the matrix must be N=2^n + 1, where n is a positive integer.
 * Matrix T is generated using its first row given in the first parameter.
 * So the size of firstToeplitzRow must be N.
 * The result x of equation T*x = y will be calculated entirely with FFT, hence the improved speed.
 * The algorithm is based on paper
 *      Ammar & Gragg: The Generalized Schur Algorithm for the Superfast Solution of Toeplitz Systems, 1987.
 * The paper can be found in the same github repo as this code in github.com/tirimatangi/HermitianToeplitz
 */
class HermitianToeplitzSolver
{
public:
    explicit HermitianToeplitzSolver(std::pmr::memory_resource* memoryResource) : _pmr(memoryResource) { }

    // The polynomials are allocated from the given _pmr memory resource.
    template <typename T>
    using Polynomial = std::pmr::vector<std::complex<T>>;

    template <typename T>
    using PolynomialPair = std::pair<Polynomial<T>, Polynomial<T>>;

    /* Copy inputPolySize first elements of the input polynomial into the output polynomial.
    * The size of the output polynomial is outputPolySize.
    * If the size of the input is less than that, zeros are appended.
    * If the size of input is more than outputPolySize, the behaviour is undefined (i.e. it will crash)
    */
    template <typename T>
    Polynomial<T> copyPolynomial(const Polynomial<T>& poly, SizeType inputPolySize, SizeType outputPolySize)
    {
        Polynomial<T> outPoly(outputPolySize, _pmr);
    #ifndef NDEBUG
        assert(inputPolySize <= outputPolySize);
        assert(inputPolySize <= poly.size());
    #endif
        std::copy(poly.data(), poly.data() + inputPolySize, outPoly.begin());
        return outPoly;
    }

    template <typename T>
    Polynomial<T> copyPolynomial(const std::complex<T>* polyPtr, SizeType inputPolySize, SizeType outputPolySize)
    {
        Polynomial<T> outPoly(outputPolySize, _pmr);
        std::copy(polyPtr, polyPtr + inputPolySize, outPoly.begin());
        return outPoly;
    }

    // Like the above but the input polynomial is flipped and conjugated in the copy.
    template <typename T>
    Polynomial<T> copyFlipConjPolynomial(const Polynomial<T>& poly, SizeType inputPolySize, SizeType outputPolySize)
    {
        Polynomial<T> outPoly(outputPolySize, _pmr);
    #ifndef NDEBUG
        assert(inputPolySize <= outputPolySize);
        assert(inputPolySize <= poly.size());
    #endif
        auto pOut = outPoly.data();
        auto pIn = poly.data() + inputPolySize;
        for (SizeType ii = 0; ii < inputPolySize; ++ii)
            *(pOut++) = std::conj(*(--pIn));
        return outPoly;
    }

    // Decimate the given polynomial by a factor of 2. So keep element 0,2,4,...
    template <typename T>
    void decimatePolynomial(Polynomial<T>& poly)
    {
        SizeType to = 1;
        for (SizeType from = 2; from < poly.size(); from += 2, to += 1)
            poly[to] = poly[from];
        poly.resize(poly.size() / 2);
    }

    // Do circular convolution using unpermuted FFT-domain polynomials as inputs.
    // The first 1 << log2N elements are taken into account.
    template <typename T>
    Polynomial<T> circularConvolution(const Polynomial<T>& a, const Polynomial<T>& b, uint32_t log2N)
    {
        const SizeType N = (SizeType(1) << log2N);
        Polynomial<T> out(N, _pmr);

        // Do the convolution
        std::transform(a.begin(), a.begin()+N, b.begin(), out.begin(), std::multiplies<>{});

        HermitianToeplitz::permuteCobra(out, N, log2N); // undo reverse permutation
        HermitianToeplitz::fft(out, log2N, HermitianToeplitz::Direction::InverseFFT, HermitianToeplitz::Permutation::Yes);
        return out;
    }

    // See function recursiveSchur() below.
    template <typename T>
    PolynomialPair<T> nonRecursiveSchur_degree2(const Polynomial<T>& alpha0, const Polynomial<T>& beta0)
    {
        Polynomial<T> eta(2, _pmr), ksi(2, _pmr);

        std::complex<T>  ksi0 = alpha0[0] / beta0[0];  // Gamma in algorithm 2.3
        if ((std::real(beta0[0]) <= 0) || (std::norm(ksi0) >= 1))
            throw std::domain_error("HermitianToeplitz: The input matrix may not be positive definite");

        std::complex<T> alphaN = alpha0[1] - ksi0 * beta0[1];
        std::complex<T> betaN = std::real(beta0[0] - std::conj(ksi0) * alpha0[0]);
        std::complex<T> ksiN = alphaN / betaN;

        ksi[0] = ksi0;
        ksi[1] = ksiN;
        eta[0] = 1;
        eta[1] =  std::conj(ksi0) * ksiN;

        return {std::move(eta), std::move(ksi)};
    }

    // See function recursiveSchur() below.
    template <typename T>
    PolynomialPair<T> nonRecursiveSchur_degree4(const Polynomial<T>& alpha0, const Polynomial<T>& beta0)
    {
        auto [eta0, ksi0] = nonRecursiveSchur_degree2(alpha0, beta0);

        // Calculate  alphaN = (conv(alpha0(1:polyDegree),eta0) - conv(beta0(1:polyDegree),ksi0))(3:4)
        Polynomial<T> alphaN(2, _pmr);
        alphaN[0] = (alpha0[1]*eta0[1] + alpha0[2]) - (beta0[1]*ksi0[1] + beta0[2]*ksi0[0]);
        alphaN[1] = (alpha0[2]*eta0[1] + alpha0[3]) - (beta0[2]*ksi0[1] + beta0[3]*ksi0[0]);

        // Calculate betaN = (conv(beta0(1:polyDegree),conj(flip(eta0))) - conv(alpha0(1:polyDegree),conj(flip(ksi0))))(2:3)
        Polynomial<T> betaN(2, _pmr);
        betaN[0] = (beta0[0] + beta0[1]*std::conj(eta0[1])) - (alpha0[0]*std::conj(ksi0[0]) + alpha0[1]*std::conj(ksi0[1]));
        betaN[1] = (beta0[1] + beta0[2]*std::conj(eta0[1])) - (alpha0[1]*std::conj(ksi0[0]) + alpha0[2]*std::conj(ksi0[1]));

        auto [etaN, ksiN] = nonRecursiveSchur_degree2(alphaN, betaN);

        Polynomial<T> eta(4, _pmr), ksi(4, _pmr);
        // Calculate ksi = [0 conv(conj(flip(eta0)), ksiN)] + [conv(ksi0,etaN) 0]
        ksi[0] = ksi0[0];
        ksi[1] = ksiN[0]*std::conj(eta0[1]) + ksi0[0]*etaN[1] + ksi0[1];
        ksi[2] = ksiN[0] + ksiN[1]*std::conj(eta0[1]) + ksi0[1]*etaN[1];
        ksi[3] = ksiN[1];

        // Calculate eta = [0 conv(conj(flip(ksi0)), ksiN)] + [conv(eta0,etaN) 0]
        eta[0] = 1.0;
        eta[1] = std::conj(ksi0[1])*ksiN[0] + etaN[1] + eta0[1];
        eta[2] = std::conj(ksi0[1])*ksiN[1] + std::conj(ksi0[0])*ksiN[0] + eta0[1]*etaN[1];
        eta[3] = std::conj(ksi0[0])*ksiN[1];

        return {std::move(eta), std::move(ksi)};
    }

    // See function recursiveSchur() below.
    // In this function the polynomial multiplications are done with convolution.
    template <typename T>
    PolynomialPair<T> schurWithConvolution(const Polynomial<T>& alpha0, const Polynomial<T>& beta0, SizeType polySize)
    {
        SizeType halfSize = polySize / 2;
        auto [eta0, ksi0] = recursiveSchur(alpha0, beta0, halfSize);

        Polynomial<T> tmpConv(polySize, _pmr); // Helper for holding convolution results.
        Polynomial<T> alphaN(halfSize, _pmr);

        // Generalized Schur Algorithm, step 1.
        // Matlab:
        //  alphaN = conv(alpha0(1:polyDegree),eta0) - conv(beta0(1:polyDegree),ksi0);
        //  alphaN = alphaN(halfDegree + 1 : polyDegree);
        HermitianToeplitz::conv(alpha0.data(), polySize,
                                eta0.data(), halfSize,
                                alphaN.data(), halfSize, polySize);

        HermitianToeplitz::conv(beta0.data(), polySize,
                                ksi0.data(), halfSize,
                                tmpConv.data(), halfSize, polySize);
        std::transform(alphaN.begin(), alphaN.end(), tmpConv.begin(), alphaN.begin(), std::minus<>());

        // Matlab:
        //  betaN =  conv(beta0(1:polyDegree),conj(flip(eta0))) - conv(alpha0(1:polyDegree),conj(flip(ksi0)));
        //  betaN = betaN(halfDegree : polyDegree - 1);
        Polynomial<T> betaN(halfSize, _pmr);

        HermitianToeplitz::flipConjConv(eta0.data(), halfSize,
                                        beta0.data(), polySize,
                                        betaN.data(), halfSize-1, polySize-1);

        HermitianToeplitz::flipConjConv(ksi0.data(), halfSize,
                                        alpha0.data(), polySize,
                                        tmpConv.data(), halfSize-1, polySize-1);
        std::transform(betaN.begin(), betaN.end(), tmpConv.begin(), betaN.begin(), std::minus<>());

        // Generalized Schur Algorithm, step 2.
        auto [etaN, ksiN] = recursiveSchur(alphaN, betaN, halfSize);

        Polynomial<T> eta(polySize, _pmr), ksi(polySize, _pmr);

        // Generalized Schur Algorithm, step 3.
        // Matlab:
        //  ksi = [conv(ksi0,etaN) 0] + [0 conv(conj(flip(eta0)), ksiN)];
        HermitianToeplitz::conv(ksi0.data(), halfSize,
                                etaN.data(), halfSize,
                                ksi.data());
        ksi[polySize-1] = 0;

        HermitianToeplitz::flipConjConv(eta0.data(), halfSize,
                                        ksiN.data(), halfSize,
                                        tmpConv.data() + 1);
        tmpConv[0] = 0;
        std::transform(ksi.begin(), ksi.end(), tmpConv.begin(), ksi.begin(), std::plus<>());

        // Matlab:
        //  eta = [conv(eta0,etaN) 0] + [0 conv(conj(flip(ksi0)), ksiN)];
        HermitianToeplitz::conv(eta0.data(), halfSize,
                                etaN.data(), halfSize,
                                eta.data());
        eta[polySize-1] = 0;

        HermitianToeplitz::flipConjConv(ksi0.data(), halfSize,
                                        ksiN.data(), halfSize,
                                        tmpConv.data() + 1);
        tmpConv[0] = 0;
        std::transform(eta.begin(), eta.end(), tmpConv.begin(), eta.begin(), std::plus<>());

        return {std::move(eta), std::move(ksi)};
    }

    // See function recursiveSchur() below.
    // In this function the polynomial multiplications are done with FFT.
    template <typename T>
    PolynomialPair<T> schurWithFft(const Polynomial<T>& alpha0, const Polynomial<T>& beta0, SizeType polySize)
    {
        const uint32_t log2N = std::bit_width(polySize) - 1;

        const SizeType halfSize = polySize / 2;
        const SizeType twoSize = 2 * polySize;

        auto [eta0, ksi0] = recursiveSchur(alpha0, beta0, halfSize);

        // Prepare for polynomial multiplications by copying alpha,beta,eta and ksi
        // to the beginning of polynomials of length 2*polySize. The latter half of the vectors remain zeros.
        // Then, take FFT of the vectors of length 2*polySize.
        Polynomial<T> fftAlpha0 {copyPolynomial(alpha0, polySize, twoSize)};
        HermitianToeplitz::fftZeroTail(fftAlpha0, log2N+1, HermitianToeplitz::Permutation::No);

        Polynomial<T> fftBeta0 {copyPolynomial(beta0, polySize, twoSize)};
        HermitianToeplitz::fftZeroTail(fftBeta0, log2N+1, HermitianToeplitz::Permutation::No);

        Polynomial<T> fftEta0 {copyPolynomial(eta0, halfSize, twoSize)};
        HermitianToeplitz::fftZeroTail(fftEta0, log2N+1, HermitianToeplitz::Permutation::No);

        Polynomial<T> fftEta0Tilde {copyFlipConjPolynomial(eta0, halfSize, twoSize)};
        HermitianToeplitz::fftZeroTail(fftEta0Tilde, log2N+1, HermitianToeplitz::Permutation::No);

        Polynomial<T> fftKsi0 {copyPolynomial(ksi0, halfSize, twoSize)};
        HermitianToeplitz::fftZeroTail(fftKsi0, log2N+1, HermitianToeplitz::Permutation::No);

        Polynomial<T> fftKsi0Tilde {copyFlipConjPolynomial(ksi0, halfSize, twoSize)};
        HermitianToeplitz::fftZeroTail(fftKsi0Tilde, log2N+1, HermitianToeplitz::Permutation::No);

        Polynomial<T> tmpFft(twoSize, _pmr); // Helper for holding fft products.
        // Generalized Schur Algorithm, step 1.
        //    Matlab: alphaN = ifft(fftAlphaZero .* fftEtaZero - fftBetaZero .* fftKsiZero);
        Polynomial<T> alphaN(twoSize, _pmr);
        std::transform(fftAlpha0.begin(), fftAlpha0.end(), fftEta0.begin(),
                    alphaN.begin(), std::multiplies<>{});
        std::transform(fftBeta0.begin(), fftBeta0.end(), fftKsi0.begin(),
                    tmpFft.begin(), std::multiplies<>{});
        std::transform(alphaN.begin(), alphaN.end(), tmpFft.begin(), alphaN.begin(), std::minus<>());

        HermitianToeplitz::permuteCobra(alphaN, twoSize, log2N+1); // undo reverse permutation

        HermitianToeplitz::fft(alphaN, log2N+1, HermitianToeplitz::Direction::InverseFFT, HermitianToeplitz::Permutation::Yes);
        // Get rid of zeros at indices 0:halfSize-1 and the leftover tail at indices polySize:twoSize-1
        std::copy(alphaN.data() + halfSize, alphaN.data() + polySize, alphaN.data());
        alphaN.resize(halfSize);

        //  Matlab: betaN =  ifft(fftBetaZero .* fftEtaZeroTilde - fftAlphaZero .* fftKsiZeroTilde);
        Polynomial<T> betaN(twoSize, _pmr);
        std::transform(fftBeta0.begin(), fftBeta0.end(), fftEta0Tilde.begin(),
                    betaN.begin(), std::multiplies<>{});
        std::transform(fftAlpha0.begin(), fftAlpha0.end(), fftKsi0Tilde.begin(),
                    tmpFft.begin(), std::multiplies<>{});
        std::transform(betaN.begin(), betaN.end(), tmpFft.begin(), betaN.begin(), std::minus<>());

        HermitianToeplitz::permuteCobra(betaN, twoSize, log2N+1); // undo reverse permutation

        HermitianToeplitz::fft(betaN, log2N+1, HermitianToeplitz::Direction::InverseFFT, HermitianToeplitz::Permutation::Yes);

        // Get rid of zeros at indices 0:halfSize-2 and the leftover tail at indices polySize-1:twoSize-1.
        std::copy(betaN.data() + (halfSize-1), betaN.data() + (polySize-1), betaN.data());
        betaN.resize(halfSize);
        // beta[0] is always real because it is the diagonal of the Hermitian toeplitz matrix.
        betaN[0] = std::real(betaN[0]);

        // Convert fft of length 2*polyDegree to fft of length polyDegree,
        // assuming that polyDegree last elements of the original input vector are zeros.
        // If the fft-vector of length 2*polyDegree was permuted in normal order,
        // we would decimate the vector by 2. That is, take indices 0,2,4,...
        // That would correspond to fft of first half of the original time-domain vector
        // assuming that the second half contain only zeros.
        // But now the fft vector is in bit-reverse permutation. It means that the even indices
        // of interest are already conveniently in the first half of the bit-reversed FFT vector.
        // Now all we need to do is to un-permute the first half and the decimation comes free.
        fftEta0.resize(polySize);
        HermitianToeplitz::permuteCobra(fftEta0, polySize, log2N);
        fftEta0Tilde.resize(polySize);
        HermitianToeplitz::permuteCobra(fftEta0Tilde, polySize, log2N);
        fftKsi0.resize(polySize);
        HermitianToeplitz::permuteCobra(fftKsi0, polySize, log2N);
        fftKsi0Tilde.resize(polySize);
        HermitianToeplitz::permuteCobra(fftKsi0Tilde, polySize, log2N);

        // Do the same as above with the new alphas and betas calculated with alpha0,beta0,eta0 and ksi0.
        // This is Generalized Schur Algorithm, step 2.
        auto [etaN, ksiN] = recursiveSchur(alphaN, betaN, halfSize);

        Polynomial<T> fftEtaN {copyPolynomial(etaN, halfSize, polySize)};
        HermitianToeplitz::fftZeroTail(fftEtaN, log2N, HermitianToeplitz::Permutation::Yes);

        Polynomial<T> fftKsiN {copyPolynomial(ksiN, halfSize, polySize)};
        HermitianToeplitz::fftZeroTail(fftKsiN, log2N, HermitianToeplitz::Permutation::Yes);

        // Generalized Schur Algorithm, step 3.
        Polynomial<T> eta(polySize, _pmr), ksi(polySize, _pmr);
        tmpFft.resize(polySize);
        //  Matlab: ksi = [conv(ksi0,etaN) 0] + [0 conv(conj(flip(eta0)), ksiN)];
        std::transform(fftKsi0.begin(), fftKsi0.end(), fftEtaN.begin(),
                    ksi.begin(), std::multiplies<>{});

        HermitianToeplitz::fft(ksi, log2N, HermitianToeplitz::Direction::InverseFFT, HermitianToeplitz::Permutation::Yes);
        ksi[polySize-1] = 0;

        std::transform(fftEta0Tilde.begin(), fftEta0Tilde.end(), fftKsiN.begin(),
                    tmpFft.begin(), std::multiplies<>{});
        HermitianToeplitz::fft(tmpFft, log2N, HermitianToeplitz::Direction::InverseFFT, HermitianToeplitz::Permutation::Yes);

        std::transform(ksi.begin() + 1, ksi.end(), tmpFft.begin(), ksi.begin() + 1, std::plus<>());

        //  Matlab: eta = [conv(eta0,etaN) 0] + [0 conv(conj(flip(ksi0)), ksiN)];
        std::transform(fftEta0.begin(), fftEta0.end(), fftEtaN.begin(),
                    eta.begin(), std::multiplies<>{});

        HermitianToeplitz::fft(eta, log2N, HermitianToeplitz::Direction::InverseFFT, HermitianToeplitz::Permutation::Yes);
        eta[polySize-1] = 0;

        std::transform(fftKsi0Tilde.begin(), fftKsi0Tilde.end(), fftKsiN.begin(),
                    tmpFft.begin(), std::multiplies<>{});
        HermitianToeplitz::fft(tmpFft, log2N, HermitianToeplitz::Direction::InverseFFT, HermitianToeplitz::Permutation::Yes);

        std::transform(eta.begin() + 1, eta.end(), tmpFft.begin(), eta.begin() + 1, std::plus<>());
        eta[0] = 1; // The first element is always one by Proposition 3.1.

        return {std::move(eta), std::move(ksi)};
    }

    /*
    * Generate Schur polynomials eta and ksi recursively from coefficients of polynomials alpha0 and beta0,
    * which make up Schur function phi0(x) = alpha0(x) / beta0(x).
    * Both polynomials have polySize coefficients. polySize is always a power of 2 and >= 2.
    */
    template <typename T>
    PolynomialPair<T> recursiveSchur(const Polynomial<T>& alpha, const Polynomial<T>& beta, SizeType polySize)
    {
        if (polySize == 2)
            return nonRecursiveSchur_degree2(alpha, beta);

        if (polySize == 4)
            return nonRecursiveSchur_degree4(alpha, beta);

        if (polySize < HermitianToeplitz::convolutionWithFFTLimit)
            return schurWithConvolution(alpha, beta, polySize);

        return schurWithFft(alpha, beta, polySize);
    }

    // Solver method which does the heavy work.
    template <class Container>
    requires std::ranges::contiguous_range<Container>
    void solveHermitianToeplitz(const Container& firstToeplitzRow, Container& xy)
    {
        using T = typename std::ranges::range_value_t<Container>::value_type;  // Floating point type (float or double)

        static_assert(std::is_floating_point_v<T>,"Container value type must be a floating point type");
        /*
        * Following the notation of equations (2.1) - (2.4) in the paper (where the toeplitz matrix is
        * denoted by M instead of T), we note that M can be factored uniquely as M=L*D*L', where
        * L is a left triangular matrix with unit diagonal and D a diagonal matrix with real and positive elements.
        * By defining matrix R = inv(L'), we have R'*M*R = D and inv(M) = R*inv(D)*R'.
        * Note that R is right triangular matrix with unit diagonal.
        * The last column of R is of particular interest. It will turn out that inv(M) can be constructed as
        * a sum of two matrices which are simple to construct if the last column in known.
        */

        // Part 1: Find the last column of R with Generalized Schur Algorithm as described in Chapter 3.
        // As the size of the Toeplitz matrix must be N = 2^n + 1, then N-1 is always a power of 2.
        const SizeType N1 = firstToeplitzRow.size() - 1;
        const uint32_t log2N = std::bit_width(N1) - 1; // log2(N1) = log2(2^n) = n

        // alphas and betas are coefficients of rational Schur function phi(x) = alpha(x) / beta(x)
        // as described in algorithm 2.3 in the paper.
        Polynomial<T> alpha(N1, _pmr), beta(N1, _pmr);

        // alpha = -firstToeplitzRow(2:N);
        std::transform(firstToeplitzRow.data() + 1, firstToeplitzRow.data() + (N1+1), alpha.data(), [](const auto& z){ return -z;});

        // beta = firstToeplitzRow(1:N1);
        std::copy(firstToeplitzRow.data(), firstToeplitzRow.data() + N1, beta.data());

        // eta and ksi are coefficients of Schur polynomials computed by Generalized Schur Algorithm.
        // heir sum gives the last column of R as shown in equation (3.1).
        // The same result can be calculated using either FFT or convolution in polynomial multiplication.
        auto [eta, ksi] = recursiveSchur(alpha, beta, N1);

        // Release the temporary space occupied by alpha and beta.
        alpha.clear();
        alpha.shrink_to_fit();
        beta.clear();
        beta.shrink_to_fit();

        SizeType ii, jj; // Loop helpers
        // Calculate the last column of R. This is conjugate of equation (3.1)
        //  matlab: psi = transpose([0 flip(eta)] + [flip(ksi) 0]);
        //          But we actually only need psi(1:N-1) because psi(N)=eta(1)=1.
        Polynomial<T> psi(N1, _pmr); // == psi except for the last element which would have been 1.
        for (ii = 1, jj = N1-1; ii < N1; ++ii, --jj) {
            psi[jj] = eta[ii] + ksi[ii-1];
        }
        psi[0] = ksi[N1-1];

        // Assume that T0 and T1 are Toeplitz matrices defined in Chapter 2.3.
        // So the goal is to calculate x = inv(M)*y = (1/Dn)*(T1' * T1 - T0 * T0')*y
        // Matrix T0 is left triangular with zero diagonal and T1 is right triangular with unit diagonal.
        // The size of both matrices is N-by-N which is not good from efficient FFT multiplication.
        // Hence, we apply FFT multiplication to (N-1)-by-(N-1) submatrices of T0 and T1.
        // The submatrix of T0 is the bottom-left corner and the submatrix is T1 is the top-right corner.
        // Dn is the last element of diagonal matrix D in Cholesky decomposition T = L*D*L'.

        // A Toeplitz matrix T can be extended into a cyclical matrix whose first column is
        // [col; 0 ; transpose(flip(row(2:end))) where
        // col is the first column of T and row is the first row of T.
        // Take FFTs of such a vector of Toeplitz matrices T0 and T0'
        // (or actually of (N-1)-by-(N-1) submatrices of T0 and T0' as described above.)

        // FFT of left triangular Toeplitz matrix T0 which has been modified so that
        // the first row and the last column (which are zeros) have been removed.
        //  Matlab: fft(psi(1:N1), 2*N1);
        Polynomial<T> fftT0 {copyPolynomial(psi, N1, 2*N1)};
        HermitianToeplitz::fftZeroTail(fftT0, log2N+1, HermitianToeplitz::Permutation::No);

        // FFT of right triangular Toeplitz matrix T0'
        //  Matlab: fft([psi(1)'; zeros(N1,1); flip(conj(psi(2:N1)))]);
        Polynomial<T> fftT0H(2*N1, _pmr);
        fftT0H[0] = std::conj(psi[0]);
        for (ii = 2*N1-1, jj = 1; jj < N1; ++jj, --ii)
            fftT0H[ii] = std::conj(psi[jj]);
        HermitianToeplitz::fft(fftT0H, log2N+1, HermitianToeplitz::Direction::ForwardFFT, HermitianToeplitz::Permutation::No);

        // FFT of right triangular Toeplitz matrix T1 which has been modified so that
        // the diagonal of ones is zeroed out, and the last row and the first column
        // (which are now zeros after the digonal is zeroed out) have been removed.
        //  Matlab: fft([psi(N1); zeros(N1,1); psi(1:N-2)]);
        Polynomial<T> fftT1(2*N1, _pmr);
        fftT1[0] = psi[N1-1];
        for (ii = N1+1, jj = 0; jj < N1-1; ++jj, ++ii)
            fftT1[ii] = psi[jj];
        HermitianToeplitz::fft(fftT1, log2N+1, HermitianToeplitz::Direction::ForwardFFT, HermitianToeplitz::Permutation::No);

        // FFT of left triangular Toeplitz matrix T1'
        //  Matlab: fft(flip(conj(psi(1:N1))), 2*N1);
        Polynomial<T> fftT1H {copyFlipConjPolynomial(psi, N1, 2*N1)};
        HermitianToeplitz::fftZeroTail(fftT1H, log2N+1, HermitianToeplitz::Permutation::No);

        // Calculate each column of x and y separately and store them in xy vector.
        // Note that xy.size() is divisible by firstToeplitzRow.size().
        // It was enforced before this function was called.
        SizeType xyBeginIndex = 0;
        while (xyBeginIndex < xy.size()) {
            // Calculate FFT of y(1:N1)
            Polynomial<T> fftY {copyPolynomial(xy.data() + xyBeginIndex, N1, 2*N1)};
            HermitianToeplitz::fftZeroTail(fftY, log2N+1, HermitianToeplitz::Permutation::No);

            // calculate T1'*y(1:N1)
            Polynomial<T> T1H_y {circularConvolution(fftT1H, fftY, log2N+1)};
            T1H_y.resize(N1); // Remove the unwanted tail.

            // Calculate FFT of y(2:N1+1)
            fftY = copyPolynomial(xy.data() + xyBeginIndex + 1, N1, 2*N1);
            HermitianToeplitz::fftZeroTail(fftY, log2N+1, HermitianToeplitz::Permutation::No);

            // Calculate T0'*y(2:N1+1) with FFT taking into account that we only use top-right corner of T0'
            Polynomial<T> T0H_y {circularConvolution(fftT0H, fftY, log2N+1)};

            // Calculate T0*(T0'*y). For that, we need fft(T0H_y).
            fftZeroTail(T0H_y, log2N+1, HermitianToeplitz::Permutation::No);

            Polynomial<T> T0_T0H_y {circularConvolution(fftT0, T0H_y, log2N+1)};
            T0_T0H_y.resize(N1); // Remove the unwanted tail.

            // Calculate T1*y(2:N1+1)
            Polynomial<T> T1_y {circularConvolution(fftT1, fftY, log2N+1)};

            // Calculate T1'*(T1*y). For that, we need fft(T1_y)
            auto fft_T1_y = T1_y;
            T1_y.resize(N1);
            fftZeroTail(fft_T1_y, log2N+1, HermitianToeplitz::Permutation::No);
            Polynomial<T> T1H_T1_y {circularConvolution(fftT1H, fft_T1_y, log2N+1)};
            T1H_T1_y.resize(N1); // Remove the unwanted tail.

            // Add back the contribution of eye(N), i.e. the unit diagonal. Now N := N1+1.
            // If we assume that P1 = eye(N) + T1, then
            // (P1'*P1)*y = eye(N)*y + T1*y(2:N) + T1'*y(1:N1) + T1'*(T1*y(1:N1))
            // The first term eye(N1)*y is already in the xy vector so we only need
            // the add term 2, 3 and 4.
            // Add the second term:
            std::transform(xy.data() + xyBeginIndex, xy.data() + (xyBeginIndex + N1), T1_y.begin(),
                        xy.data() + xyBeginIndex, std::plus<>());
            // Add up 3rd and 4th terms before adding the sum to xy.
            std::transform(T1H_y.begin(), T1H_y.end(), T1H_T1_y.begin(),
                        T1H_y.begin(), std::plus<>());
            std::transform(xy.data() + (xyBeginIndex + 1), xy.data() + (xyBeginIndex + N1 + 1), T1H_y.begin(),
                        xy.data() + (xyBeginIndex + 1), std::plus<>());

            // Subtract T0*T0'*y to get (T1'*T1 - T0*T0')*y
            std::transform(xy.data() + (xyBeginIndex + 1), xy.data() + (xyBeginIndex + N1 + 1), T0_T0H_y.begin(),
                        xy.data() + (xyBeginIndex + 1), std::minus<>());

            // The last element of diagonal matrix D (as in M = L*D*L') is needed in (2.15a)
            // Now D(N,N) = (L*D)(N,N) = (M*R)(N,N) = M(N,:)*R(:,N).
            //  Last row of M is the flipped and conjugated version of the 1st row of M.
            //  Last column of R == psi
            //   Matlab: Dn = real(conj(flip(firstToeplitzRow)) * psi); % == D(end)
            //  Note that psi(end)=psi(N) = 1. So do
            //       "real(conj(flip(firstToeplitzRow(2:end))) * psi(1:N1)) + firstToeplitzRow(1)"
            //  because polynomial psi(1:N1) is already stored.
            std::complex<T> Dn = firstToeplitzRow[0];
            for(ii = 0, jj = N1; ii < N1; ++ii, --jj)
                Dn += (std::conj(firstToeplitzRow[jj]) * psi[ii]);

            // x = x / Dn;
            T invD = 1 / std::real(Dn);
            std::transform(xy.data() + xyBeginIndex, xy.data() + (xyBeginIndex + N1 + 1),
                        xy.data() + xyBeginIndex , [invD](const std::complex<T>& x){return invD * x;});

            xyBeginIndex = xyBeginIndex + N1 + 1;
        } // while
    }

private:
    // Polymorphic memory resource for std::pmr::vector allocation.
    // It is used as the workspace for holding Polynomial objects.
    std::pmr::memory_resource* _pmr;
}; // class HermitianToeplitzSolver

} // namepace detail

// This version of the solver uses stack or static memory for storing temporary data. Heap is not used.
template <typename FlpType = double, SizeType MaxLog2N = 0>
class Solver
{
public:
    using CxType = std::complex<FlpType>;

    Solver(SizeType = 0) {}

    template <class Container>
    requires std::ranges::contiguous_range<Container>
    void solve(const Container& firstToeplitzRow, Container& xy)
    {
        // Get the underlying type (e.g., double or float)
        using T = typename std::ranges::range_value_t<Container>::value_type;
        static_assert(std::is_same_v<FlpType, T>,
                      "Container value type must be the same as the floating point type given in the 1st template argument of HermitianToeplitz::Solver class");

        // Verify that the lengths of the input containers make sense.
        auto log2N = sizeToLog2(firstToeplitzRow.size());

        if (log2N == 0) {
            throw std::domain_error("HermitianToeplitz::solver: Matrix size must be 2^n + 1 for an integer n > 1.");
        }
        else if (log2N > MaxLog2N) {
            throw std::domain_error(
                "HermitianToeplitz::solver: Matrix size must be <= 2^Log2N + 1 where Log2N is the 2nd template argument (e.g. Solver<double, Log2N>)");
        }

        // The length of xy must be a multiple of the matrix size.
        if (xy.empty() || ((xy.size() % firstToeplitzRow.size()) != 0)) {
            throw std::domain_error("HermitianToeplitz::solver: The number of elements in x and y must be divisible by the size of the matrix.");
        }

        // Solve method is not re-entrant. Throw runtime_error it is already running in another thread.
        bool solverAlreadyBusy = _busy.exchange(true);
        if (solverAlreadyBusy) {
            _busy = false;
            throw std::runtime_error("solve method is not re-entrant. Use a separate solver for each thread.");
        }

        try {
            detail::HermitianToeplitzSolver(&_arenaResource).solveHermitianToeplitz(firstToeplitzRow, xy);
            _busy = false;
        }
        catch(...) {
            _busy = false;
            std::rethrow_exception(std::current_exception());
        }
    } // Solve

protected:
    static constexpr SizeType _numArenas = 30;  // Schur algorithm needs this many arenas for work space.
    static constexpr SizeType _arenaSize = 2 * (SizeType(1) << MaxLog2N) * sizeof(CxType);

    MultiArena::UnsynchronizedArenaResource<_numArenas, _arenaSize> _arenaResource;

    // An atomic flag to detect simultaneous calls from different threads
    std::atomic<bool> _busy = false;
};


// This version of the solver uses heap for storing temporary data.
// New allocations from the heap are made only if the size of the matrix changes
// compared to the previous call.
template <typename FlpType>
class Solver<FlpType, 0>
{
public:
    using CxType = std::complex<FlpType>;

     Solver(SizeType guessLog2N = 0) {
         if (guessLog2N > 0) {
             _log2N = guessLog2N;
             _arenaSize = 2 * (SizeType(1) << _log2N) * sizeof(CxType);
             _arenaResource = MultiArena::UnsynchronizedArenaResource(_numArenas, _arenaSize);
         }
    }

    template <class Container>
    requires std::ranges::contiguous_range<Container>
    void solve(const Container& firstToeplitzRow, Container& xy)
    {
        // Get the underlying type (e.g., double or float)
        using T = typename std::ranges::range_value_t<Container>::value_type;
        static_assert(std::is_same_v<FlpType, T>,
                      "Container value type must be the same as the floating point type given in the 1st template parameter of HermitianToeplitz::Solver class");

        // Verify that the lengths of the input containers make sense.
        auto log2N = sizeToLog2(firstToeplitzRow.size());
        if (log2N == 0) {
            throw std::domain_error("HermitianToeplitz::solver: Matrix size must be 2^n + 1 for an integer n > 1.");
        }

        // The length of xy must be a multiple of the matrix size.
        if (xy.empty() || ((xy.size() % firstToeplitzRow.size()) != 0)) {
            throw std::domain_error("HermitianToeplitz::solver: The number of elements in x and y must be divisible by the size of the matrix.");
        }

        // Solve method is not re-entrant. Throw runtime_error it is already running in another thread.
        bool solverAlreadyBusy = _busy.exchange(true);
        if (solverAlreadyBusy) {
            _busy = false;
            throw std::runtime_error("solve method is not re-entrant. Use a separate solver for each thread.");
        }

        // Can we reuse the temporary storage from the previous call?
        if (log2N > _log2N) { // No, make a new memory resource.
             _log2N = log2N;
             _arenaSize = 2 * (SizeType(1) << _log2N) * sizeof(CxType);
             _arenaResource = MultiArena::UnsynchronizedArenaResource(_numArenas, _arenaSize);
        }

        try {
            detail::HermitianToeplitzSolver(&_arenaResource).solveHermitianToeplitz(firstToeplitzRow, xy);
            _busy = false;
        }
        catch(...) {
            _busy = false;
            std::rethrow_exception(std::current_exception());
        }
    } // Solve

protected:
    static constexpr SizeType _numArenas = 30; // Schur algorithm needs this many arenas for work space.
    SizeType _log2N = 0;  // == log2(N - 1) where N = 2^n+1 is the matrix size.
    SizeType _arenaSize = 0;  // Each arena in the allocator is this big.

    MultiArena::UnsynchronizedArenaResource<> _arenaResource {MultiArena::UnsynchronizedArenaResource(_numArenas, 0)};

    // An atomic flag to detect simultaneous calls from different threads
    std::atomic<bool> _busy = false;
};

}  // namespace HermitianToeplitz

#endif // HERMITIANTOEPLITZSOLVER_H