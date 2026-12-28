#include <iostream>
#include <complex>
#include <span>
#include <cassert>
#include <format>
#include <chrono>

#include <HermitianToeplitzSolver.h>

/* This set of examples demonstrates how to use HermitianToeplitz solver
 * when the input/output data and the workspace in the solver are living in
 * memory which has been reserved statically as zero-initialized data and
 * referenced with std::span. No memory is allocated from the heap.
 */

using FlpType = double;
using CxType = std::complex<FlpType>;
using CxSpan = std::span<CxType>;

// Reserve buffer for input and output data.
// To do that, we must first know how maximum allowed size of the Toeplitz matrix (T).
// The algorithm requires that size is of form 2^n + 1 for an integer n > 0.
// That is, MaximumLog2N = log2(MaximumMatrixSize - 1).
constexpr uint32_t MaximumLog2N = 20;
constexpr uint32_t MaximumMatrixSize = (uint32_t(1) << MaximumLog2N) + 1;

// The maximum number of columns and x and y matrices in equation T*x = y
constexpr uint32_t MaximumColumns = 16;

// Buffer for the first row of the Toepliz matrix
CxType firstToeplitzRow_Buffer[MaximumMatrixSize] = {};

// Buffers for x and y
CxType x_Buffer[MaximumMatrixSize * MaximumColumns] = {};
CxType y_Buffer[MaximumMatrixSize * MaximumColumns] = {};

// workspace for test data generator
CxType dataGenerator_Buffer[4 * MaximumMatrixSize] = {};

// Solver object, containing all workspace needed.
// The size of the matrix T can be 2^n + 1 for any n = 1...MaximumLog2N.
// All the examples below will use this solver.
HermitianToeplitz::Solver<FlpType, MaximumLog2N> solver;

// Functions defined in helpers.cc
// Calling this function will dissuade the compiler from optimizing everything away.
void doNothing(void *, unsigned = 0);

#define assertm(expression, msg) assert((void(msg), expression))

#ifndef NDEBUG
    using HermitianToeplitz::operator<<;  // Pretty print complex containers
#endif

/* Makes a test problem T*x = y, where
 *  T is a hermitian matrix of size matrixSize-by-matrixSize, where matrixSize = 2^n + 1 for some n > 1,
 *  x is a complex matrix of matrixSize-by-numColumns. This is the desired solution of the problem.
 *  y is a complex matrix of matrixSize-by-numColumns. This is the right-hand side of the problem.
 * Only the first row of T needs to be calculated.
 *
 * The output is given as a three-element tuple:
 *  <1> The first row of T as a span of length matrixSize
 *  <2> Matrix x as a single matrixSize*numColumns span. Indices 0...matrixSize-1 contain the first column and so on.
 *  <3> Matrix y as a single matrixSize*numColumns span. Indices 0...matrixSize-1 contain the first column and so on.
 */
std::tuple<CxSpan, CxSpan, CxSpan> makeTestDataForToeplitzSolver(unsigned matrixSize, unsigned numColumns)
{
    // Our test problem is to generate a toeplitz matrix equation which estimates channel impulse responses
    // of numColumns receiver antennas assuming that the contents of the transmitted reference signal
    // is known. So the length of each impulse response is matrixSize.
    // First, assign shortcuts to the arguments.
    const auto N = matrixSize;
    const auto K = numColumns;

    assertm(N > 2, "The matrix size must be 2^n + 1 for some n > 0");
    assertm(K > 0, "numColumns must be positive");

    // The matrix size must 2^n + 1 for some n > 0
    int log2N;
    double mant = std::frexp(double(N-1), &log2N);

#ifdef NDEBUG
    (void)mant; // Appease the compiler
#else
    assertm(mant == 0.5, "The matrix size must be 2^n + 1 for some n > 0");
#endif
    log2N = log2N - 1; // Now N-1 == 2^log2N

    // Output arrays
    CxSpan firstToeplitzRow(firstToeplitzRow_Buffer, N);
    CxSpan x(x_Buffer, N * K);
    CxSpan y(y_Buffer, N * K);

    // Assume that the reference signal is a(1:M), the channel impulse responses are x(1:N,1:K)
    //   and the received signals at each K antennas are r(1:M+N-1, 1:K). This maps into a system
    // of linear equations A*x = r, where A is a (M+N-1)-by-N matrix with shifted columns like so:
    //
    //     [a_1     0            0       ]
    //     [a_2     a_1          0       ]
    //     [a_3     a_2          0       ]
    //     [...     ...          ...     ]
    // A = [a_(M-1) a_(M-2) ...  a_1     ]
    //     [a_M     a_(M-1)      :
    //     [0       a_M          :       ]
    //     [...     ...          a_(M-1) ]
    //     [0        0           a_M     ]
    //  (The last N-1 elements of the first column are zeros)
    //
    // Now the goal is to solve problem A'*A*x = A'*r, where A'*A := T is a N-by-N Toeplitz matrix
    // and A'*r := y is a N-by-K right-hand matrix.

    // First, let's fix length M of the reference signal and generate dummy reference data.
    // The input impulse is of length M, followed by N-1 zeros.
    unsigned ii, jj, kk, nn; // Loop variables
    unsigned M = 3 * (N-1);
    CxSpan a(dataGenerator_Buffer, M+N-1); // The first column of matrix A. The length is  M+N-1 = 4*(N-1) = 2^(n+2).

    // Reset everything first to get rid of old garbage in the buffers.
    std::fill(firstToeplitzRow.begin(), firstToeplitzRow.end(), CxType{});
    std::fill(x.begin(), x.end(), CxType{});
    std::fill(y.begin(), y.end(), CxType{});
    std::fill(a.begin(), a.end(), CxType{});

    for (ii = 1; ii <= M; ++ii) {
        // Matlab: a(ii) = ii + 1i*(M - ii)*(-2)^mod(ii,2);
        a[ii-1] = CxType(ii, (M - ii)*((ii % 2 == 0) ? 1. : -2.));
    }

    // Let's generate the first row of T = A'*A using the reference signal vector a.
    // Note that this could also be done efficiently using FFT because A is a circular matrix
    // which has M + N - 1 = 4*(N-1) = 2^(n+2) rows.
    for (nn = 0; nn < N; ++nn) {
        ii = nn;
        CxType val{};
        for (jj = 0; jj < M; ++jj, ++ii) {
            val = val + std::conj(a[ii]) * a[jj];
        }
        firstToeplitzRow[nn] = val;
    }

    // Generate dummy N-by-K matrix x for equation T*x = y.
    // Matrix x contains impulse responses for each K antenna.
    // Element (n,k) will be at vector index k*N + n, 0 <= n <= N-1, 0 <= k <= K-1
    ii = 0;
    for (kk=0; kk < K; ++kk) {
        for (nn = 0; nn < N; ++nn) {
            auto val = CxType(((nn % 2) ? -1. : 1.)*(4*(N-1) - nn - 1.), (((nn+kk) % 2) ? -1. : 1)*(kk+1));
            x[ii++] = val;
        }
    }

    // Now that we know the first row of Toeplitz matrix T and we also know x,
    // we can generate the right-hand side of the equation T*x = y.
    // The size of matrix y is N-by-K.
    // Element (n,k) will be at vector index k*N + n, 0 <= n <= N-1, 0 <= k <= K-1
    for (kk=0; kk < K; ++kk) {
        for (nn=0; nn < N; ++nn) {
            CxType val{};
            for (ii = 0, jj = nn; jj < N ; ++jj, ++ii) {
                val = val + firstToeplitzRow[ii] * x[kk * N + jj];
            }

            for (ii = nn, jj=0; jj < nn ; ++jj, --ii) {
                val = val +  conj(firstToeplitzRow[ii]) * x[kk * N + jj];
            }
            y[kk * N + nn] = val;
        }
    }
    return {firstToeplitzRow, x, y};
}

void runTest1()
{

    // Example 1: Solve a toy problem and verify the result
    std::cout << "\n*** Example NoHeap.1 *** Solve a toy problem which uses heap and verify the result.\n";
    // Set the dimensions for the problem T*x = y.
    // T is a matrixSize-by-matrixSize hermitian Toeplitz matrix defined by its first row.
    // x is a matrixSize-by-numColumns matrix to be solved.
    // y is a matrixSize-by-numColumns matrix which is known.

    // The matrix size must be N=2^n + 1 for integer n > 0. So log2N=log2(N-1)
    uint32_t log2N = std::is_same_v<FlpType, double> ? 10 : 5; // The matrix size must be N=2^n + 1 for integer n > 0. So log2N=log2(N-1)
    uint32_t matrixSize = (1u << log2N) + 1; // The matrix size must be 2^n + 1 for integer n > 0
    uint32_t numColumns = MaximumColumns;

    std::cout << "  Solve T*x=y, where the size of matrix T = " << matrixSize << " and x and y have " << numColumns << " columns\n";
    // Make test data.
    // The output is given as a three-element tuple:
    //  <1> The first row of T as a vector of length matrixSize
    //  <2> Matrix x as a single matrixSize*numColumns vector. Indices 0...matrixSize-1 contain the first column and so on.
    //  <3> Matrix y as a single matrixSize*numColumns vector. Indices 0...matrixSize-1 contain the first column and so on.
    auto [firstToeplitzRow, x, y] = makeTestDataForToeplitzSolver(matrixSize, numColumns);

    bool testFailed = false;

    // Solve x from T*x = y and replace the contents of y with x.
    // if you want to keep the original y, make a copy before calling the solver.
    try {
        solver.solve(firstToeplitzRow, y);
    }
    catch (const std::domain_error& e) {
        std::cerr << "  !!! std::domain_error: " << e.what() << "\n";
        testFailed = true;
    }

    if (!testFailed) {
        // Calculate relative difference between the known and estimated matrices.
        // The measure of error is Frobenius norm of x-y with matrices
        // x (i.e. the true value) and y (the calculated value).

        // Calculate Frobenius norm of the error.
        double frobeniusNormDiff = std::transform_reduce(
            x.begin(), x.end(), y.begin(), 0.0, std::plus<>(),
            [](CxType a, CxType b){ CxType d = b-a; return std::real(d * std::conj(d)); });
        frobeniusNormDiff = std::sqrt(frobeniusNormDiff);

        // Calculate Frobenius norm of the true value.
        double frobeniusNormX = std::transform_reduce(
            x.begin(), x.end(),0.0, std::plus<>(),
            [](CxType a){ return std::real(a * std::conj(a)); });
        frobeniusNormX = std::sqrt(frobeniusNormX);

        double relErr = frobeniusNormDiff / frobeniusNormX;
        std::cout << "  Relative error between known and estimated solutions = " << relErr << "\n";
        if (relErr > 1e-3)
            testFailed = true;
    }
    if (testFailed)
        std::cout << "   !!! Test failed !!!\n";
    else
        std::cout << "   *** Test passed ***\n";
}


void runTest2()
{
    std::cout << "\n*** Example NoHeap.2 *** Demonstrate exceptions.\n";

    uint32_t matrixSize = (1u << 10) + 1;
    uint32_t numColumns = 2;

    // Generate the first row of Toeplitz matrix T and matrices x and y for problem T*x = y
    auto [firstToeplitzRow, x, y] = makeTestDataForToeplitzSolver(matrixSize, numColumns);

    auto yCopy = y;
    auto firstToeplitzRowCopy = firstToeplitzRow;

    int numSuccessfulTests = 1;

    // There are four possible reasons why the solver throws std::domain_error.
    // 1. The matrix T is not positive definite
    // 2. The sizes of matrices T and y are not compatible.
    // 3. The size of the matrix is not of the form 2^n + 1 for n > 0.
    // 4. The size of the matrix is larger than the maximum possible matrix size for a non-heap solver.
    //    The maximum size is 2^MaximumLog2N + 1, where MaximumLog2N is the second template argument of the solver type.

    // First, verify that the solver does not throw an error when nothing is wrong.
    try {
        solver.solve(firstToeplitzRow, y);
    }
    catch (const std::exception& e) {
        std::cerr << "  !!! An unexpected exception detected !!! ("<<e.what() << ")\n";
        numSuccessfulTests = numSuccessfulTests - 1;
    }

    // Restore the data and set the diagonal of the Toeplitz matrix (i.e. the first element of the first row)
    // into a small value to make the matrix non-positive definite.
    y = yCopy;
    auto origDiagonal = firstToeplitzRow[0];
    firstToeplitzRow[0] = FlpType(1e-3) * firstToeplitzRow[0];
    try {
        solver.solve(firstToeplitzRow, y);
    }
    catch (const std::domain_error& e) {
        std::cout << "  1. Caught std::domain_error('" << e.what() << "') as expected.\n\n";
        numSuccessfulTests = numSuccessfulTests + 1;
    }
    firstToeplitzRow[0] = origDiagonal;

    // Shrink the y-matrix by one element.
    // Now the sizes of matrix T and y are not compatible anymore.
    // y.resize(y.size() - 1);
    y = CxSpan(yCopy.data(), yCopy.size() - 1);
    try {
        solver.solve(firstToeplitzRow, y);
    }
    catch (const std::domain_error& e) {
        std::cout << "  2. Caught std::domain_error('" << e.what() << "') as expected.\n\n";
        numSuccessfulTests = numSuccessfulTests + 1;
    }

    // Shrink both matrix T and y so that the size of the system is not 2^n+1 anymore.
    // The solver should detect it.
    y = CxSpan(yCopy.data(), yCopy.size() - numColumns);
    firstToeplitzRow = CxSpan(firstToeplitzRowCopy.data(), firstToeplitzRowCopy.size()-1);
    try {
        solver.solve(firstToeplitzRow, y);
    }
    catch (const std::domain_error& e) {
        std::cout << "  3. Caught std::domain_error('" << e.what() << "') as expected.\n\n";
        numSuccessfulTests = numSuccessfulTests + 1;
    }

    // Check that a too large matrix size is detected.
    firstToeplitzRow =CxSpan(firstToeplitzRowCopy.data(), 65);
    y = CxSpan(yCopy.data(), 65);
    try {
        // Define a very small solver whose maximum matrix size is 2^4+1 = 17
        HermitianToeplitz::Solver<FlpType, 5> verySmallSolver;
        verySmallSolver.solve(firstToeplitzRow, y);
    }
    catch (const std::domain_error& e) {
        std::cout << "  4. Caught std::domain_error('" << e.what() << "') as expected.\n\n";
        numSuccessfulTests = numSuccessfulTests + 1;
    }

    if (numSuccessfulTests < 5)
        std::cerr << "   !!! The number of success full tests is " << numSuccessfulTests << ". 5 was expected.\n";
    else
        std::cout << "   *** Test passed ***\n";
}

void runTest3()
{
    std::cout << "\n*** Example NoHeap.3 *** Measure the speed of the solver.\n";

    uint32_t minLog2MatrixSize = 2, maxLog2MatrixSize = MaximumLog2N; // 2-base logarithms of Min and max sizes of matrix T
    uint32_t numColumns = MaximumColumns / 2; // Number of columns in x and y in problem T*x = y
    double minRunTimeSec = 1; // Run the solver for each matrix size at least this many seconds.

    std::cout << "  Calculating T*x=y with matrix sizes [2^"<<minLog2MatrixSize<<"+1 ... 2^"<<maxLog2MatrixSize<<"+1]. "
              << "x and y have "<<numColumns<<" columns.\n";

    for (auto log2MatrixSize = minLog2MatrixSize; log2MatrixSize <= maxLog2MatrixSize; ++log2MatrixSize) {
        uint32_t matrixSize = (1u << log2MatrixSize) + 1; // The matrix size must be 2^n + 1 for integer n > 0

        // Make the first row of hermitian matrix T
        CxSpan firstToeplitzRow(firstToeplitzRow_Buffer, matrixSize);
        firstToeplitzRow[0] = std::sqrt(FlpType(matrixSize)); // Set the diagonal large enough to ensure positive definiteness.
        for (uint32_t ii = 1; ii < matrixSize; ++ii) {
            firstToeplitzRow[ii] = std::polar(FlpType(1)/(ii+1), FlpType(2*std::numbers::pi/matrixSize)*ii);
        }

        // Make the dummy data for matrix y, i.e. the right-hand side of T*x=y
        CxSpan y(y_Buffer, matrixSize * numColumns);
        uint32_t ii = 0;
        FlpType coeff = 1.0 / matrixSize;
        for(uint32_t kk = 0; kk < numColumns; ++kk) {
            for (uint32_t nn = 1; nn < matrixSize; ++nn) {
                y[ii] = CxType{coeff*(ii+1), -coeff*ii};
                ++ii;
            }
        }

        // Make a copy of y into x-buffer which is now referred by yCopy.
        CxSpan yCopy(x_Buffer, matrixSize * numColumns);
        std::copy(y.begin(), y.end(), yCopy.begin());

        std::cout << "    Matrix size = " << matrixSize << ": " << std::flush;
        // Run the solver for at least minRunTimeSec seconds
        std::chrono::time_point<std::chrono::system_clock> startTime, endTime;
        double timeSpent = 0;
        uint32_t count = 0;
        startTime = std::chrono::high_resolution_clock::now();
        while (timeSpent < minRunTimeSec) {
            // Solve T*x=y and overwrite y with x
            solver.solve(firstToeplitzRow, y);
            doNothing(y.data(), count); // make sure that the optimizer does not optimize everything away.

            endTime = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> diff = endTime - startTime;
            timeSpent = diff.count();
            ++count;
            // Restore the data in y as it was overwritten in solver.
            std::copy(yCopy.begin(), yCopy.end(), y.begin());
        }
        double timePerCall = timeSpent / count;
        std::cout << "time/call = " << timePerCall << " seconds\n";
    }
    std::cout << "   *** Test passed ***\n";
}

int main()
{
    runTest1();
    runTest2();
    runTest3();
}