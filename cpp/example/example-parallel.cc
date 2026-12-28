#include <iostream>
#include <complex>
#include <vector>
#include <cassert>
#include <format>
#include <chrono>

#include <HermitianToeplitzSolver.h>

#include <ThreadPool.h>

/* This set of examples demonstrates how to use HermitianToeplitz solver
 * when the input/output data and the workspace in the solver are living in
 * memory which has been allocated from heap.
 */

using CxType = std::complex<double>;
using CxVector = std::vector<CxType>;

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
 *  <1> The first row of T as a vector of length matrixSize
 *  <2> Matrix x as a single matrixSize*numColumns vector. Indices 0...matrixSize-1 contain the first column and so on.
 *  <3> Matrix y as a single matrixSize*numColumns vector. Indices 0...matrixSize-1 contain the first column and so on.
 */
std::tuple<CxVector, CxVector, CxVector> makeTestDataForToeplitzSolver(unsigned matrixSize, unsigned numColumns)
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
    CxVector firstToeplitzRow(N), x(N * K), y(N * K);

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
    CxVector a(M+N-1); // The first column of matrix A. The length is  M+N-1 = 4*(N-1) = 2^(n+2).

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
    std::cout << "\n*** Example Parallel.1 *** Show how the solver can be run in multiple threads. \n";

    // Set the dimensions for the problem T*x = y.
    // T is a matrixSize-by-matrixSize hermitian Toeplitz matrix defined by its first row.
    // x is a matrixSize-by-numColumns matrix to be solved.
    // y is a matrixSize-by-numColumns matrix which is known.
    uint32_t log2N = 12; // The matrix size must be N=2^n + 1 for integer n > 0. So log2N=log2(N-1)
    uint32_t matrixSize = (1u << log2N) + 1; // The matrix size must be 2^n + 1 for integer n > 0
    uint32_t numColumns = 16;

    // Make two sets of test data.
    auto [firstToeplitzRow1, x1, y1] = makeTestDataForToeplitzSolver(matrixSize, numColumns);
    auto [firstToeplitzRow2, x2, y2] = makeTestDataForToeplitzSolver((matrixSize-1)/2 + 1, numColumns-1);

    bool testFailed = false;

    // Make two threads and two separate solvers.
    // Note that the solver is not re-entrant so you can not call solve() method of a single
    // solver simultaneously from two different threads.
    ThreadPool<2> threadPool;
    HermitianToeplitz::Solver<double> solver[2];

    // Define a lambda which connects a solver a thread.
    auto work = [&]<class T>(const T& row, T& xy, unsigned id){solver[id].solve(row, xy);};

    // Assign work for both threads
    threadPool.function[0] = std::bind(work, std::cref(firstToeplitzRow1), std::ref(y1), 0);
    threadPool.function[1] = std::bind(work, std::cref(firstToeplitzRow2), std::ref(y2), 1);

    try {
        // Solve x from T*x = y and replace the contents of y with x in parallel from both problems.
        threadPool.run();
    }
    catch (const std::exception& e) {
        std::cerr << "  !!! Unexpected std::exception(" << e.what() << ")\n";
        // Show which threads have exception flags raised.
        std::cout << "  Thread exception status: { ";
        for (unsigned i = 0; i < threadPool.numThreads(); ++i)
            std::cout << bool(threadPool.exceptionPtr[i]) << " ";
        std::cout << "}\n";
        testFailed = true;
    }

    if (!testFailed) {
        // Calculate relative difference between the known and estimated matrices.
        // The measure of error is Frobenius norm of x-y with matrices
        // x (i.e. the true value) and y (the calculated value).

        // Calculate Frobenius norm of the error.
        auto relativeError = [](const auto& x, const auto&y) -> double {
            double frobeniusNormDiff = 0;
            frobeniusNormDiff += std::transform_reduce(
                x.begin(), x.end(), y.begin(), 0.0, std::plus<>(),
                [](CxType a, CxType b){ CxType d = b-a; return std::real(d * std::conj(d)); });

            frobeniusNormDiff = std::sqrt(frobeniusNormDiff);

            // Calculate Frobenius norm of the true value.
            double frobeniusNormX = std::transform_reduce(
                x.begin(), x.end(),0.0, std::plus<>(),
                [](CxType a){ return std::real(a * std::conj(a)); });

            frobeniusNormX = std::sqrt(frobeniusNormX);

            return(frobeniusNormDiff / frobeniusNormX);
        };

        double relErr;
        relErr = relativeError(x1, y1);
        std::cout << "  Job #1: Relative error between known and estimated solutions = " << relErr << "\n";
        if (relErr > 1e-3)
            testFailed = true;

        relErr = relativeError(x2, y2);
        std::cout << "  Job #2: Relative error between known and estimated solutions = " << relErr << "\n";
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
    std::cout << "\n*** Example Parallel.2 *** Demonstrate exceptions.\n";

    // Set the dimensions for the problem T*x = y.
    // T is a matrixSize-by-matrixSize hermitian Toeplitz matrix defined by its first row.
    // x is a matrixSize-by-numColumns matrix to be solved.
    // y is a matrixSize-by-numColumns matrix which is known.
    uint32_t log2N = 12; // The matrix size must be N=2^n + 1 for integer n > 0. So log2N=log2(N-1)
    uint32_t matrixSize = (1u << log2N) + 1; // The matrix size must be 2^n + 1 for integer n > 0
    uint32_t numColumns = 16;

    // Make two sets of test data.
    auto [firstToeplitzRow1, x1, y1] = makeTestDataForToeplitzSolver(matrixSize, numColumns);
    auto [firstToeplitzRow2, x2, y2] = makeTestDataForToeplitzSolver((matrixSize-1)/2 + 1, numColumns-1);

    int numSuccessfulTests = 0;

    // Make just one solver for both threads.
    // Note that the solver is not re-entrant so you can not call solve() method of a single
    // solver simultaneously from two different threads.
    ThreadPool<2> threadPool;
    HermitianToeplitz::Solver<double> solver1;

    // Define a lambda which always uses the same solver object.
    auto work1 = [&]<class T>(const T& row, T& xy){solver1.solve(row, xy);};

    // Assign work for both threads using the same solver object.
    // This should end up throwing std::runtime_error.
    threadPool.function[0] = std::bind(work1, std::cref(firstToeplitzRow1), std::ref(y1));
    threadPool.function[1] = std::bind(work1, std::cref(firstToeplitzRow2), std::ref(y2));

    try {
        // Expect an error because solve() is not re-entrant.
        threadPool.run();
    }
    catch (const std::runtime_error& e) {
        std::cerr << "  As expected: std::runtime_error(" << e.what() << ")\n";
        // Show which threads have exception flags raised.
        std::cout << "  Thread exception status: { ";
        for (unsigned i = 0; i < threadPool.numThreads(); ++i)
            std::cout << bool(threadPool.exceptionPtr[i]) << " ";
        std::cout << "}\n";

        numSuccessfulTests++;
    }

    std::cout << "\n";

    // Make a second solver and corresponding lambda
    HermitianToeplitz::Solver<double> solver2;
    auto work2 = [&]<class T>(const T& row, T& xy){solver2.solve(row, xy);};

    // Assign work for both threads using the same solver object.
    threadPool.function[0] = std::bind(work1, std::cref(firstToeplitzRow1), std::ref(y1));
    threadPool.function[1] = std::bind(work1, std::cref(firstToeplitzRow2), std::ref(y2));

    // Make the second Toeplitz matrix non-positive definite and expect an exception from the thread pool
    // This should end up throwing std::domain_error by the second thread in threadPool.function[1].
    firstToeplitzRow2[0] = 1;
    // Assign work for both threads using the same solver object.
    threadPool.function[0] = std::bind(work1, std::cref(firstToeplitzRow1), std::ref(y1));
    threadPool.function[1] = std::bind(work2, std::cref(firstToeplitzRow2), std::ref(y2));

    try {
        // Expect an error because solve() is not re-entrant.
        threadPool.run();
    }
    catch (const std::domain_error& e) {
        std::cerr << "  As expected: std::domain_error(" << e.what() << ")\n";
        // Show which threads have exception flags raised.
        std::cout << "  Thread exception status: { ";
        for (unsigned i = 0; i < threadPool.numThreads(); ++i)
            std::cout << bool(threadPool.exceptionPtr[i]) << " ";
        std::cout << "}\n";

        // Expect that the second thread throws.
        if (!(threadPool.exceptionPtr[0]) && (threadPool.exceptionPtr[1]))
            numSuccessfulTests++;
    }


    if (numSuccessfulTests < 2)
        std::cerr << "   !!! The number of success full tests is " << numSuccessfulTests << ". 2 was expected.\n";
    else
        std::cout << "   *** Test passed ***\n";
}

void runTest3()
{
    std::cout << "\n*** Example Parallel.3 *** Measure the speed of parallel solvers.\n";

    uint32_t minLog2MatrixSize = 8, maxLog2MatrixSize = 16; // 2-base logarithms of Min and max sizes of matrix T
    uint32_t numColumns = 8; // Number of columns in x and y in problem T*x = y
    double minRunTimeSec = 2; // Run the solver for each matrix size at least this many seconds.

    constexpr unsigned numParallelSolvers = 4;

    // Initialize the solvers
    HermitianToeplitz::Solver<double> singleSolver; // This will run alone.
    HermitianToeplitz::Solver<double> threadSolver[numParallelSolvers]; // These will run in parallel in threadPool.
    ThreadPool<numParallelSolvers> threadPool;

    for (auto log2MatrixSize = minLog2MatrixSize; log2MatrixSize <= maxLog2MatrixSize; ++log2MatrixSize) {
        uint32_t matrixSize = (1u << log2MatrixSize) + 1; // The matrix size must be 2^n + 1 for integer n > 0

        // Make the first row of hermitian matrix T
        CxVector firstToeplitzRow(matrixSize);
        firstToeplitzRow[0] = std::sqrt(double(matrixSize)); // Set the diagonal large enough to ensure positive definiteness.
        for (uint32_t ii = 1; ii < matrixSize; ++ii) {
            firstToeplitzRow[ii] = std::polar(double(1)/(ii+1), double(2*std::numbers::pi/matrixSize)*ii);
        }

        // Make the dummy data for matrix y, i.e. the right-hand side of T*x=y
        CxVector yOrig(matrixSize * numColumns);
        uint32_t ii = 0;
        double coeff = 1.0 / matrixSize;
        for(uint32_t kk = 0; kk < numColumns; ++kk) {
            for (uint32_t nn = 1; nn < matrixSize; ++nn) {
                yOrig[ii] = CxType{coeff*(ii+1), -coeff*ii};
                ++ii;
            }
        }

        CxVector y;
        CxVector yy[numParallelSolvers];

        std::cout << "    Matrix size = " << matrixSize << ":\n";
        // Run a single solver for at least minRunTimeSec seconds
        std::chrono::time_point<std::chrono::system_clock> startTime, endTime;

        double timePerCallSingle, timePerCallMany;

        // Measure performance of a single solver
        {
            double timeSpent = 0;
            uint32_t count = 0;
            startTime = std::chrono::high_resolution_clock::now();
            while (timeSpent < minRunTimeSec) {
                doNothing(y.data(), count); // make sure that the optimizer does not optimize everything away.
                y = yOrig;
                singleSolver.solve(firstToeplitzRow, y);

                endTime = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double> diff = endTime - startTime;
                timeSpent = diff.count();
                ++count;
            }
            timePerCallSingle = timeSpent / count;
            std::cout << "      time/call (sec): Single solver = " << timePerCallSingle;
        }

        // Measure performance of numParallelSolvers solvers running in parallel.
        {
            // Work to do for thread id.
            auto workFor = [&](unsigned id){threadSolver[id].solve(firstToeplitzRow, yy[id]);};
            double timeSpent = 0;
            uint32_t count = 0;
            startTime = std::chrono::high_resolution_clock::now();
            while (timeSpent < minRunTimeSec) {
                for (unsigned id = 0; id < numParallelSolvers; ++id) {
                    doNothing(yy[id].data(), count); // make sure that the optimizer does not optimize everything away.
                    yy[id] = yOrig;
                    threadPool.function[id] = std::bind(workFor, id);
                }

                try {
                    threadPool.run();
                }
                catch(const std::exception& e) {
                    std::cout << " EXCEPTION !!! " << e.what() << "\n";
                    std::cout << "  Thread exceptions: { ";
                    for (unsigned i = 0; i < threadPool.numThreads(); ++i)
                        std::cout << bool(threadPool.exceptionPtr[i]) << " ";
                    std::cout << "}\n";
                    std::cout << "!!! TEST FAILED\n";
                    return;
                }

                endTime = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double> diff = endTime - startTime;
                timeSpent = diff.count();
                ++count;
            }
            timePerCallMany = timeSpent / count;
            std::cout <<  ", " << numParallelSolvers << " solvers = " << timePerCallMany;
        }
        std::cout << ", time ratio = " << (timePerCallMany / timePerCallSingle) << "\n";

        // Verify that evey thread gave the same answer and the output is not the same as the input.
        for (unsigned jj = 0; jj < threadPool.numThreads(); ++jj) {
            for (unsigned ii = 0; ii < y.size(); ++ii)
                if ((yy[jj][ii] != y[ii]) || (yy[jj][ii] == yOrig[ii])) {
                    std::cout << "ERROR at index [" << jj << "," << ii << "]\n";
                    std::cout << "!!! TEST FAILED\n";
                    return;
                }
        }
    } // for
    std::cout << "   *** Test passed ***\n";
}

int main()
{
    runTest1();
    runTest2();
    runTest3();
}