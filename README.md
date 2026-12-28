# Superfast solver for positive definite complex Hermitian Toeplitz Systems

HermitianToeplitz is a superfast $O(n \log_2^2 n)$ solver for complex [positive definite](https://en.wikipedia.org/wiki/Definite_matrix) [Hermitian](https://en.wikipedia.org/wiki/Hermitian_matrix) [Toeplitz](https://en.wikipedia.org/wiki/Toeplitz_matrix) systems.
More precisely, it solves matrix $\mathbf{x}$ in linear system

$$\mathbf{T}\mathbf{x} = \left(
 \begin{matrix}
 a_{0} & a_{1} &  a_{2} & \cdots & a_{N} \\
 a_{1}^* & a_{0} &  a_{1} & \cdots & a_{N-1} \\
  \vdots & \ddots  & \ddots & \ddots  & \vdots \\
 a_{N}^* & a_{N-1}^* & a_{N-2}^* & \cdots & a_{0}
 \end{matrix}\right) 
 \left(
 \begin{matrix} 
 x_{0,1} & \cdots & x_{0,k} \\
 \vdots & \ddots & \vdots \\
 x_{N,1} & \cdots & x_{N,k} 
 \end{matrix}\right) =
 \left( 
 \begin{matrix} 
 y_{0,1} & \cdots & y_{0,k} \\
 \vdots & \ddots & \vdots \\
 y_{N,1} & \cdots & y_{N,k} 
 \end{matrix}\right) = \mathbf{y}$$ 

where $N=2^n$ for some $n>0$ and $k>0$ and matrices $\mathbf{T}$ and $\mathbf{y}$ are known.

The solver uses Generalized Schur Algorithm which is based on FFT and hence imposes a restriction on the size of matrix $\mathbf{T}$.
The size must be $(N+1) \times (N+1)$ where $N=2^n$ for some $n>0$.  The size of $\mathbf{x}$ and $\mathbf{y}$ is $(N+1) \times k$.

This restriction on the size of the system is not as severe as it may seem. For example, in the examples below we will apply the solver to estimate coefficients of the channel impulse response for $k$ receiver antennas assuming that the transmitted reference signal is known. The length of the estimated impulse response vectors will be $N+1$. It does not matter if it is 'too long' as it can always be cut shorter if needed.

The code is given in Matlab / Octave and C++20. 
Matlab and Octave versions are mutually compatible but the code in [matlab](matlab/) and [octave](octave/) folders are optimized for each tool. Running Matlab code in Octave or vice versa is somewhat slower than running its own code.
C++ code uses C++20 features extensively.

The theory behind the code is beautifully explained in paper [The Generalized Schur Algorithm for the Superfast Solution of Toeplitz Systems](theory/GeneralizedSchurAlgorithm.pdf) by Ammar and Gragg. If you want to understand the details of the code, you should read the paper first.

## Matlab and Octave

Assume we are given the first row of the Toeplitz matrix $\mathbf{T}$ and the entire matrix $\mathbf{y}$, and we want to solve $\mathbf{x} = \mathbf{T}^{-1}\mathbf{y}$. The code below calculates the same result with two different solvers.
```matlab
    x1 = toeplitz(firstToeplitzRow) \ y;        % Use internal solver
    x2 = solveToeplitz(firstToeplitzRow, y);    % use Schur algorithm
```

The speeds of Matlab's internal and Schur solvers can be compared with function [testToeplitzSolver](octave/testToeplitzSolver.m). For example
```matlab
n=12; k=8; [timeRatio, schurTime, matlabTime] = testToeplitzSolver(2^n+1, k)
```
gives output
```
Making test data for T*x = y with 8193 rows and 8 columns in x and y...
Measuring Schur solver ...
  --> schur takes 0.14091 sec / solution. Frobenius norm of relative error = 2.2314e-08
Measuring Matlab solver ...
  --> Matlab takes 6.9967 sec / solution. Frobenius norm of relative error = 3.3823e-08
timeRatio = 49.6522
schurTime = 0.1409
matlabTime = 6.9967
```
This means that when the matrix size is 8193-by-8193 and $\mathbf{y}$ has 8 columns, Schur solver is nearly 50 times faster than Matlab's internal solver.
The comparison of relative speed-up of the Schur solver compared to Matlab's internal solver for several matrix sizes is given in [this picture](/matlab/performance-comparison-matlab.png). With smallish (<513) matrix sizes, the internal solver is better whereas with larger sizes the Schur solver is much better as expected ( $O(N \log^2 N)$ vs $O(N^3)$ ).

`testToeplitzSolver` prepares the problem by calling function [`makeTestDataForToeplitzSolver`](octave/makeTestDataForToeplitzSolver.m). It returns the first row of such a Toeplitz matrix as well as matrix $\mathbf{y}$ that the columns of the solution $\mathbf{x}$ are impulse responses of receiver antennas as described in the introduction. This will be our toy problem also in C++.

The solver itself is in [solveToeplitz.m](matlab/solveToeplitz.m). Solver codes for [Octave](octave/) and [Matlab](matlab/) are slightly different because it seems that `conv` function in Matlab is much more efficient than in Octave. Hence, in Matlab, convolutions of short vectors are done with `conv` and convolutions of long vectors with `fft`. In Octave, all convolutions are done with `fft`.

### Tool versions

The code has been tested with Matlab R2026a on Windows 11 and GNU Octave version 11.1.0 on Ubuntu 26.04 LTS.

## C++

In C++, the solver is a header-only library [HermitianToeplitzSolver.h](cpp/include/HermitianToeplitzSolver.h). 
It is very simple to use. Just define the solver object once and call `solve` method as many times as needed.

The prototype of `solve` method is:

```c++
    template <class Container>
    requires std::ranges::contiguous_range<Container>
    void solve(const Container& firstToeplitzRow, Container& xy);
```

The first parameter is a container for the first row of the Toeplitz matrix. 
On input, the second parameter contains the right side $\mathbf{y}$ of equation $\mathbf{T}\mathbf{x}=\mathbf{y}$.
On output, it is overwritten by the solution $\mathbf{x}$. 
Usually there is no need to keep the original $\mathbf{y}$ but if you need it later, make a copy before calling the solver.

The type of the container can be any type which implements concept [std::ranges::contiguous_range](https://cppreference.com/cpp/ranges/contiguous_range).
For example, [std::vector](https://en.cppreference.com/cpp/container/vector),  [std::array](https://en.cppreference.com/cpp/container/array) or [std::span](https://en.cppreference.com/cpp/container/span) are such containers.

If matrices $\mathbf{x}$ and $\mathbf{y}$ have several columns, they are stored sequentially in the container. 
The left-most column is in the beginning of the container and the right-most at the end. 
For example, if the size of matrix $\mathbf{T}$ is 1025 and $\mathbf{y}$ has 8 columns, the container for `y` will hold 8*1025=8200 complex numbers.

Here is pseudo code of a simple example using `std::vector` as the container.

```c++
    #include <HermitianToeplitzSolver.h>
    ...
    using FlpType = double;
    HermitianToeplitz::Solver<FlpType> solver;
    ...
    while (not ready) {
        std::vector<FlpType> firstToeplitzRow = ... // Generate the first row of Toeplitz matrix T
        std::vector<FlpType> xy = ...   // Generate y for problem T*x = y
        solver.solve(firstToeplitzRow, xy);
        // Now xy contains the solution x
        // ... do something with x ...
    }
```

As said above, the size of the first matrix row must be $(N+1)$ where $N=2^n$ for some $n>0$. 
Likewise, the size of the second parameter `xy` must be $k \cdot (N+1)$ where $k$ is the number of columns in $\mathbf{x}$ and $\mathbf{y}$.
If it is not, an exception will be thrown. More on exceptions below.

### On exceptions

If something goes wrong and the solver fails, an exception of type [std::domain_error](https://cppreference.com/cpp/error/domain_error) is thrown. `what()` method of the exception object returns a string which explains the error.

There are two types of errors which can throw such an exception. 
One is that the matrix is not positive definite and hence Schur solver can not deal with it.
The other one is that the size of the matrix is not a power-of-two plus one, or the size of `xy` vector is not compatible with the size of the matrix as was explained in the previous chapter.

### Heap or no heap?

The solver can be configured in two different ways depending on whether you want to use heap or static memory for storing the solver's internal workspace.

#### Type 1: The solver does not use heap

Suppose you know an upper limit to the sizes of the matrices you will pass to the solver and maximum size is $2^{MaxLog} + 1$.
If you pass $MaxLog$ as the second template argument in the definition of the solver object, the entire workspace will 
live inside the solver object as private member variable. For example:

```c++
    // The size of the matrix can be 2^n + 1 for any n = 1...MaxLog.
    HermitianToeplitz::Solver<double, MaxLog> solver;
```

Note that this makes the size of the solver object quite large because the amount of workspace used by the solver is $960 \cdot 2^{MaxLog}$ bytes.
If possible, it should be defined as a global object so that the data will automatically go to zero-initialized [bss](https://en.wikipedia.org/wiki/.bss) section. If the solver is defined as a local variable inside a function, you may run out of stack.

[example-no-heap.cc](cpp/example/example-no-heap.cc) below shows how to use heapless solver with `std::span` containers to avoid heap allocations.

#### Type 2: The solver uses heap

You don't necessarily need to know the maximum size of the input matrix if you choose to use heap for the workspace. The solver will adapt to any matrix size by reallocating the workspace if the matrix size grows. Also the size of the solver object is small as the workspace lives in the heap so the solver can be a local variable.
For example:

```c++
    HermitianToeplitz::Solver<double> solver;
```

However, if you do know that the size of the matrix will not be more than $2^{MaxLog} + 1$, you can make the first call to `solve` method slightly faster by letting the solver know it. For example:

```c++
    // Guess that the maximum size of the matrix will not be more than 2^MaxLog + 1
    HermitianToeplitz::Solver<double> solver(MaxLog);
```

If the guess later turns out to be too small, the solver will automatically reallocate on the fly.

[example-use-heap.cc](cpp/example/example-use-heap.cc) below shows how to use the solver with `std::vector` containers.

### On concurrency

The solver is not re-entrant. This means that you can not call `solve()` method of the same solver object from several threads at the same time.
This is because, in order to get more predictable running time per call, the workspace buffers needed by the solver algorithm
are drawn from a pre-allocated unsynchronized polymorphic memory resource instead of the system heap.
More than one thread must not modify the memory resource of a solver object at the same time.

If you go ahead and start a second thread which calls `solve()` of the same solver object while the first thread is still running, 
a `runtime_error` exception will be thrown by the second thread. The first thread will not be affected.

You can of course run solvers in parallel in several threads given that each thread uses a different solver object.
This is demonstrated in [example-use-heap.cc](cpp/example/example-use-heap.cc). 
In the example we use a simple thread pool in [ThreadPool.h](cpp/include/ThreadPool.h) where you can assign work to be run in parallel.

### Examples

There are two almost identical example programs: [example-use-heap.cc](cpp/example/example-use-heap.cc) and [example-no-heap.cc](cpp/example/example-no-heap.cc).

In the first example the input/output data is stored in `std::vector` allocated from the heap. Also the solver allocates workspace from the heap (i.e. it is of Type 2).

The second one does not use the heap and stores everything in global zero-initialized memory. `std::span` is used for referring to the memory buffer where input/output data lives. The solver keeps workspace inside the solver object (i.e. it is of Type 1).

Both examples contain three tests which are called from `main()`. 

1. `runTest1()` - _A toy problem for multiple antenna channel impulse response estimation_ <br>
    First, it generates the first row of matrix $\mathbf{T}$ and full matrices $\mathbf{x}$ and $\mathbf{y}$ for problem $\mathbf{T}\mathbf{x}=\mathbf{y}$ by calling `makeTestDataForToeplitzSolver(matrixSize, numColumns)`. <br>
    The solution $\mathbf{x}$ contains 1025-tap channel impulse response for 16 antennas assuming that the transmitted reference signal is known and each receiver antenna hears the signal which has been distorted by an antenna specific channel. <br>
    Then, it calls the solver and verifies that the solution in terms of [Frobenius norm](https://en.wikipedia.org/wiki/Matrix_norm#Frobenius_norm) is very close to the known solution. Note that this test generates exactly the same test data as [`makeTestDataForToeplitzSolver`](octave/makeTestDataForToeplitzSolver.m) in Matlab and Octave.

2. `runTest2()` - _Demonstrate exceptions_ <br>
    This test demonstrates four possible reasons why the solver may throw `std::domain_error`. The reasons are:
    - Matrix T is not positive definite.
    - The sizes of matrices T and y are not compatible.
    - The size of the matrix is not of form $2^n + 1$ for $n>0$.
    - The size of the matrix is larger than the maximum possible matrix size for a non-heap solver (this applies only to the case where the heap is not used.)

3. `runTest3()` - _Measure the speed_ <br>
    This test measures the speed of the solver for matrix sizes $(2^2+1) \ldots (2^{20}+1)$ with $\mathbf{x}$ and $\mathbf{y}$ having 8 columns. <br>
    Comparison of C++ solver, Octave solver with Schur algoritm and native Octave solver is given in [this picture](octave/performance-comparison-octave-vs-cpp.png) for 8- and 16-column $\mathbf{y}$ matrices. 
    Predictably, C++ takes more time with 16 than with 8 columns. Octave does not seem to care about the number of columns as it probably internally calculates several FFTs in parallel whereas C++ uses only one thread. Still, C++ is faster by several orders of magnitude.

The code sizes of the heap and non-heap programs (`text` in the table below) are quite similar. 
But notice the massive difference in zero-initialized [bss](https://en.wikipedia.org/wiki/.bss) section. This is where the workspace lives if the heap is not used. It comes free, though, because it is not stored in the binary file. 
In this case the `bss` section is so huge because the heapless solver is prepared to solve a $(2^{20}+1) \times (2^{20}+1)$ system!
```
HermitianToeplitz/cpp/example> size example-use-heap
    text    data    bss     dec     hex     filename
    87081   1336    568     88985   15b99   example-use-heap
HermitianToeplitz/cpp/example> size example-no-heap
    text    data    bss     dec         hex         filename
    68154   1512 1627391440 1627461106  610115f2    example-no-heap
```

In [example-parallel.cc](cpp/example/example-parallel.cc) there are similar three tests as in the other examples. 
The difference is that within each test, there are two or more threads running as many solvers in parallel. <br>
`runTest2()`  demonstrates what happens if you try to run the same solver simultaneously in more than one thread. <br>
`runTest3()` measures how long a solution takes when the solver runs alone vs how long it takes if there are 4 parallel solvers, and shows the ratio of these times.
If there are at least 4 independent cores in the computer, the ratio should be close to one. However, shared cache may slow down the parallel run so the ratio may be slightly more than one.

#### Compilation

Go to [example](cpp/example) folder where the [makefile](cpp/examples/makefile) is.
- make all - makes an optimized release build  (`NDEBUG` is defined)
- make     - the same as 'make all'
- make clean - deletes binaries
- make debug - makes a debug build  (`NDEBUG` is not defined)

The code has been tested with with gcc 15.2.0 on Ubuntu 26.04 LTS.
