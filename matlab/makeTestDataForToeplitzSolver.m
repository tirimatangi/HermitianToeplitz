function [firstToeplitzRow, x, y] = makeTestDataForToeplitzSolver(matrixSize, numSolutions)
%makeTestDataForToeplitzSolver Make test data for Toeplitz solver.
%   Generate data for problem T * x = y, where
%       T is a hermitian Toeplitz matrix of size matrixSize-by-matrixSize
%       x is the solution matrix of size matrixSize-by-numSolutions
%       y is the right-hand side matrix of size matrixSize-by-numSolutions
%   matrixSize must be a power of 2 + 1 (i.e. 2^n + 1 for n >= 1)
%
%   The first row of the generated Toeplitz matrix as well as x and y are returned.
%   So x = toeplitz(firstToeplitzRow) \ y
%   Example:  n=3, k=4, [firstRow, x,y]=makeTestDataForToeplitzSolver(2^n+1,k)

    assert(isscalar(matrixSize))
    assert(isscalar(numSolutions))

% Our test problem is to generate a toeplitz matrix equation which estimates channel impulse responses
% of numSolutions receiver antennas assuming that the contents of the transmitted reference signal
% is known. So the length of each impulse response is matrixSize.
% First, assign shortcuts arguments.
    N = matrixSize;
    K = floor(numSolutions);

    logN = log2(N-1);
    assert(logN >= 1 && logN == floor(logN), "matrixSize must be of form 2^n + 1 for n >= 1")
    assert(K >= 1,"numSolutions must be >= 1")

    useFFT = true;

% Assume that the reference signal is a(1:M), the channel impulse responses are x(1:N,1:K)
% and the received signals at each K antennas are r(1:M+N-1, 1:K). This maps into a system
% of linear equations A*x = r, where A is a (M+N-1)-by-N matrix with shifted columns like so:
%
%     [a_1     0            0       ]
%     [a_2     a_1          0       ]
%     [a_3     a_2          0       ]
%     [...     ...          ...     ]
% A = [a_(M-1) a_(M-2) ...  a_1     ]
%     [a_M     a_(M-1)      :
%     [0       a_M          :       ]
%     [...     ...          a_(M-1) ]
%     [0        0           a_M     ]
%  (The last N-1 elements of the first column are zeros)
%
% Now the goal is to solve problem A'*A*x = A'*r, where T := A'*A is a N-by-N Toeplitz matrix
% and y := A'*r is a N-by-K right-hand matrix.

% First, let's fix length M of the reference signal and generate dummy reference data.
% The input impulse is of length M, followed by N-1 zeros.
    M = 3 * (N-1);
    a = zeros(M+N-1, 1); % The first column of matrix A. The length is  M+N-1 = 4*(N-1) = 2^(n+2).
    for ii = 1:M
        a(ii) = ii + 1i*(M - ii)*(-2)^mod(ii,2);
    end

% Let's generate the first column of T = A'*A using the reference signal vector a.
% Note that this can be done more efficiently using FFT because A is a circular matrix
% which has M + N - 1 = 4*(N-1) = 2^(n+2) rows.
    if useFFT
      firstToeplitzColumn = ifft(fft(a,2*length(a)) .* fft(flip(conj(a)),2*length(a)));
      firstToeplitzColumn = firstToeplitzColumn(length(a):length(a)+N-1);
      firstToeplitzColumn(1) = real(firstToeplitzColumn(1)); % Remove numerical noise from FFT
    else
      firstToeplitzColumn = zeros(N, 1);
      for ii = 1:N
          firstToeplitzColumn(ii) = circshift(a,ii-1)' * a;
      end
    end


% Generate dummy channel coefficients for each K antennas.
% This is the unknown x which the solver will have to find.
    x = zeros(N, K);
    for kk = 1:K
        for ii = 1:N
            x(ii,kk) = (-1)^mod(ii+1,2)*(4*(N-1) - ii) + 1i*kk*(-1)^mod(ii+kk,2);
        end
    end

% Calculate y = A'*A*x
    y = zeros(N, K);
    if useFFT
      fftT = fft([firstToeplitzColumn; 0 ; transpose(flip(firstToeplitzColumn(2:end)'))]);
      for kk = 1:K
        fftX = fft(x(:,kk),length(fftT));
        Tx = ifft(fftT .* fftX);
        y(:,kk) = Tx(1:N);
      end
    else
      b = [a' a']; % Prepare for faster circshift replacement below.
      for kk = 1:K
          ax = conv(a(1:M), x(:,kk)); % A*x(:,kk)
          for ii = 1:N
              % Do this but faster: y(ii, kk) = circshift(a,ii-1)' * ax;
              y(ii, kk) = b(N+M-(ii-1) : M+N-(ii-1) + (N+M-2)) * ax;
          end
      end
    end

    firstToeplitzRow = firstToeplitzColumn';
end
