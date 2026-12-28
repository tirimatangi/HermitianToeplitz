function x = solveToeplitz(firstToeplitzRow, y)
%solveToeplitz Solve linear equation T*x = y, where T is a hermitian Toeplitz matrix of size N = 2^n + 1 in O(N*log(N)^2) time.
%   Solve linear equation T*x = y, where
%       T is a complex hermitian Toeplitz matrix of size N = 2^n + 1 for n >= 0 and
%       y is a complex matrix of size N-by-K.
%   Hence, solution x is also a complex matrix of size N-by-K.
%
%   The complexity of the algorithm is O(N*log(N)^2) which is much faster than the usual O(N^2) or O(N^3)) for large N.
%   However, the size of the matrix must be 2^n + 1, where n is a positive integer.
%   Matrix T is generated using its first row given in the first parameter.
%   So the size of firstToeplitzRow must be 1-by-N.
%   The result x = toeplitz(firstToeplitzRow) \ y but calculated entirely with FFT, hence the improved speed.
%   The algorithm is based on paper
%       Ammar & Gragg: The Generalized Schur Algorithm for the Superfast Solution of Toeplitz Systems, 1987.
%   The paper can be found in the same github repo as this code in github.com/tirimatangi/HermitianToeplitz
%   Example:
%       n=12; k=8;
%       [firstToeplitzRow,x,y] = makeTestDataForToeplitzSolver(2^n+1,k);  % Make dummy test data
%       xx = solveToeplitz(firstToeplitzRow, y);                          % run the solver
%       assert((norm(xx-x,"fro") / norm(x,"fro")) < 1e-6)                 % Assert very small relative error

    assert(isrow(firstToeplitzRow), "The first toeplitz row must be a 1-by-N vector.")
    N = length(firstToeplitzRow);
    assert(size(y,1) == N, "y must have as many rows as the toeplitz matrix has rows and columns");

    if N == 1
        x = firstToeplitzRow(1) \ y;
        return
    end

    % Verify that the problem size is 2^n + 1
    logN = log2(N-1);
    if ~(logN >= 1 && logN == floor(logN))
      error("Toepliz matrix size must be of form 2^n + 1 for n >= 1");
    end

    % Following the notation of equations (2.1) - (2.4) in the paper (where the toeplitz matrix is
    % denoted by M instead of T), we note that M can be factored uniquely as M=L*D*L', where
    % L is a left triangular matrix with unit diagonal and D a diagonal matrix with real and positive elements.
    % By defining matrix R = inv(L'), we have R'*M*R = D and inv(M) = R*inv(D)*R'.
    % Note that R is right triangular matrix with unit diagonal.
    % The last column of R is of particular interest. It will turn out that inv(M) can be constructed as
    % a sum of two matrices which are simple to construct if the last column in known.

    % Part 1: Find the last column of R with Generalized Schur Algorithm as described in Chapter 3.
    N1 = uint32(N - 1); % This is a power of 2

    % alphas and betas are coefficients of rational Schur function phi(x) = alpha(x) / beta(x)
    % as described in algorithm 2.3 in the paper.
    alpha0 = -firstToeplitzRow(2:N);
    beta0 = firstToeplitzRow(1:N1);

    % eta and ksi are coefficients of Schur polynomials computed by Generalized Schur Algorithm.
    % Their sum gives the last column of R as shown in equation (3.1).
    % The same result can be calculated using either FFT or convolution in polynomial multiplication.
    [eta, ksi] = recursiveSchurFFT(alpha0, beta0, N1);

    % Calculate the last column of R. This is conjugate of equation (3.1)
    psi = transpose([0 flip(eta)] + [flip(ksi) 0]);

    % Calculate x = inv(T)*y using Gohberg - Semencul formulas as described in chapter 2.3.
    % All matrix multiplications are done with FFTs of length 2*(N-1), which is a power of 2.

    % Calculate FFT of the right-hand size N-by-K matrix y with two offsets, 1:N-1 and 2:N.
    Fy1 = fft(y(1:N1,:), 2*N1);
    Fy2 = fft(y(2:N,:), 2*N1);

    % T0 and T1 are Toeplitz matrices defined in Chapter 2.3.
    % T0 is left triangular with zero diagonal and T1 is right triangular with unit diagonal.
    % The size of both matrices is N-by-N which is not good from efficient FFT multiplication.
    % Hence, we apply FFT multiplication to (N-1)-by-(N-1) submatrices of T0 and T1.
    % The submatrix of T0 is the bottom-left corner and the submatrix is T1 is the top-right corner.

    % A Toeplitz matrix T can be extended into a cyclical matrix whose first column is
    % [col; 0 ; transpose(flip(row(2:end)))] where
    % col is the first column of T and row is the first row of T.
    % Take FFTs of such a vector of Toeplitz matrices T0 and T0'
    % (or actually of (N-1)-by-(N-1) submatrices of T0 and T0' as described above.)
    FT0 = fft(psi(1:N1), 2*N1);
    FT0H = fft([psi(1)'; zeros(N1,1); flip(conj(psi(2:N1)))]);

    % Calculate T0'*y with FFT taking into account that we only use top-right corner of T0'
    T0H_y = ifft(FT0H .* Fy2);
    T0H_y = T0H_y(1:N1,:); % Remove the unwanted tail

    % Calculate T0*(T0'*y)
    T0_T0H_y = ifft(FT0 .* fft(T0H_y, 2*N1));
    T0_T0H_y = T0_T0H_y(1:N1,:);

    % Note that T1 = eye(N) + Q1, where Q1 = T1 - eye(N) is right triangular with zero diagonal.
    % Let's forget the eye(N) for a moment and pretend that T1 = Q1(1:N-1,2:N).
    % That is, pick the upper right corner of size (N-1)-by-(N-1).
    % Take FFT of the first row of cyclical extension of T1
    FT1 = fft([psi(N1); zeros(N1,1); psi(1:N-2)]);
    % Calculate T1*y
    T1_y = ifft(FT1 .* Fy2);
    T1_y = T1_y(1:N1,:);

    % Take FFT of the first row of cyclical extension of T1'
    FT1H = fft(flip(conj(psi(1:N1))), 2*N1);
    % calculate T1'*y
    T1H_y = ifft(FT1H .* Fy1);
    T1H_y = T1H_y(1:N1,:);   % Or apply the range when used.

    % Calculate T1'*(T1*y)
    FT1_y = fft(T1_y, 2*N1);
    T1H_T1_y = ifft(FT1H .* FT1_y);
    T1H_T1_y = T1H_T1_y(1:N1,:);

    % Add back the contribution of eye(N).
    % As said above, if we assume that T1 = eye(N) + Q1, then
    % (T1'*T1)*y = eye(N)*y + Q1*y + Q1'*y + Q1'*(Q1*y)
    x = y;  % This is the first term, i.e.  eye(N)*y
    x(1:N1,:) = x(1:N1,:) + T1_y; % The second term
    x(2:N,:) = x(2:N,:) + T1H_y + T1H_T1_y; % The third and fourth terms

    % Subtract T0*T0'*y to get (T1'*T1 - T0*T0')*y
    x(2:N,:) = x(2:N,:) - T0_T0H_y;

    % The last element of diagonal matrix D (as in M = L*D*L') is needed in (2.15a)
    % Now D(N,N) = (L*D)(N,N) = (M*R)(N,N) = M(N,:)*R(:,N).
    % Last row of M is the flipped and conjugated version of the 1st row of M.
    % Last column of R == psi
    Dn = real(conj(flip(firstToeplitzRow)) * psi); % == D(end)

    % Scale with delta(N)
    x = x / Dn;
end % solveToeplitz


function [eta, ksi] = recursiveSchurConv(alpha0, beta0, polyDegree)
% Generate Schur polynomials eta and ksi recursively from coefficients of polynomials alpha0 and beta0,
% which make up Schur function phi0(x) = alpha0(x) / beta0(x).
% Polynomial multiplications are carried out with conv function.
    if polyDegree > 4
            halfDegree = polyDegree/2;

            [eta0, ksi0] = recursiveSchurConv(alpha0, beta0, halfDegree);
            alphaN = conv(alpha0(1:polyDegree),eta0) - conv(beta0(1:polyDegree),ksi0);
            alphaN = alphaN(halfDegree + 1 : polyDegree);
            betaN =  conv(beta0(1:polyDegree),conj(flip(eta0))) - conv(alpha0(1:polyDegree),conj(flip(ksi0)));
            betaN = betaN(halfDegree : polyDegree - 1);
            betaN(1) = real(betaN(1)); % beta(1) is always real because it is the diagonal of the Hermitian toeplitz matrix.

            [etaN, ksiN] = recursiveSchurConv(alphaN, betaN, halfDegree);
            ksi = [0 conv(conj(flip(eta0)), ksiN)] + [conv(ksi0,etaN) 0];
            eta = [0 conv(conj(flip(ksi0)), ksiN)] + [conv(eta0,etaN) 0];
    elseif polyDegree == 4 % Optimized version which stops recursion at level polyDegree == 4.
        [eta, ksi] = nonRecursiveSchurDegree4(alpha0, beta0);
    elseif polyDegree == 2 % Optimized version which stops recursion at level polyDegree == 2.
        [eta, ksi] = nonRecursiveSchurDegree2(alpha0, beta0);
    elseif polyDegree == 1
        [eta, ksi] = nonRecursiveSchurDegree1(alpha0, beta0);
    else
        eta = [];
        ksi = [];
    end
end


function [eta, ksi] = recursiveSchurFFT(alpha0, beta0, polyDegree)
% Generate Schur polynomials eta and ksi recursively from coefficients of polynomials alpha0 and beta0,
% which make up Schur function phi0(x) = alpha0(x) / beta0(x).
% Polynomial multiplications are carried out with FFT instead of conv.

    if polyDegree > 4 % Use FFT for long polynomials
        halfDegree = polyDegree/2;
        twoDegree = 2*polyDegree;
        [eta0, ksi0] = recursiveSchurFFT(alpha0, beta0, halfDegree);

        % Prepare for polynomial multiplications by taking FFTs of alpha,beta,eta and ksi.
        % Note that all these six FFTs could be run in parallel if Matlab was smart enough.
        fftAlphaZero = fft(alpha0(1:polyDegree), twoDegree);
        fftBetaZero = fft(beta0(1:polyDegree), twoDegree);
        fftEtaZero = fft(eta0, twoDegree);
        fftEtaZeroTilde = fft(conj(flip(eta0)), twoDegree);
        fftKsiZero = fft(ksi0, twoDegree);
        fftKsiZeroTilde = fft(conj(flip(ksi0)), twoDegree);

        % Generalized Schur Algorithm, step 1.
        alphaN = ifft(fftAlphaZero .* fftEtaZero - fftBetaZero .* fftKsiZero);
        % Get rid of zeros at indices 1:halfDegree and the leftover tail at indices polyDegree+1:end
        alphaN = alphaN(halfDegree + 1 : polyDegree);

        betaN =  ifft(fftBetaZero .* fftEtaZeroTilde - fftAlphaZero .* fftKsiZeroTilde);
        % Get rid of zeros at indices 1:halfDegree-1 and the leftover tail at indices polyDegree:end.
        betaN = betaN(halfDegree : polyDegree - 1);
        betaN(1) = real(betaN(1)); % beta(1) is always real because it is the diagonal of the Hermitian toeplitz matrix.

        % Convert fft of length 2*polyDegree to fft of length polyDegree,
        % assuming that polyDegree last elements of the original input vector are zeros.
        fftEtaZero = fftEtaZero(1:2:end); % == fft(etaZero, polyDegree);
        fftEtaZeroTilde = fftEtaZeroTilde(1:2:end); % ==  fft(conj(flip(etaZero)), polyDegree);
        fftKsiZero = fftKsiZero(1:2:end); % == fft(ksiZero, polyDegree);
        fftKsiZeroTilde = fftKsiZeroTilde(1:2:end); % == fft(conj(flip(ksiZero)), polyDegree);

        % Do the same with new alphas and betas calculated with alpha0,beta0,eta0 and ksi0.
        % This is Generalized Schur Algorithm, step 2.
        [fftEtaN, fftKsiN] = recursiveSchurFFT(alphaN, betaN, halfDegree);
        % Overwrite etaN and ksiN with fft-versions. The original vectors are not needed below.
        fftEtaN = fft(fftEtaN, polyDegree);
        fftKsiN = fft(fftKsiN, polyDegree);

        % Generalized Schur Algorithm, step 3.
        convPart1 = ifft(fftEtaZeroTilde .* fftKsiN);
        convPart2 = ifft(fftKsiZero .* fftEtaN);
        ksi = [0 convPart1(1:end-1)] + [convPart2(1:end-1) 0];

        convPart1 = ifft(fftKsiZeroTilde .* fftKsiN); % Note that both parts have one extra trailing zero
        convPart2 = ifft(fftEtaZero .* fftEtaN);
        eta = [0 convPart1(1:end-1)] + [convPart2(1:end-1) 0];
        eta(1) = 1; % The first element is always one by Proposition 3.1.
    % Direct convolution is faster for small matrices
    elseif polyDegree == 4 % Optimized version which stops recursion at level polyDegree == 4.
        [eta, ksi] = nonRecursiveSchurDegree4(alpha0, beta0);
    elseif polyDegree == 2 % Optimized version which stops recursion at level polyDegree == 2.
        [eta, ksi] = nonRecursiveSchurDegree2(alpha0, beta0);
    elseif polyDegree == 1
        [eta, ksi] = nonRecursiveSchurDegree1(alpha0, beta0);
    else
        eta = [];
        ksi = [];
    end
end


function [eta, ksi] = nonRecursiveSchurDegree4(alpha0, beta0)
% Like recursiveSchur but for case polyDegree == 4, which can be calculated without recursion.
    [eta0, ksi0] = nonRecursiveSchurDegree2(alpha0, beta0);
    % Calculate  alphaN = (conv(alpha0(1:polyDegree),eta0) - conv(beta0(1:polyDegree),ksi0))(3:4)
    alphaN = [(alpha0(2)*eta0(2) + alpha0(3)) - (beta0(2)*ksi0(2) + beta0(3)*ksi0(1)), ...
        (alpha0(3)*eta0(2) + alpha0(4)) - (beta0(3)*ksi0(2) + beta0(4)*ksi0(1))];

    % Calculate betaN = (conv(beta0(1:polyDegree),conj(flip(eta0))) - conv(alpha0(1:polyDegree),conj(flip(ksi0))))(2:3)
    betaN = [(beta0(1) + beta0(2)*eta0(2)') - (alpha0(1)*ksi0(1)' + alpha0(2)*ksi0(2)'), ...
        (beta0(2) + beta0(3)*eta0(2)') - (alpha0(2)*ksi0(1)' + alpha0(3)*ksi0(2)')];

    [etaN, ksiN] = nonRecursiveSchurDegree2(alphaN, betaN);
    % Calculate ksi = [0 conv(conj(flip(eta0)), ksiN)] + [conv(ksi0,etaN) 0]
    ksi = [ksi0(1), ksiN(1)*eta0(2)' + ksi0(1)*etaN(2) + ksi0(2), ...
            ksiN(1) + ksiN(2)*eta0(2)' + ksi0(2)*etaN(2), ksiN(2)];

    % Calculate eta = [0 conv(conj(flip(ksi0)), ksiN)] + [conv(eta0,etaN) 0]
    eta = [1, ksi0(2)'*ksiN(1) + etaN(2) + eta0(2), ...
            ksi0(2)'*ksiN(2) + ksi0(1)'*ksiN(1) + eta0(2)*etaN(2), ksi0(1)'*ksiN(2)];
end


function [eta, ksi] = nonRecursiveSchurDegree2(alpha0, beta0)
% Like recursiveSchur but for case polyDegree == 2, which can be calculated without recursion.
    ksi0 = alpha0(1) / beta0(1);  % Gamma in algorithm 2.3
    if (real(beta0(1)) <= 0) || (norm(ksi0) >= 1)
      error("Numerical error. The input matrix may not be positive definite.");
    end

    alphaN = alpha0(2) - ksi0 * beta0(2);
    betaN = real(beta0(1) - ksi0' * alpha0(1));

    ksiN = alphaN / betaN;
    ksi = [ksi0 ksiN];
    eta = [1 ksi0' * ksiN];
end


function [eta, ksi] = nonRecursiveSchurDegree1(alpha0, beta0)
% Like recursiveSchur but for case polyDegree == 1, which can be calculated without recursion.
    ksi = alpha0(1) / beta0(1);  % Gamma in algorithm 2.3
    if (real(beta0(1)) <= 0) || (norm(ksi0) >= 1)
      error("Numerical error. The input matrix may not be positive definite.");
    end

    eta = 1;
end
