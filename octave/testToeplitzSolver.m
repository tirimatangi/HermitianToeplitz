function [timeRatioMatlabToSchur, schurRunTime, matlabRunTime] = ...
    testToeplitzSolver(matrixSize, numSolutions, singleTestRunningTimeSec)
%testToeplitzSolver Test Toeplitz solver by solving the same problem with both Schur and
%   Matlab internal solvers and comparing the running times.
%
%   Input:
%       matrixSize - Size of Toeplitz matrix T. Must be a power of 2 + 1 (i.e. 2^n + 1 for n >= 1)
%       numSolutions - Number of columns in x and y in problem T*x = y
%
%   Output:
%       timeRatioMatlabToSchur - Ratio matlab solver running time / schur solver running time.
%                                >1 means matlab is slower than schur.
%       schurRunTime - Schur solver running time
%       matlabRunTime - Matlab solver running time.
%       singleTestRunningTimeSec - number of seconds each test is run. The default is 4 secs.
%   Example:
%       n=12, k=8, [timeRatio, schurTime, matlabTime] = testToeplitzSolver(2^n+1, k)

    assert(isscalar(matrixSize))
    assert(isscalar(numSolutions))

    if nargin < 3
        singleTestRunningTimeSec = 4; % Default running time
    end

    % Make test data
    disp(['Making test data for T*x = y with ' num2str(matrixSize) ' rows and ' num2str(numSolutions) ' columns in x and y...'])
    [firstToeplitzRow, xRef, y] = makeTestDataForToeplitzSolver(matrixSize, numSolutions);

      disp(['Measuring Schur solver ...'])
      numIter = 0;
      timeSpent = 0;
      while timeSpent < singleTestRunningTimeSec
          numIter = numIter + 1;
          tic
          xSchur = solveToeplitz(firstToeplitzRow, y);
          timeSpent = timeSpent + toc;
      end
      schurRunTime = timeSpent / numIter;
      relativeError_Schur = norm(xSchur-xRef,'fro') / norm(xRef,'fro');
      disp(['  --> schur takes ' num2str(schurRunTime) ' sec / solution. Frobenius norm of relative error = ' num2str(relativeError_Schur)]);

      disp(['Measuring Matlab solver ...'])
      numIter = 0;
      timeSpent = 0;
      while timeSpent < singleTestRunningTimeSec
          numIter = numIter + 1;
          tic
          xMatlab = toeplitz(firstToeplitzRow) \ y;
          timeSpent = timeSpent + toc;
      end
      matlabRunTime = timeSpent / numIter;
      relativeError_Matlab = norm(xMatlab-xRef,'fro') / norm(xRef,'fro');
      disp(['  --> Matlab takes ' num2str(matlabRunTime) ' sec / solution. Frobenius norm of relative error = ' num2str(relativeError_Matlab)]);

      assert(all(size(xSchur) == size(xMatlab)))
      assert(all(size(xSchur) == size(xRef)))

      assert(relativeError_Schur < 1e-6);
      timeRatioMatlabToSchur = matlabRunTime / schurRunTime;
end
