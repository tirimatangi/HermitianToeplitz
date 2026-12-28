#ifndef THREADPOOL_H
#define THREADPOOL_H

#include <condition_variable>
#include <thread>
#include <stdexcept>
#include <functional>
#include <array>

/*
 * ThreadPool is a simple tool for running functions in parallel.
 * The functions are of type "void()". Input / output parameters can be
 * used with std::bind and lambda functions as shown in the example below.
 *
 * The functions are stored in array threadPool.function. The functions start when
 * threadPool.run() is called. It is not necessary to set every entry of the function array.
 *
 * The entire function array can be cleared with threadPool.function = {};
 * i'th entry in the array can be cleared with threadPool.function[i] = {};
 * If the entire function array is empty, run() does not do anything.
 *
 * If any of the functions throw, run() throws the last seen exception.
 * Every std::exception_ptr is stored in array threadPool.exceptionPtr.
 * There is an entry in threadPool.exceptionPtr for each thread.
 * The array is cleared automatically in the beginning of run() method.
 *
 * The number of threads is given as template argument.
 * Constexpr method threadPool.numThreads() returns the number of threads.
 *
 * Example: Calculate sum and product of an array.
 * ```
    #include <ThreadPool.h>
    #include <vector>
    #include <numeric>
    // ...
    std::vector<unsigned> vec = {1,2,3,4,5,6,7,8,9,10};

    ThreadPool<2> pool;  // Make a thread pool with two threads.

    unsigned sum, prod;
    // Make functions of type void() with std::bind and lambda.
    // Note reference argument to avoid a copy.
    pool.function[0] = std::bind(
        [](auto& in, auto* out){ *out = std::reduce(in.begin(), in.end(), 0, std::plus<>()); },
        std::ref(vec), &sum);

    pool.function[1] = std::bind(
        [](auto& in, auto* out){ *out = std::reduce(in.begin(), in.end(), 1, std::multiplies<>()); },
        std::ref(vec), &prod);

    pool.run();
    std::cout << "sum=" << sum << ", prod = " << prod <<"\n";

    std::cout << "Exception status: {";
    for (unsigned i = 0; i < pool.numThreads(); ++i)
        std::cout << (pool.exceptionPtr[i] ? " true ":" false ");
    std::cout << "}\n";
 * ```
 * Output:
 *   Sum=55, prod = 3628800
 *   Exception status: { false  false }
 *
 */

// Threadpool which starts NumThreads threads and leaves them idle waiting for work.
template <unsigned NumThreads>
class ThreadPool
{
  unsigned _numUnfinishedTasks = 0;     // Total number of tasks to be done
  bool _destructorCalled = false;       // ThreadPool is being destructed.

  std::condition_variable _cvStart;     // cv where the worker threads are waiting for work
  std::condition_variable _cvEnd;       // cv where the main thread is waiting the the work to finish.
  std::mutex _mtx;

  std::array<std::thread, NumThreads> _threads; // Worker threads
  std::array<bool, NumThreads> _ready;          // If true, the thread is ready to run.

public:
    // Functions to run in parallel. Set this before calling run().
    std::array<std::function<void()>, NumThreads> function;

    // Exception pointers for each parallel function
    std::array<std::exception_ptr, NumThreads> exceptionPtr;

  ThreadPool()
  {
    // Worker to run in each thread of the thread pool.
    auto worker = [this](unsigned id) {
      while(true) {
          {
            std::unique_lock<std::mutex> lk(_mtx);
            // Wake up if this thread has work to do or the threadpool is being destroyed.
            _cvStart.wait(lk, [this, id]{return this->_ready[id] || _destructorCalled; });
            if (_destructorCalled) {
              return;
            }
          }

          try {
            // Run the function assigned to index id.
            (this->function[id])();
          }
          catch (...) {
              this->exceptionPtr[id] = std::current_exception();
          }

          bool bWasLast;
          {
            const std::lock_guard<std::mutex> lock(_mtx);
            this->_ready[id] = false;
            // True if this is the last thread to finish.
            bWasLast = (--_numUnfinishedTasks == 0);
          }

          // If all the work is done, notify run().
          if (bWasLast)
            _cvEnd.notify_one();
      } // while
    }; // worker

    // Start the threads.
    for (unsigned id = 0; id < NumThreads; ++id) {
        _ready[id] = false;
        _threads[id] = std::thread(worker, id);
    }
  }

  ~ThreadPool()
  {
    {
      std::lock_guard<std::mutex> lk(_mtx);
      _destructorCalled = true;
    }
    // Notify the workers that we are dying.
    _cvStart.notify_all();

    for(std::thread& thr : _threads)
        if (thr.joinable())
            thr.join();
  }

  // Start the threads whose functions are set.
  // Note that the function array will be reset when the functions finish.
  void run()
  {
    {
        const std::lock_guard<std::mutex> lock(_mtx);
        // Check how many threads have a job
        _numUnfinishedTasks = 0;
        for (unsigned id = 0; id < NumThreads; ++id) {
            _ready[id] = bool(function[id]);
            _numUnfinishedTasks += _ready[id];
            exceptionPtr[id] = nullptr;
        }

        if (_numUnfinishedTasks == 0) {
            return;
        }
    }

    // Let the workers know that there are _numUnfinishedTasks items of work to do.
    _cvStart.notify_all();

    {  // Wait until all threads are back to idle state.
        std::unique_lock<std::mutex> lk(_mtx);
        _cvEnd.wait(lk, [this]{ return _numUnfinishedTasks == 0; });
    }

    // Throw the first exception and keep them all in exceptionPtr array
    for (unsigned id = 0; id < NumThreads; ++id) {
        if (exceptionPtr[id])
            std::rethrow_exception(exceptionPtr[id]);
    }
  }

  constexpr unsigned numThreads() { return NumThreads; }

}; // class ThreadPool

#endif // THREADPOOL_H
