// Unified joinable, call-scoped C++20 threading for SEPTUM (_core & _stain).
// All workers belong to one call: zero global pools, zero detached threads,
// zero dormant threads across calls, and zero fork-mutex hazards.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace septum_mt {

inline unsigned available_hardware_threads() noexcept {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (::sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
        const int n = CPU_COUNT(&cpuset);
        if (n > 0) return static_cast<unsigned>(n);
    }
#endif
    return std::thread::hardware_concurrency();
}

inline int effective_threads(int requested, int64_t items) noexcept {
    if (items <= 1 || requested <= 1) return 1;
    const unsigned hw = available_hardware_threads();
    int64_t nt = std::min<int64_t>(requested, items);
    if (hw != 0) nt = std::min<int64_t>(nt, static_cast<int64_t>(hw));
    return static_cast<int>(std::max<int64_t>(nt, 1));
}

// Split [begin, end) into contiguous disjoint slices across a call-scoped joinable team.
template<class Fn>
inline void slices(int requested, int64_t begin, int64_t end, Fn&& fn) {
    if (end <= begin) return;
    const int64_t n = end - begin;
    const int64_t nt = effective_threads(requested, n);
    if (nt <= 1) {
        fn(begin, end);
        return;
    }
    const int64_t width = n / nt;
    const int64_t tail = n % nt;
    std::vector<std::exception_ptr> failure(static_cast<size_t>(nt));
    auto run = [&](int64_t j) noexcept {
        const int64_t lo = begin + j * width + std::min(j, tail);
        const int64_t hi = lo + width + (j < tail);
        try { fn(lo, hi); }
        catch (...) { failure[static_cast<size_t>(j)] = std::current_exception(); }
    };
    std::vector<std::thread> group;
    group.reserve(static_cast<size_t>(nt - 1));
    try {
        for (int64_t j = 1; j < nt; ++j) group.emplace_back(run, j);
    } catch (...) {
        for (auto& w : group) w.join();
        throw;
    }
    run(0);
    for (auto& w : group) w.join();
    for (const auto& error : failure) {
        if (error) std::rethrow_exception(error);
    }
}

// Call-scoped joinable dynamic atomic work-stealing loop (zero global state).
template<class WorkerFn>
inline void dynamic_pool(int requested, int64_t total_items, WorkerFn&& worker_fn) {
    if (total_items <= 0) return;
    const int64_t nt = effective_threads(requested, total_items);
    std::atomic<int64_t> cursor{0};
    if (nt <= 1) {
        worker_fn(cursor);
        return;
    }
    std::vector<std::exception_ptr> failure(static_cast<size_t>(nt));
    auto run = [&](int64_t j) noexcept {
        try { worker_fn(cursor); }
        catch (...) { failure[static_cast<size_t>(j)] = std::current_exception(); }
    };
    std::vector<std::thread> group;
    group.reserve(static_cast<size_t>(nt - 1));
    try {
        for (int64_t j = 1; j < nt; ++j) group.emplace_back(run, j);
    } catch (...) {
        for (auto& w : group) w.join();
        throw;
    }
    run(0);
    for (auto& w : group) w.join();
    for (const auto& error : failure) {
        if (error) std::rethrow_exception(error);
    }
}

// Reusable object-scoped joinable worker team (owned by one RoundGraph call).
class Team {
    int nt;
    std::mutex usage, gate;
    std::condition_variable changed, finished;
    std::vector<std::thread> group;
    std::vector<std::exception_ptr> errors;
    bool bye = false;
    uint64_t round = 0;
    int pending = 0;
    int64_t count = 0;
    std::function<void(int64_t, int64_t, int)> run;

    void take(int j) noexcept {
        const int64_t block = count / nt, extra = count % nt;
        const int64_t a = block * j + std::min<int64_t>(extra, j);
        const int64_t b = a + block + (j < extra);
        try { if (b > a) run(a, b, j); }
        catch (...) { errors[static_cast<size_t>(j)] = std::current_exception(); }
    }

    void loop(int j) {
        uint64_t first = 0;
        std::unique_lock<std::mutex> lock(gate);
        while (true) {
            changed.wait(lock, [&] { return first != round || bye; });
            if (bye) return;
            first = round;
            lock.unlock();
            take(j);
            lock.lock();
            if (!--pending) finished.notify_one();
        }
    }

    void stop() {
        { std::lock_guard<std::mutex> lock(gate); bye = true; }
        changed.notify_all();
        for (auto& w : group) w.join();
    }

public:
    explicit Team(int workers) {
        const unsigned hw = available_hardware_threads();
        nt = std::min(std::max(workers, 1), hw > 0 ? static_cast<int>(hw) : std::max(workers, 1));
        errors.resize(static_cast<size_t>(nt));
        group.reserve(static_cast<size_t>(nt - 1));
        try {
            for (int j = 1; j < nt; ++j) group.emplace_back(&Team::loop, this, j);
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Team() { stop(); }
    Team(const Team&) = delete;
    Team& operator=(const Team&) = delete;

    int size() const noexcept { return nt; }

    template<class Fn>
    void each(int64_t n, Fn&& fn) {
        if (n <= 0) return;
        std::lock_guard<std::mutex> use_lock(usage);
        if (nt == 1 || n == 1) { fn(0, n, 0); return; }
        {
            std::lock_guard<std::mutex> lock(gate);
            run = std::ref(fn);
            count = n;
            pending = nt - 1;
            std::fill(errors.begin(), errors.end(), nullptr);
            ++round;
        }
        changed.notify_all();
        take(0);
        {
            std::unique_lock<std::mutex> lock(gate);
            finished.wait(lock, [&] { return pending == 0; });
            run = nullptr;
        }
        for (auto& e : errors) {
            if (e) std::rethrow_exception(e);
        }
    }
};

}  // namespace septum_mt
