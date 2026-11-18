#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

// Gates new payload submissions only. Never wait for remote receives or drain
// in-flight requests from the foreground training thread.
class CheckpointSendGate {
    std::atomic<int> pauses_{0};
    std::atomic<bool> async_save_{false};
    std::atomic<uint64_t> wait_us_{0}, chunks_{0};
    std::atomic<int> waiters_{0};
    std::mutex mutex_;
    std::condition_variable cv_;
public:
    void set_async_save(bool enabled) {
        async_save_.store(enabled, std::memory_order_release);
        cv_.notify_all();
    }
    bool async_save() const { return async_save_.load(std::memory_order_acquire); }
    int pause_count() const { return pauses_.load(std::memory_order_acquire); }
    void inc_pause() { pauses_.fetch_add(1, std::memory_order_acq_rel); }
    void dec_pause() {
        int value = pause_count();
        while (value > 0 && !pauses_.compare_exchange_weak(
                value, value - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {}
        cv_.notify_all();
    }
    void wait(bool only_async_save = false) {
        if (only_async_save && !async_save()) return;
        if (pause_count() > 0) {
            const auto start = std::chrono::steady_clock::now();
            waiters_.fetch_add(1, std::memory_order_acq_rel);
            std::unique_lock<std::mutex> lock(mutex_);
            while (pause_count() > 0 && (!only_async_save || async_save()))
                cv_.wait_for(lock, std::chrono::microseconds(50));
            waiters_.fetch_sub(1, std::memory_order_acq_rel);
            wait_us_.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
        }
        chunks_.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t wait_us() const { return wait_us_.load(std::memory_order_relaxed); }
    uint64_t chunks() const { return chunks_.load(std::memory_order_relaxed); }
    int waiters() const { return waiters_.load(std::memory_order_acquire); }
};
