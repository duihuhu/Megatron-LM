#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <time.h>

namespace ckpt_profile {

// Opt-in benchmark counters. The default training path does not read clocks.
class CpuProfiler {
public:
    CpuProfiler() : enabled_([] {
        const char* value = std::getenv("EC_BENCH_CPU_PROFILE");
        return value != nullptr && std::string(value) == "1";
    }()) {}

    class Scope {
    public:
        Scope(CpuProfiler& owner, bool xor_work = false, bool dispatch = false, int worker = 0)
            : owner_(owner), xor_(xor_work), dispatch_(dispatch), worker_(worker) {
            if (!owner_.enabled_) return;
            if (worker_ < 0 || worker_ >= 16) {
                valid_ = false;
                owner_.errors_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            wall_ = std::chrono::steady_clock::now();
            if (!dispatch_ && clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_) != 0) {
                valid_ = false;
                owner_.errors_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        ~Scope() {
            if (!owner_.enabled_ || !valid_) return;
            const auto wall_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - wall_).count());
            const size_t role = xor_ ? 1 : 0;
            if (dispatch_) {
                owner_.dispatch_ns_[role].fetch_add(wall_ns, std::memory_order_relaxed);
                return;
            }
            timespec end{};
            if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &end) != 0) {
                owner_.errors_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            const int64_t ns = (end.tv_sec - cpu_.tv_sec) * int64_t{1000000000}
                               + end.tv_nsec - cpu_.tv_nsec;
            if (ns < 0) {
                owner_.errors_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            auto& counters = owner_.workers_[role][worker_];
            counters.cpu_ns.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
            counters.wall_ns.fetch_add(wall_ns, std::memory_order_relaxed);
            counters.tasks.fetch_add(1, std::memory_order_relaxed);
        }
    private:
        CpuProfiler& owner_;
        bool xor_, dispatch_;
        int worker_;
        bool valid_ = true;
        timespec cpu_{};
        std::chrono::steady_clock::time_point wall_{};
    };

    std::map<std::string, double> stats() const {
        std::map<std::string, double> out{{"enabled", enabled_ ? 1.0 : 0.0},
                                         {"clock_errors", static_cast<double>(errors_.load())}};
        for (size_t role = 0; role < 2; ++role) {
            const std::string prefix = role == 0 ? "rs_" : "xor_";
            uint64_t cpu_ns = 0, wall_ns = 0, tasks = 0;
            for (const auto& worker : workers_[role]) {
                cpu_ns += worker.cpu_ns.load(std::memory_order_relaxed);
                wall_ns += worker.wall_ns.load(std::memory_order_relaxed);
                tasks += worker.tasks.load(std::memory_order_relaxed);
            }
            out[prefix + "cpu_s"] = cpu_ns / 1e9;
            out[prefix + "worker_wall_sum_s"] = wall_ns / 1e9;
            out[prefix + "dispatch_wall_s"] = dispatch_ns_[role].load(std::memory_order_relaxed) / 1e9;
            out[prefix + "tasks"] = static_cast<double>(tasks);
        }
        return out;
    }
private:
    bool enabled_;
    std::atomic<uint64_t> errors_{0};
    // Each worker updates its own cache line, avoiding a shared-counter hotspot
    // in the encoding pool that the benchmark is trying to measure.
    struct alignas(64) WorkerCounters {
        std::atomic<uint64_t> cpu_ns{0}, wall_ns{0}, tasks{0};
    };
    WorkerCounters workers_[2][16];
    std::atomic<uint64_t> dispatch_ns_[2]{};
};

// Recovery tears down/recreates native handles. Keep counters monotonic across
// those handle generations so a complete in-process recovery can be measured.
inline CpuProfiler& process_cpu_profiler() {
    static CpuProfiler profiler;
    return profiler;
}

} // namespace ckpt_profile
