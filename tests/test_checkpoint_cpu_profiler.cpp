#include "../megatron/core/dist_checkpointing/strategies/checkpoint_cpu_profiler.h"
#include <cassert>
#include <iostream>
#include <thread>
#include <vector>

int main() {
    unsetenv("EC_BENCH_CPU_PROFILE");
    ckpt_profile::CpuProfiler disabled;
    { ckpt_profile::CpuProfiler::Scope work(disabled); }
    assert(disabled.stats().at("rs_tasks") == 0);
    setenv("EC_BENCH_CPU_PROFILE", "1", 1);
    ckpt_profile::CpuProfiler enabled;
    {
        ckpt_profile::CpuProfiler::Scope dispatch(enabled, false, true);
        std::vector<std::thread> workers;
        for (int i = 0; i < 16; ++i) workers.emplace_back([&, i] {
            ckpt_profile::CpuProfiler::Scope work(enabled, false, false, i);
            volatile uint64_t sink = 0;
            for (uint64_t j = 0; j < 1000000; ++j) sink += j;
        });
        for (auto& worker : workers) worker.join();
    }
    {
        ckpt_profile::CpuProfiler::Scope sleeping(enabled, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto stats = enabled.stats();
    assert(stats.at("enabled") == 1);
    assert(stats.at("clock_errors") == 0);
    assert(stats.at("rs_tasks") == 16);
    assert(stats.at("rs_cpu_s") > 0);
    assert(stats.at("rs_dispatch_wall_s") > 0);
    assert(stats.at("xor_worker_wall_sum_s") >= .09);
    assert(stats.at("xor_cpu_s") < .02);
    {
        ckpt_profile::CpuProfiler::Scope first_handle(ckpt_profile::process_cpu_profiler());
    }
    {
        ckpt_profile::CpuProfiler::Scope next_handle(ckpt_profile::process_cpu_profiler());
    }
    assert(ckpt_profile::process_cpu_profiler().stats().at("rs_tasks") == 2);
    std::cout << "PASS: 16 worker CPU clocks; sleeping time excluded; default profiling disabled\n";
}
