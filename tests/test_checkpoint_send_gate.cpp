#include "../megatron/core/dist_checkpointing/strategies/checkpoint_send_gate.h"
#include <cassert>
#include <future>

using namespace std::chrono_literals;
int main() {
    CheckpointSendGate gate;
    gate.inc_pause();
    gate.wait(true);  // Synchronous saves ignore training pauses.
    gate.set_async_save(true);
    gate.inc_pause();
    std::promise<void> entered;
    auto sent = std::async(std::launch::async, [&] { entered.set_value(); gate.wait(true); });
    entered.get_future().wait();
    assert(sent.wait_for(20ms) == std::future_status::timeout);
    gate.dec_pause();
    assert(sent.wait_for(20ms) == std::future_status::timeout);
    gate.dec_pause();
    assert(sent.wait_for(1s) == std::future_status::ready);
    sent.get();
    assert(gate.pause_count() == 0 && gate.wait_us() > 0 && gate.chunks() == 1);
    gate.dec_pause();
    assert(gate.pause_count() == 0);
    gate.inc_pause();
    auto stopped = std::async(std::launch::async, [&] { gate.wait(true); });
    assert(stopped.wait_for(20ms) == std::future_status::timeout);
    gate.set_async_save(false);  // Teardown can unblock a payload worker.
    assert(stopped.wait_for(1s) == std::future_status::ready);
    stopped.get();
    auto legacy = std::async(std::launch::async, [&] { gate.wait(); });
    assert(legacy.wait_for(20ms) == std::future_status::timeout);
    gate.dec_pause();
    assert(legacy.wait_for(1s) == std::future_status::ready);
    legacy.get();
}
