// CPU-only integration test; uses real libfabric RDM messages and forked peers.
// g++ -std=c++17 -pthread -DCKPT_LIBFABRIC_ENABLED=1 tests/test_fabric_transport.cpp \
//   megatron/core/dist_checkpointing/strategies/fabric_transport.cpp -lfabric -o /tmp/test-fabric
#include "../megatron/core/dist_checkpointing/strategies/fabric_transport.h"
#include <sys/socket.h>
#include <arpa/inet.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void transfers(int fd, int rank) {
    auto context = ckpt_fabric::Context::get();
    std::vector<std::unique_ptr<ckpt_fabric::Channel>> channels;
    for (int i = 0; i < 3; ++i) {
        channels.emplace_back(new ckpt_fabric::Channel(context));
        channels.back()->connect(fd);
    }
    std::vector<std::thread> workers;
    std::exception_ptr error;
    std::mutex mutex;
    for (int lane = 0; lane < 3; ++lane) workers.emplace_back([&, lane] {
        try {
            auto& channel = *channels[lane];
            const size_t capacity = 64 * 1024 * 1024 + 173;
            std::vector<unsigned char> source(capacity, 41 + lane);
            std::vector<unsigned char> target(capacity);
            context->register_buffer(reinterpret_cast<uintptr_t>(source.data()), source.size());
            context->register_buffer(reinterpret_cast<uintptr_t>(target.data()), target.size());
            for (size_t size : {size_t(0), size_t(1), capacity, size_t(8193), capacity}) {
                std::fill(target.begin(), target.end(), 0);
                if (rank == 0) {
                    channel.send(source.data(), size);
                    channel.recv(target.data(), size);
                } else {
                    channel.post_recv(target.data(), size);
                    if (size) {
                        bool rejected = false;
                        try { context->unregister_buffer(reinterpret_cast<uintptr_t>(target.data())); }
                        catch (const std::runtime_error&) { rejected = true; }
                        require(rejected, "Unregister accepted an in-flight receive");
                    }
                    channel.wait_recv();
                    channel.send(source.data(), size);
                }
                require(std::equal(source.begin(), source.begin() + size, target.begin()), "Payload mismatch");
            }
            if (channel.max_send_iov() >= 2 && channel.max_recv_iov() >= 2) {
                // Separate allocations on send, different fragment boundaries
                // on receive, and changing contents to detect stale generations.
                const size_t split = 13 * 1024 * 1024 + 13;
                std::vector<unsigned char> first(split), second(capacity - split);
                context->register_buffer(reinterpret_cast<uintptr_t>(first.data()), first.size());
                context->register_buffer(reinterpret_cast<uintptr_t>(second.data()), second.size());
                const std::vector<std::pair<uintptr_t, size_t>> send_parts = {
                    {reinterpret_cast<uintptr_t>(first.data()), first.size()},
                    {reinterpret_cast<uintptr_t>(second.data()), second.size()}};
                const size_t recv_split = capacity / 2;
                const std::vector<std::pair<uintptr_t, size_t>> recv_parts = {
                    {reinterpret_cast<uintptr_t>(target.data()), recv_split},
                    {reinterpret_cast<uintptr_t>(target.data() + recv_split), capacity - recv_split}};
                for (int generation = 0; generation < 3; ++generation) {
                    const unsigned char value = 41 + lane + generation + rank * 20;
                    std::fill(first.begin(), first.end(), value);
                    std::fill(second.begin(), second.end(), value + 1);
                    std::fill(target.begin(), target.end(), 0);
                    if (rank == 0) {
                        channel.sendv(send_parts);
                        channel.recvv(recv_parts);
                    } else {
                        channel.recvv(recv_parts);
                        channel.sendv(send_parts);
                    }
                    const unsigned char expected = 41 + lane + generation + (1 - rank) * 20;
                    require(std::all_of(target.begin(), target.begin() + split,
                        [expected](unsigned char v) { return v == expected; }), "Vectored first fragment mismatch");
                    require(std::all_of(target.begin() + split, target.end(),
                        [expected](unsigned char v) { return v == expected + 1; }), "Vectored second fragment mismatch");
                }
                context->unregister_buffer(reinterpret_cast<uintptr_t>(first.data()));
                context->unregister_buffer(reinterpret_cast<uintptr_t>(second.data()));
            }
            context->unregister_buffer(reinterpret_cast<uintptr_t>(source.data()));
            context->unregister_buffer(reinterpret_cast<uintptr_t>(target.data()));
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) error = std::current_exception();
        }
    });
    for (auto& worker : workers) worker.join();
    if (error) std::rethrow_exception(error);
}

void failure(int fd, int rank, const std::string& mode) {
    ckpt_fabric::Channel channel(ckpt_fabric::Context::get());
    if (mode == "version") {
        if (rank) {
            uint32_t bad_header[4] = {htonl(0x43465031), htonl(99), htonl(1), htonl(1)};
            require(::send(fd, bad_header, sizeof(bad_header), MSG_NOSIGNAL) == sizeof(bad_header), "Bad-header send failed");
            return;
        }
        try { channel.connect(fd); } catch (const std::runtime_error&) { return; }
        throw std::runtime_error("Missing protocol mismatch failure");
    }
    if (mode == "bootstrap") {
        if (rank) return; // A closed TCP bootstrap must raise, never hang.
        try { channel.connect(fd); } catch (const std::runtime_error&) { return; }
        throw std::runtime_error("Missing bootstrap failure");
    }
    channel.connect(fd);
    char data[16]{};
    if (mode == "length") {
        if (rank) { channel.send(data, 3); return; }
        try { channel.recv(data, 4); } catch (const std::runtime_error&) { return; }
        throw std::runtime_error("Missing length mismatch failure");
    }
    if (rank) return; // No payload: force the receiver's bounded timeout.
    try { channel.recv(data, sizeof(data)); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Missing completion timeout");
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "transfer";
    if (!ckpt_fabric::compiled()) {
        setenv("CKPT_RDMA_BACKEND", "verbs", 1);
        require(!ckpt_fabric::selected(), "Default verbs selection failed");
        setenv("CKPT_RDMA_BACKEND", "libfabric", 1);
        bool rejected = false;
        try { ckpt_fabric::Context::get(); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "Uncompiled backend silently accepted");
        std::cout << "PASS optional-build stub\n";
        return 0;
    }
    setenv("CKPT_RDMA_BACKEND", "libfabric", 1);
    if (!getenv("FI_PROVIDER")) setenv("FI_PROVIDER", "tcp;ofi_rxm", 1);
    setenv("CKPT_FABRIC_TIMEOUT_SECONDS", mode == "transfer" ? "60" : "2", 1);
    int sockets[2];
    require(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0, "socketpair failed");
    pid_t child = fork();
    require(child >= 0, "fork failed");
    const int rank = child == 0 ? 1 : 0;
    close(sockets[rank]);
    int result = 0;
    try {
        if (mode == "transfer") transfers(sockets[1 - rank], rank);
        else failure(sockets[1 - rank], rank, mode);
    } catch (const std::exception& error) {
        std::cerr << "rank " << rank << ": " << error.what() << '\n';
        result = 1;
    }
    close(sockets[1 - rank]);
    if (!child) _exit(result);
    int status = 0;
    waitpid(child, &status, 0);
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0 && !result, "Integration test failed");
    std::cout << "PASS " << mode << '\n';
}
