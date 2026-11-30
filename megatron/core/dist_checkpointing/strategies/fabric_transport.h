#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// Host-memory payload transport. Existing native workers own scheduling and
// their TCP sockets still carry size/ready/tag messages.
namespace ckpt_fabric {

bool selected();
bool compiled();

class Context {
public:
    static std::shared_ptr<Context> get();
    ~Context();
    void register_buffer(uintptr_t address, size_t size);
    void unregister_buffer(uintptr_t address);
    std::string description() const;

private:
    Context();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend class Channel;
};

class Channel {
public:
    explicit Channel(std::shared_ptr<Context> context);
    ~Channel();
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;

    // Does not own the caller's TCP socket. Both peers exchange bounded,
    // versioned endpoint records before any payload operations are posted.
    void connect(int bootstrap_socket);
    void send(const void* data, size_t size);
    void recv(void* data, size_t size);
    // One wire message, directly backed by the caller's registered fragments.
    size_t max_send_iov() const;
    size_t max_recv_iov() const;
    void sendv(const std::vector<std::pair<uintptr_t, size_t>>& segments);
    void recvv(const std::vector<std::pair<uintptr_t, size_t>>& segments);
    // Post receives before acknowledging readiness on the TCP control plane;
    // wait_recv consumes them in posting order. One receive consumer per lane.
    void post_recv(void* data, size_t size);
    void wait_recv();
    void abort();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ckpt_fabric
