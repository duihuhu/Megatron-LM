#include "fabric_transport.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>

#ifndef CKPT_LIBFABRIC_ENABLED
#define CKPT_LIBFABRIC_ENABLED 0
#endif

#if CKPT_LIBFABRIC_ENABLED
#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_errno.h>
#endif

namespace ckpt_fabric {
namespace {
std::string env(const char* name, const char* fallback = "") {
    const char* value = std::getenv(name);
    return value && *value ? value : fallback;
}

unsigned long number(const char* name, unsigned long fallback) {
    const auto value = env(name);
    if (value.empty()) return fallback;
    char* end = nullptr;
    errno = 0;
    const auto result = std::strtoul(value.c_str(), &end, 10);
    if (errno || end == value.c_str() || *end || value.front() == '-' || !result)
        throw std::runtime_error(std::string("Invalid ") + name + "=" + value);
    return result;
}

std::string device() {
    auto name = env("CKPT_FABRIC_DOMAIN");
    if (!name.empty()) return name;
    const auto list = env("CKPT_FABRIC_DOMAINS");
    if (list.empty()) return "";
    const auto rank_string = env("LOCAL_RANK", "0");
    char* end = nullptr;
    errno = 0;
    const auto rank = std::strtoul(rank_string.c_str(), &end, 10);
    if (errno || end == rank_string.c_str() || *end || rank_string.front() == '-')
        throw std::runtime_error("Invalid LOCAL_RANK for fabric domain selection");
    const auto index = rank / number("CKPT_FABRIC_RANKS_PER_DOMAIN", 1);
    std::vector<std::string> names;
    size_t begin = 0;
    while (true) {
        const auto comma = list.find(',', begin);
        name = list.substr(begin, comma - begin);
        if (name.empty()) throw std::runtime_error("Empty CKPT_FABRIC_DOMAINS entry");
        names.push_back(name);
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    if (index >= names.size()) throw std::runtime_error("LOCAL_RANK exceeds fabric domain mapping");
    return names[index];
}

using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
Deadline deadline() {
    const auto seconds = number("CKPT_FABRIC_TIMEOUT_SECONDS", 180);
    if (seconds > 86400) throw std::runtime_error("Fabric timeout exceeds one day");
    return Clock::now() + std::chrono::seconds(seconds);
}

void socket_io(int fd, void* buffer, size_t size, bool writing, Deadline until) {
    auto* bytes = static_cast<char*>(buffer);
    while (size) {
        if (Clock::now() >= until) throw std::runtime_error("Fabric bootstrap timed out");
        pollfd poll_fd{fd, static_cast<short>(writing ? POLLOUT : POLLIN), 0};
        int result = ::poll(&poll_fd, 1, 100);
        if (result < 0 && errno == EINTR) continue;
        if (result < 0) throw std::runtime_error("Fabric bootstrap poll failed");
        if (!result) continue;
        const auto count = writing
            ? ::send(fd, bytes, size, MSG_NOSIGNAL | MSG_DONTWAIT)
            : ::recv(fd, bytes, size, MSG_DONTWAIT);
        if (count < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (count <= 0) throw std::runtime_error("Fabric bootstrap peer closed or socket failed");
        bytes += count;
        size -= static_cast<size_t>(count);
    }
}
} // namespace

bool selected() {
    const auto backend = env("CKPT_RDMA_BACKEND", "verbs");
    if (backend != "verbs" && backend != "libfabric")
        throw std::runtime_error("CKPT_RDMA_BACKEND must be verbs or libfabric");
    return backend == "libfabric";
}

bool compiled() { return CKPT_LIBFABRIC_ENABLED != 0; }

#if CKPT_LIBFABRIC_ENABLED
namespace {
void check(int result, const char* operation) {
    if (result) throw std::runtime_error(std::string("libfabric ") + operation + ": " + fi_strerror(-result));
}
struct Region {
    fid_mr* mr = nullptr;
    uintptr_t address = 0;
    size_t size = 0;
    ~Region() { if (mr) fi_close(&mr->fid); }
};
} // namespace

struct Context::Impl {
    fi_info* info = nullptr;
    fid_fabric* fabric = nullptr;
    fid_domain* domain = nullptr;
    std::mutex mutex;
    std::map<uintptr_t, std::shared_ptr<Region>> regions;
    uint64_t next_key = 1;

    ~Impl() {
        regions.clear();
        if (domain) fi_close(&domain->fid);
        if (fabric) fi_close(&fabric->fid);
        if (info) fi_freeinfo(info);
    }

    std::shared_ptr<Region> region(uintptr_t address, size_t size) {
        if (!size) return {};
        if (!address || size > std::numeric_limits<uintptr_t>::max() - address)
            throw std::runtime_error("Invalid fabric buffer range");
        std::lock_guard<std::mutex> lock(mutex);
        auto upper = regions.upper_bound(address);
        if (upper != regions.begin()) {
            const auto& previous = std::prev(upper)->second;
            const auto offset = address - previous->address;
            if (offset <= previous->size && size <= previous->size - offset) return previous;
        }
        auto result = std::make_shared<Region>();
        result->address = address;
        result->size = size;
        const uint64_t key = info->domain_attr->mr_mode & FI_MR_PROV_KEY ? 0 : next_key++;
        check(fi_mr_reg(domain, reinterpret_cast<void*>(address), size,
                        FI_SEND | FI_RECV | FI_REMOTE_READ, 0, key, 0, &result->mr, nullptr), "fi_mr_reg");
        // Temporary/unregistered transfers retain the registration in their
        // request, while explicitly registered pool buffers are cached below.
        return result;
    }
};

Context::Context() : impl_(new Impl) {
    const auto provider = env("FI_PROVIDER", "efa");
    // Save writers/data loaders may fork after communication initialization.
    // Older EFA/rdma-core versions need this before the first fi_getinfo call.
    if (provider == "efa" && ::setenv("FI_EFA_FORK_SAFE", "1", 0))
        throw std::runtime_error("Unable to enable EFA fork safety");
    fi_info* hints = fi_allocinfo();
    if (!hints) throw std::bad_alloc();
    hints->ep_attr->type = FI_EP_RDM;
    hints->caps = FI_MSG | FI_SEND | FI_RECV;
    hints->mode = FI_CONTEXT;
    hints->tx_attr->msg_order = FI_ORDER_SAS;
    hints->domain_attr->threading = FI_THREAD_SAFE;
    hints->fabric_attr->prov_name = ::strdup(provider.c_str());
    if (provider == "efa") {
        hints->fabric_attr->name = ::strdup("efa");
        hints->domain_attr->mr_mode = FI_MR_LOCAL;
    }
    fi_info* candidates = nullptr;
    const int status = fi_getinfo(FI_VERSION(1, 11), nullptr, nullptr, 0, hints, &candidates);
    fi_freeinfo(hints);
    check(status, "fi_getinfo (check FI_PROVIDER and CKPT_FABRIC_DOMAIN)");
    const auto domain = device();
    for (auto* item = candidates; item; item = item->next) {
        if (domain.empty() || domain == item->domain_attr->name) {
            impl_->info = fi_dupinfo(item);
            break;
        }
    }
    fi_freeinfo(candidates);
    if (!impl_->info) throw std::runtime_error("Requested fabric domain was not returned by fi_getinfo: " + domain);
    if (impl_->info->domain_attr->mr_mode & FI_MR_ENDPOINT)
        throw std::runtime_error("Endpoint-bound fabric memory registration is not supported by this backend");
    check(fi_fabric(impl_->info->fabric_attr, &impl_->fabric, nullptr), "fi_fabric");
    check(fi_domain(impl_->fabric, impl_->info, &impl_->domain, nullptr), "fi_domain");
    std::cerr << "[checkpoint libfabric] " << description() << " (host memory)\n";
}

std::shared_ptr<Context> Context::get() {
    static std::mutex mutex;
    static std::map<std::string, std::weak_ptr<Context>> contexts;
    const auto key = env("FI_PROVIDER", "efa") + "\n" + device();
    std::lock_guard<std::mutex> lock(mutex);
    if (auto cached = contexts[key].lock()) return cached;
    auto context = std::shared_ptr<Context>(new Context);
    contexts[key] = context;
    return context;
}

Context::~Context() = default;
std::string Context::description() const {
    return std::string("provider=") + impl_->info->fabric_attr->prov_name + " domain=" + impl_->info->domain_attr->name;
}
void Context::register_buffer(uintptr_t address, size_t size) {
    auto registration = impl_->region(address, size);
    if (!registration) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto existing = impl_->regions.find(address);
    if (existing != impl_->regions.end() && existing->second->size >= size) return;
    if (existing != impl_->regions.end() && existing->second.use_count() > 1)
        throw std::runtime_error("Cannot resize an in-flight fabric registration");
    impl_->regions[address] = std::move(registration);
}
void Context::unregister_buffer(uintptr_t address) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto item = impl_->regions.find(address);
    if (item != impl_->regions.end()) {
        if (item->second.use_count() > 1) throw std::runtime_error("Cannot unregister an in-flight fabric buffer");
        impl_->regions.erase(item);
    }
}

struct Channel::Impl {
    struct Operation {
        fi_context context{};
        std::vector<std::shared_ptr<Region>> regions;
        std::vector<iovec> iov;
        std::vector<void*> descriptors;
        size_t size = 0;
        bool sending = false;
        bool done = false;
    };
    std::shared_ptr<Context> context;
    fid_ep* endpoint = nullptr;
    fid_cq* tx = nullptr;
    fid_cq* rx = nullptr;
    fid_av* av = nullptr;
    fi_addr_t peer = FI_ADDR_UNSPEC;
    std::mutex mutex;
    std::map<void*, std::shared_ptr<Operation>> pending;
    std::deque<std::shared_ptr<Operation>> receiving;
    std::string error;

    explicit Impl(std::shared_ptr<Context> value) : context(std::move(value)) {}
    ~Impl() {
        if (endpoint && fi_close(&endpoint->fid)) {
            std::cerr << "[checkpoint libfabric] Cannot close endpoint safely; terminating\n";
            std::terminate();
        }
        pending.clear();
        receiving.clear();
        if (av) fi_close(&av->fid);
        if (rx) fi_close(&rx->fid);
        if (tx) fi_close(&tx->fid);
    }

    void healthy() {
        if (!error.empty()) throw std::runtime_error(error);
        if (!endpoint) throw std::runtime_error("Fabric channel is closed");
    }

    void fail(const std::string& message) {
        if (error.empty()) error = message;
        // Endpoint shutdown precedes releasing request/MR ownership. A provider
        // that refuses shutdown cannot guarantee caller-owned buffers are safe
        // to reuse after an exception, so that exceptional case is fatal.
        if (endpoint) {
            const int result = fi_close(&endpoint->fid);
            if (result) {
                std::cerr << "[checkpoint libfabric] Cannot abort endpoint safely: "
                          << fi_strerror(-result) << "; terminating\n";
                std::terminate();
            }
            endpoint = nullptr;
            pending.clear();
        }
    }

    void progress() {
        for (fid_cq* cq : {tx, rx}) {
            fi_cq_msg_entry entries[16];
            const auto count = fi_cq_read(cq, entries, 16);
            if (count == -FI_EAGAIN) continue;
            if (count < 0) {
                fi_cq_err_entry detail{};
                std::string message = "libfabric CQ error";
                if (count == -FI_EAVAIL && fi_cq_readerr(cq, &detail, 0) >= 0)
                    message += std::string(": ") + fi_strerror(detail.err);
                fail(message);
                throw std::runtime_error(message);
            }
            for (ssize_t i = 0; i < count; ++i) {
                auto operation = pending.find(entries[i].op_context);
                if (operation == pending.end()) {
                    fail("Unexpected libfabric completion context");
                    throw std::runtime_error(error);
                }
                if (!operation->second->sending && entries[i].len != operation->second->size) {
                    fail("libfabric receive size mismatch");
                    throw std::runtime_error(error);
                }
                operation->second->done = true;
                pending.erase(operation);
            }
        }
    }

    std::shared_ptr<Operation> post(void* data, size_t size, bool sending) {
        return postv({{reinterpret_cast<uintptr_t>(data), size}}, sending);
    }

    std::shared_ptr<Operation> postv(
            const std::vector<std::pair<uintptr_t, size_t>>& segments, bool sending) {
        const auto* info = context->impl_->info;
        const size_t limit = sending ? info->tx_attr->iov_limit : info->rx_attr->iov_limit;
        if (segments.empty() || segments.size() > limit)
            throw std::runtime_error("Fabric message exceeds provider iov limit");
        auto operation = std::make_shared<Operation>();
        operation->sending = sending;
        operation->regions.reserve(segments.size());
        operation->iov.reserve(segments.size());
        operation->descriptors.reserve(segments.size());
        for (const auto& segment : segments) {
            if (segment.second > std::numeric_limits<size_t>::max() - operation->size)
                throw std::runtime_error("Fabric message size overflow");
            operation->size += segment.second;
            auto region = context->impl_->region(segment.first, segment.second);
            operation->iov.push_back({reinterpret_cast<void*>(segment.first), segment.second});
            operation->descriptors.push_back(region ? fi_mr_desc(region->mr) : nullptr);
            operation->regions.push_back(std::move(region));
        }
        const auto until = deadline();
        while (true) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                healthy();
                if (peer == FI_ADDR_UNSPEC) throw std::runtime_error("Fabric channel is not connected");
                const auto result = sending
                    ? fi_sendv(endpoint, operation->iov.data(), operation->descriptors.data(),
                               operation->iov.size(), peer, &operation->context)
                    : fi_recvv(endpoint, operation->iov.data(), operation->descriptors.data(),
                               operation->iov.size(), peer, &operation->context);
                if (!result) {
                    pending.emplace(&operation->context, operation);
                    return operation;
                }
                if (result != -FI_EAGAIN) {
                    fail(std::string("libfabric post: ") + fi_strerror(-result));
                    throw std::runtime_error(error);
                }
                progress();
                if (Clock::now() >= until) { fail("libfabric post timed out"); throw std::runtime_error(error); }
            }
            std::this_thread::yield();
        }
    }

    void wait(const std::shared_ptr<Operation>& operation) {
        const auto until = deadline();
        while (true) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                healthy();
                progress();
                if (operation->done) return;
                if (Clock::now() >= until) { fail("libfabric completion timed out"); throw std::runtime_error(error); }
            }
            std::this_thread::yield();
        }
    }
};

Channel::Channel(std::shared_ptr<Context> context) : impl_(new Impl(std::move(context))) {
    auto* domain = impl_->context->impl_->domain;
    auto* info = impl_->context->impl_->info;
    fi_cq_attr cq{};
    cq.format = FI_CQ_FORMAT_MSG;
    cq.size = 256;
    cq.wait_obj = FI_WAIT_NONE;
    check(fi_cq_open(domain, &cq, &impl_->tx, nullptr), "tx fi_cq_open");
    check(fi_cq_open(domain, &cq, &impl_->rx, nullptr), "rx fi_cq_open");
    fi_av_attr av{};
    av.type = FI_AV_MAP;
    av.count = 1;
    check(fi_av_open(domain, &av, &impl_->av, nullptr), "fi_av_open");
    check(fi_endpoint(domain, info, &impl_->endpoint, nullptr), "fi_endpoint");
    check(fi_ep_bind(impl_->endpoint, &impl_->tx->fid, FI_TRANSMIT), "tx fi_ep_bind");
    check(fi_ep_bind(impl_->endpoint, &impl_->rx->fid, FI_RECV), "rx fi_ep_bind");
    check(fi_ep_bind(impl_->endpoint, &impl_->av->fid, 0), "av fi_ep_bind");
    check(fi_enable(impl_->endpoint), "fi_enable");
}

Channel::~Channel() {
    if (!impl_) return;
    abort();
}

void Channel::connect(int socket) {
    const auto until = deadline();
    size_t length = 0;
    const auto result = fi_getname(&impl_->endpoint->fid, nullptr, &length);
    if (result != -FI_ETOOSMALL && result) check(result, "fi_getname size");
    if (!length || length > 4096) throw std::runtime_error("Invalid local fabric address length");
    std::vector<char> local(length);
    check(fi_getname(&impl_->endpoint->fid, local.data(), &length), "fi_getname");
    local.resize(length);
    const std::string provider = impl_->context->impl_->info->fabric_attr->prov_name;
    uint32_t header[4] = {htonl(0x43465031), htonl(1), htonl(provider.size()), htonl(length)};
    socket_io(socket, header, sizeof(header), true, until);
    socket_io(socket, const_cast<char*>(provider.data()), provider.size(), true, until);
    socket_io(socket, local.data(), local.size(), true, until);
    uint32_t remote_header[4];
    socket_io(socket, remote_header, sizeof(remote_header), false, until);
    if (ntohl(remote_header[0]) != 0x43465031 || ntohl(remote_header[1]) != 1)
        throw std::runtime_error("Checkpoint transport backend/protocol mismatch");
    const size_t provider_size = ntohl(remote_header[2]), address_size = ntohl(remote_header[3]);
    if (!provider_size || provider_size > 128 || !address_size || address_size > 4096)
        throw std::runtime_error("Invalid peer fabric handshake length");
    std::string remote_provider(provider_size, '\0');
    std::vector<char> remote(address_size);
    socket_io(socket, &remote_provider[0], provider_size, false, until);
    socket_io(socket, remote.data(), address_size, false, until);
    if (provider != remote_provider) throw std::runtime_error("Peer libfabric providers differ");
    const auto inserted = fi_av_insert(impl_->av, remote.data(), 1, &impl_->peer, 0, nullptr);
    if (inserted != 1) throw std::runtime_error("libfabric fi_av_insert did not insert the peer");
}

void Channel::send(const void* data, size_t size) { impl_->wait(impl_->post(const_cast<void*>(data), size, true)); }
size_t Channel::max_send_iov() const { return impl_->context->impl_->info->tx_attr->iov_limit; }
size_t Channel::max_recv_iov() const { return impl_->context->impl_->info->rx_attr->iov_limit; }
void Channel::sendv(const std::vector<std::pair<uintptr_t, size_t>>& segments) {
    impl_->wait(impl_->postv(segments, true));
}
void Channel::recvv(const std::vector<std::pair<uintptr_t, size_t>>& segments) {
    impl_->wait(impl_->postv(segments, false));
}
void Channel::post_recv(void* data, size_t size) {
    auto operation = impl_->post(data, size, false);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->receiving.push_back(std::move(operation));
}
void Channel::wait_recv() {
    std::shared_ptr<Impl::Operation> operation;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->receiving.empty()) throw std::runtime_error("Fabric receive was not posted");
        operation = impl_->receiving.front();
    }
    impl_->wait(operation);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->receiving.pop_front();
}
void Channel::recv(void* data, size_t size) { post_recv(data, size); wait_recv(); }
void Channel::abort() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->fail("Fabric channel aborted");
}

#else
struct Context::Impl {};
struct Channel::Impl {};
static void unavailable() { throw std::runtime_error("libfabric backend is not compiled; rebuild with CKPT_WITH_LIBFABRIC=1"); }
Context::Context() { unavailable(); }
Context::~Context() = default;
std::shared_ptr<Context> Context::get() { unavailable(); return {}; }
void Context::register_buffer(uintptr_t, size_t) { unavailable(); }
void Context::unregister_buffer(uintptr_t) { unavailable(); }
std::string Context::description() const { unavailable(); return {}; }
Channel::Channel(std::shared_ptr<Context>) { unavailable(); }
Channel::~Channel() = default;
void Channel::connect(int) { unavailable(); }
void Channel::send(const void*, size_t) { unavailable(); }
void Channel::recv(void*, size_t) { unavailable(); }
size_t Channel::max_send_iov() const { unavailable(); return 0; }
size_t Channel::max_recv_iov() const { unavailable(); return 0; }
void Channel::sendv(const std::vector<std::pair<uintptr_t, size_t>>&) { unavailable(); }
void Channel::recvv(const std::vector<std::pair<uintptr_t, size_t>>&) { unavailable(); }
void Channel::post_recv(void*, size_t) { unavailable(); }
void Channel::wait_recv() { unavailable(); }
void Channel::abort() {}
#endif
} // namespace ckpt_fabric
