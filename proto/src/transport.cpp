// TCP transport with delay shim and per-phase counters.

#include "transport.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <assert.h>
#include <stdio.h>
#include <string.h>

namespace p2rag {

namespace {

struct FrameHeader {
    uint8_t phase;
    int64_t send_ts_ns;
    uint32_t len;
};

constexpr size_t kHeaderLen = 13;  // 1 + 8 + 4, packed by hand below

void PutHeader(uint8_t *dst, const FrameHeader &h) {
    dst[0] = h.phase;
    memcpy(dst + 1, &h.send_ts_ns, 8);
    memcpy(dst + 9, &h.len, 4);
}

FrameHeader GetHeader(const uint8_t *src) {
    FrameHeader h;
    h.phase = src[0];
    memcpy(&h.send_ts_ns, src + 1, 8);
    memcpy(&h.len, src + 9, 4);
    return h;
}

void TuneSocket(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int buf = 4 << 20;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
}

}  // namespace

void Transport::ShimWait(int phase, int64_t send_ts_ns, size_t len) {
    if (delay_ns_ <= 0 && bw_bps_ <= 0) return;
    const double framed = (double)(kHeaderLen + len);
    // The send timestamp comes from the sender; one in the future (a
    // client that lies) is clamped to now, so it cannot make this end sleep.
    const int64_t recv_now = NowNs();
    if (send_ts_ns > recv_now) send_ts_ns = recv_now;
    int64_t tx_end = send_ts_ns > link_free_ns_ ? send_ts_ns : link_free_ns_;
    if (bw_bps_ > 0) tx_end += (int64_t)(framed / bw_bps_ * 1e9);
    link_free_ns_ = tx_end;
    const int64_t arrival = tx_end + delay_ns_;
    int64_t now = NowNs();
    if (arrival > now) {
        SleepUntilNs(arrival);
        counters_[phase].wait_ns += arrival - now;
    }
}

Transport::Transport(int fd, int64_t delay_ns, double bw_bps)
    : fd_(fd), delay_ns_(delay_ns), bw_bps_(bw_bps) {
    TuneSocket(fd_);
}

void Transport::Fail(const std::string &msg) {
    if (throw_on_error_) throw TransportError(msg);
    fprintf(stderr, "%s\n", msg.c_str());
    exit(1);
}

Transport::~Transport() {
    if (fd_ >= 0) close(fd_);
}

void Transport::SendAll(const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = send(fd_, p + done, len - done, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            Fail(std::string("send failed: ") + strerror(errno));
        }
        done += (size_t)n;
    }
}

void Transport::RecvAll(void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = recv(fd_, p + done, len - done, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            Fail(std::string("recv failed: ") + strerror(errno));
        }
        if (n == 0) Fail("peer closed connection mid-message");
        done += (size_t)n;
    }
}

void Transport::Send(int phase, const void *buf, size_t len) {
    assert(phase >= 0 && phase < kNumPhases);
    FrameHeader h;
    h.phase = (uint8_t)phase;
    h.send_ts_ns = NowNs();
    h.len = (uint32_t)len;
    uint8_t hdr[kHeaderLen];
    PutHeader(hdr, h);
    SendAll(hdr, kHeaderLen);
    SendAll(buf, len);
    counters_[phase].bytes_sent += (int64_t)len;
    counters_[phase].rounds += 1;
}

void Transport::Recv(int expect_phase, void *buf, size_t len) {
    uint8_t hdr[kHeaderLen];
    RecvAll(hdr, kHeaderLen);
    FrameHeader h = GetHeader(hdr);
    if (h.phase != (uint8_t)expect_phase)
        Fail("transport desync: expected phase " + std::to_string(expect_phase) + " got " +
            std::to_string((int)h.phase));
    if (h.len != (uint32_t)len)
        Fail("transport desync: expected len " + std::to_string(len) + " got " +
            std::to_string(h.len));
    RecvAll(buf, len);
    counters_[expect_phase].bytes_recv += (int64_t)len;
    counters_[expect_phase].msgs_recv += 1;
    ShimWait(expect_phase, h.send_ts_ns, len);
}

int Transport::RecvEither(
    int phase_a, void *buf_a, size_t len_a, int phase_b, void *buf_b, size_t cap_b, size_t *len_b) {
    uint8_t hdr[kHeaderLen];
    // A close before the first header byte ends the connection cleanly.
    ssize_t first;
    do {
        first = recv(fd_, hdr, 1, 0);
    } while (first < 0 && errno == EINTR);
    if (first == 0) return kRecvClosed;
    if (first < 0) Fail(std::string("recv failed: ") + strerror(errno));
    RecvAll(hdr + 1, kHeaderLen - 1);
    FrameHeader h = GetHeader(hdr);
    if (h.phase == (uint8_t)phase_a && h.len == (uint32_t)len_a) {
        RecvAll(buf_a, len_a);
        counters_[phase_a].bytes_recv += (int64_t)len_a;
        counters_[phase_a].msgs_recv += 1;
        ShimWait(phase_a, h.send_ts_ns, len_a);
        return phase_a;
    }
    if (h.phase == (uint8_t)phase_b && h.len <= (uint32_t)cap_b) {
        RecvAll(buf_b, h.len);
        counters_[phase_b].bytes_recv += (int64_t)h.len;
        counters_[phase_b].msgs_recv += 1;
        *len_b = h.len;
        ShimWait(phase_b, h.send_ts_ns, h.len);
        return phase_b;
    }
    fprintf(stderr, "transport desync: phase %d len %u not one of the expected messages\n",
        (int)h.phase, h.len);
    return -1;
}

void Transport::Exchange(int phase, const void *sbuf, size_t slen, void *rbuf, size_t rlen) {
    int64_t send_ts = NowNs();
    FrameHeader h;
    h.phase = (uint8_t)phase;
    h.send_ts_ns = send_ts;
    h.len = (uint32_t)slen;
    uint8_t shdr[kHeaderLen];
    PutHeader(shdr, h);
    const uint8_t *sp = shdr;
    size_t sent = 0, shdr_done = 0;
    // Peer message state.
    uint8_t phdr[kHeaderLen];
    size_t phdr_done = 0;
    bool phdr_ok = false;
    FrameHeader ph;
    size_t recvd = 0;

    while (shdr_done < kHeaderLen || sent < slen || !phdr_ok || recvd < rlen) {
        pollfd pfd;
        pfd.fd = fd_;
        pfd.events = 0;
        if (shdr_done < kHeaderLen || sent < slen) pfd.events |= POLLOUT;
        if (!phdr_ok || recvd < rlen) pfd.events |= POLLIN;
        pfd.revents = 0;
        int rc = poll(&pfd, 1, -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            Fail(std::string("poll failed: ") + strerror(errno));
        }
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) Fail("exchange: socket error");
        if (pfd.revents & POLLOUT) {
            const uint8_t *msgp;
            size_t msgn;
            if (shdr_done < kHeaderLen) {
                msgp = shdr + shdr_done;
                msgn = kHeaderLen - shdr_done;
            } else {
                msgp = (const uint8_t *)sbuf + sent;
                msgn = slen - sent;
                if (msgn > (1u << 18)) msgn = 1u << 18;
            }
            ssize_t n = send(fd_, msgp, msgn, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
                Fail(std::string("exchange send failed: ") + strerror(errno));
            if (n > 0) {
                if (shdr_done < kHeaderLen) shdr_done += (size_t)n;
                else sent += (size_t)n;
            }
        }
        if (pfd.revents & (POLLIN | POLLHUP)) {
            if (!phdr_ok) {
                ssize_t n = recv(fd_, phdr + phdr_done, kHeaderLen - phdr_done, MSG_DONTWAIT);
                if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
                    Fail(std::string("exchange recv failed: ") + strerror(errno));
                if (n == 0) Fail("exchange: peer closed the connection");
                if (n > 0) {
                    phdr_done += (size_t)n;
                    if (phdr_done == kHeaderLen) {
                        ph = GetHeader(phdr);
                        if (ph.phase != (uint8_t)phase)
                            Fail("transport desync: expected phase " + std::to_string(phase) +
                                " got " + std::to_string((int)ph.phase));
                        if (ph.len != (uint32_t)rlen)
                            Fail("transport desync: expected len " + std::to_string(rlen) +
                                " got " + std::to_string(ph.len));
                        phdr_ok = true;
                    }
                }
            } else if (recvd < rlen) {
                ssize_t n = recv(fd_, (uint8_t *)rbuf + recvd, rlen - recvd, MSG_DONTWAIT);
                if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
                    Fail(std::string("exchange recv failed: ") + strerror(errno));
                if (n == 0) Fail("exchange: peer closed the connection");
                if (n > 0) recvd += (size_t)n;
            }
        }
    }
    counters_[phase].bytes_sent += (int64_t)slen;
    counters_[phase].rounds += 1;
    counters_[phase].bytes_recv += (int64_t)rlen;
    counters_[phase].msgs_recv += 1;
    ShimWait(phase, ph.send_ts_ns, rlen);
}

int64_t Transport::TotalWaitNs() const {
    int64_t t = 0;
    for (int i = 0; i < kNumPhases; i++) t += counters_[i].wait_ns;
    return t;
}

int64_t Transport::TotalBytesSent() const {
    int64_t t = 0;
    for (int i = 0; i < kNumPhases; i++) t += counters_[i].bytes_sent;
    return t;
}

int64_t Transport::TotalBytesRecv() const {
    int64_t t = 0;
    for (int i = 0; i < kNumPhases; i++) t += counters_[i].bytes_recv;
    return t;
}

int64_t Transport::TotalRounds() const {
    int64_t t = 0;
    for (int i = 0; i < kNumPhases; i++) t += counters_[i].rounds;
    return t;
}

int ListenOn(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        fprintf(stderr, "socket failed\n");
        exit(1);
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons((uint16_t)port);
    if (bind(fd, (sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 4) != 0) {
        fprintf(stderr, "cannot listen on port %d: %s\n", port, strerror(errno));
        exit(1);
    }
    return fd;
}

int AcceptOnce(int listen_fd) {
    const int fd = accept(listen_fd, nullptr, nullptr);
    if (fd >= 0) {
        TuneSocket(fd);
        return fd;
    }
    switch (errno) {
        case EINTR:
        case ECONNABORTED:
        case EPROTO:
        case EAGAIN: return -1;
        case EMFILE:
        case ENFILE:
        case ENOBUFS:
        case ENOMEM:
            // Out of descriptors or memory: back off briefly; a connection
            // that closes meanwhile frees a descriptor.
            fprintf(stderr, "accept: %s, backing off\n", strerror(errno));
            usleep(100 * 1000);
            return -1;
        default:
            // The listen socket itself is unusable (EBADF, EINVAL, ENOTSOCK,
            // EOPNOTSUPP, EFAULT, ...).
            fprintf(stderr, "accept failed: %s\n", strerror(errno));
            exit(1);
    }
}

int AcceptConn(int listen_fd) {
    for (;;) {
        const int fd = AcceptOnce(listen_fd);
        if (fd >= 0) return fd;
    }
}

void SetIoTimeout(int fd, int seconds) {
    timeval tv;
    tv.tv_sec = seconds;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

int ConnectRetry(const std::string &host, int port, int retries, int retry_sleep_ms) {
    for (int attempt = 0; attempt < retries; attempt++) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) continue;
        sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            fprintf(stderr, "invalid host %s (use IP)\n", host.c_str());
            exit(1);
        }
        if (connect(fd, (sockaddr *)&addr, sizeof(addr)) == 0) {
            TuneSocket(fd);
            return fd;
        }
        close(fd);
        usleep(retry_sleep_ms * 1000);
    }
    fprintf(stderr, "cannot connect to %s:%d\n", host.c_str(), port);
    exit(1);
}

}  // namespace p2rag
