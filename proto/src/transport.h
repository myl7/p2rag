// TCP transport with a one-way delay/bandwidth shim, per-phase counters.
//
// Shim semantics: each direction of a connection is a FIFO link with a
// one-way delay and a bandwidth. A message sent at time t starts
// transmitting at max(t, end of the previous message's transmission),
// takes framed_bytes / bandwidth, and arrives one_way_delay after its
// transmission ends. The receiver blocks until that arrival time. Both
// ends of a connection must use the same settings (each end shapes the
// direction it receives). The shim only exists so we never have to touch
// host networking (tc/netem are forbidden on the shared servers); it
// compares send timestamps with the local clock, so it is for single-host
// runs. For real cross-machine runs pass delay=0, bw=0 (pass-through).
//
// Rounds are counted inside the transport: one framed message = one round of
// sending by this party. The protocol batches everything it sends in one
// logical round into a single framed message, so both parties' counters
// agree per phase.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "common.h"

namespace p2rag {

enum PhaseId {
    kPhDot = 1,      // dot-product opening of the masked query
    kPhCheck = 2,    // public-check frame between the servers
    kPhUser = 6,     // user <-> server messages (not inter-server traffic)
    kPhShuffle = 7,  // secret shuffle (two directional steps)
    kPhLevel1 = 8,   // selection level 1
    kPhLevel2 = 9,   // selection level 2
    kPhLevel3 = 10,  // selection level 3
    kPhFinal = 11,   // final all-pairs stage
    kPhOut = 12,     // payload to user (outside server timing)
    kPhPir = 13,     // PIR batch request/answer on the user connection
};
constexpr int kNumPhases = 16;

struct PhaseCounters {
    int64_t bytes_sent = 0;  // payload bytes
    int64_t bytes_recv = 0;
    int64_t rounds = 0;   // framed messages sent
    int64_t wait_ns = 0;  // shim waiting while receiving
    int64_t msgs_recv = 0;
};

// Raised by a transport in throwing mode (SetThrowOnError) when the
// connection fails: the peer closed it mid-frame, a socket error, or a
// frame of the wrong phase or length where a fixed one was expected.
struct TransportError : std::runtime_error {
    explicit TransportError(const std::string &what) : std::runtime_error(what) {}
};

class Transport {
public:
    Transport() = default;
    // Takes ownership of fd. delay_ns: one-way delay; bw_bps: bytes/s, 0 =
    // unlimited. The shim is active iff delay_ns > 0 || bw_bps > 0.
    Transport(int fd, int64_t delay_ns, double bw_bps);
    ~Transport();
    Transport(const Transport &) = delete;
    Transport &operator=(const Transport &) = delete;

    // Sends one framed message (header: phase u8, send_ts i64, len u32).
    void Send(int phase, const void *buf, size_t len);

    // Receives one framed message of exactly `len` payload bytes; asserts the
    // phase tag matches.
    void Recv(int expect_phase, void *buf, size_t len);

    // Receives one framed message that is either phase_a with exactly len_a
    // bytes or phase_b with at most cap_b bytes (its true length is
    // returned in *len_b). Returns the phase of the message received, -1
    // for any other frame (its payload is not read; the connection is out
    // of sync and the caller must end it), or kRecvClosed when the peer
    // closed the connection before sending any byte of a frame. Used at the
    // query/PIR boundary of the user connection, where the next message
    // may be either kind.
    int RecvEither(int phase_a, void *buf_a, size_t len_a, int phase_b, void *buf_b, size_t cap_b,
        size_t *len_b);

    // Full-duplex exchange: sends one framed message while concurrently
    // receiving the peer's framed message (same phase). Both directions are
    // pumped with poll(), so simultaneous multi-MB messages cannot deadlock
    // on full socket buffers the way sequential send-then-recv can. Receives
    // exactly `rlen` payload bytes into rbuf.
    void Exchange(int phase, const void *sbuf, size_t slen, void *rbuf, size_t rlen);

    // By default a failed connection ends the process (print, exit 1); in
    // throwing mode it raises TransportError instead, so a server can drop
    // one user connection and keep serving.
    void SetThrowOnError(bool on) {
        throw_on_error_ = on;
    }

    int fd() const {
        return fd_;
    }
    PhaseCounters Get(int phase) const {
        return counters_[phase];
    }
    int64_t TotalWaitNs() const;
    // Totals over all phases.
    int64_t TotalBytesSent() const;
    int64_t TotalBytesRecv() const;
    int64_t TotalRounds() const;

    static constexpr int kRecvClosed = -2;

private:
    void SendAll(const void *buf, size_t len);
    void RecvAll(void *buf, size_t len);
    void ShimWait(int phase, int64_t send_ts_ns, size_t len);
    [[noreturn]] void Fail(const std::string &msg);

    int fd_ = -1;
    bool throw_on_error_ = false;
    int64_t delay_ns_ = 0;
    double bw_bps_ = 0;
    // Shim: end of the incoming direction's last transmission, in the
    // sender's send-timestamp clock.
    int64_t link_free_ns_ = 0;
    PhaseCounters counters_[kNumPhases];
};

// Socket helpers. All set TCP_NODELAY and generous buffers.
int ListenOn(int port);         // returns listen fd
int AcceptConn(int listen_fd);  // blocking; retries transient failures
// One accept: the new fd, or -1 on a transient failure (EINTR,
// ECONNABORTED, EPROTO; EMFILE, ENFILE, ENOBUFS, ENOMEM after a 100 ms
// back-off). Exits only when the listen socket is unusable.
int AcceptOnce(int listen_fd);
// Send and receive timeouts on a socket: a peer that stalls inside a frame
// for longer makes the blocking call fail.
void SetIoTimeout(int fd, int seconds);
int ConnectRetry(const std::string &host, int port, int retries, int retry_sleep_ms);

}  // namespace p2rag
