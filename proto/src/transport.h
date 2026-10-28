// TCP transport with a one-way delay/bandwidth shim, per-phase counters.
//
// Shim semantics: a message sent at time t is delivered to the receiver at
// t + one_way_delay + framed_bytes / bandwidth. The receiver blocks until
// that arrival time. The shim only exists so we never have to touch host
// networking (tc/netem are forbidden on the shared servers). For real
// cross-machine runs pass delay=0, bw=0 (pass-through).
//
// Rounds are counted inside the transport: one framed message = one round of
// sending by this party. The protocol batches everything it sends in one
// logical round into a single framed message, so both parties' counters
// agree per phase.

#pragma once

#include <stddef.h>
#include <stdint.h>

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
    // returned in *len_b). Returns the phase of the message received, or -1
    // for any other frame (its payload is not read; the connection is out
    // of sync and the caller must end it). Used at the query/PIR boundary
    // of the user connection, where the next message may be either kind.
    int RecvEither(int phase_a, void *buf_a, size_t len_a, int phase_b, void *buf_b, size_t cap_b,
        size_t *len_b);

    // Full-duplex exchange: sends one framed message while concurrently
    // receiving the peer's framed message (same phase). Both directions are
    // pumped with poll(), so simultaneous multi-MB messages cannot deadlock
    // on full socket buffers the way sequential send-then-recv can. Receives
    // exactly `rlen` payload bytes into rbuf.
    void Exchange(int phase, const void *sbuf, size_t slen, void *rbuf, size_t rlen);

    int fd() const {
        return fd_;
    }
    PhaseCounters Get(int phase) const {
        return counters_[phase];
    }
    int64_t TotalWaitNs() const;

private:
    void SendAll(const void *buf, size_t len);
    void RecvAll(void *buf, size_t len);
    void ShimWait(int phase, int64_t send_ts_ns, size_t len);

    int fd_ = -1;
    int64_t delay_ns_ = 0;
    double bw_bps_ = 0;
    PhaseCounters counters_[kNumPhases];
};

// Socket helpers. All set TCP_NODELAY and generous buffers.
int ListenOn(int port);         // returns listen fd
int AcceptConn(int listen_fd);  // blocking
int ConnectRetry(const std::string &host, int port, int retries, int retry_sleep_ms);

}  // namespace p2rag
