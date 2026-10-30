// Network probe over the real transport: measures the RTT and the
// bandwidth of one link, so every cross-host measurement carries the link
// it ran on.
//
// Responder: p2rag_probe --listen P [--delay-ns N --bw-bytes-per-s B]
//   serves one probe connection, then exits.
// Prober:    p2rag_probe --host H --port P [--pings 1000] [--mib 64]
//            [--reps 3] [--delay-ns N --bw-bytes-per-s B]
//   prints one JSON line: the median, P5 and P95 of the 1-byte ping-pong
//   RTT, and the bandwidth of a --mib MiB transfer in each direction (the
//   median over --reps transfers; the transfer time is measured from the
//   request to the last byte or the acknowledgment, minus one median RTT).
//
// The shim flags emulate a link (both ends must use the same values); a
// probe of an emulated link checks the shim against its settings.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#include "common.h"
#include "transport.h"

using namespace p2rag;

namespace {

constexpr int kPhProbe = kPhUser;

double Median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double Quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    size_t i = (size_t)(q * (double)(v.size() - 1) + 0.5);
    return v[std::min(i, v.size() - 1)];
}

}  // namespace

int main(int argc, char **argv) {
    const int listen_port = (int)ArgInt(argc, argv, "--listen", 0);
    const std::string host = ArgStr(argc, argv, "--host", "");
    const int port = (int)ArgInt(argc, argv, "--port", 0);
    const uint32_t pings = (uint32_t)ArgInt(argc, argv, "--pings", 1000);
    const uint32_t mib = (uint32_t)ArgInt(argc, argv, "--mib", 64);
    const uint32_t reps = (uint32_t)ArgInt(argc, argv, "--reps", 3);
    const int64_t delay_ns = ArgInt(argc, argv, "--delay-ns", 0);
    const double bw_bps = (double)ArgInt(argc, argv, "--bw-bytes-per-s", 0);
    if ((listen_port == 0) == (host.empty() || port == 0) || pings == 0 || mib == 0 || mib > 1024 ||
        reps == 0) {
        fprintf(stderr,
            "p2rag_probe --listen P | --host H --port P [--pings 1000] [--mib 64] [--reps 3]\n"
            "  [--delay-ns N --bw-bytes-per-s B]\n");
        return 1;
    }
    if (listen_port != 0) {
        const int lfd = ListenOn(listen_port);
        printf("READY\n");
        fflush(stdout);
        Transport t(AcceptConn(lfd), delay_ns, bw_bps);
        uint32_t hdr[3];
        t.Recv(kPhProbe, hdr, sizeof(hdr));
        uint8_t b = 0;
        for (uint32_t i = 0; i < hdr[0]; i++) {
            t.Recv(kPhProbe, &b, 1);
            t.Send(kPhProbe, &b, 1);
        }
        std::vector<uint8_t> buf((size_t)hdr[1] << 20, 0x5a);
        for (uint32_t r = 0; r < hdr[2]; r++) {
            t.Recv(kPhProbe, buf.data(), buf.size());  // upload
            t.Send(kPhProbe, &b, 1);
            t.Recv(kPhProbe, &b, 1);  // download request
            t.Send(kPhProbe, buf.data(), buf.size());
        }
        return 0;
    }
    Transport t(ConnectRetry(host, port, 600, 100), delay_ns, bw_bps);
    const uint32_t hdr[3] = {pings, mib, reps};
    t.Send(kPhProbe, hdr, sizeof(hdr));
    std::vector<double> rtt(pings);
    uint8_t b = 1;
    for (uint32_t i = 0; i < pings; i++) {
        const int64_t s = NowNs();
        t.Send(kPhProbe, &b, 1);
        t.Recv(kPhProbe, &b, 1);
        rtt[i] = (double)(NowNs() - s) / 1e6;
    }
    const double rtt_med = Median(rtt);
    const size_t bytes = (size_t)mib << 20;
    std::vector<uint8_t> buf(bytes, 0xa5);
    std::vector<double> up(reps), down(reps);
    for (uint32_t r = 0; r < reps; r++) {
        int64_t s = NowNs();
        t.Send(kPhProbe, buf.data(), bytes);
        t.Recv(kPhProbe, &b, 1);
        double ms = (double)(NowNs() - s) / 1e6 - rtt_med;
        up[r] = (double)bytes * 8 / (std::max(ms, 1e-3) * 1e3);  // Mbit/s
        s = NowNs();
        t.Send(kPhProbe, &b, 1);
        t.Recv(kPhProbe, buf.data(), bytes);
        ms = (double)(NowNs() - s) / 1e6 - rtt_med;
        down[r] = (double)bytes * 8 / (std::max(ms, 1e-3) * 1e3);
    }
    JsonLine j;
    j.Add("host", host);
    j.Add("pings", (int64_t)pings);
    j.Add("rtt_med_ms", rtt_med);
    j.Add("rtt_p5_ms", Quantile(rtt, 0.05));
    j.Add("rtt_p95_ms", Quantile(rtt, 0.95));
    j.Add("mib", (int64_t)mib);
    j.Add("reps", (int64_t)reps);
    j.Add("up_mbps", Median(up));
    j.Add("down_mbps", Median(down));
    printf("%s\n", j.Render().c_str());
    return 0;
}
