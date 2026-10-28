// Server binary: one process per server (S0 and S1).
//
// Inputs: the public parameter file (--public) and this server's own
// directories: --share-dir holds E.bin, B.bin, K.bin and store.bin of this
// party only, --qdir its per-attempt material (q<qid>a<attempt>.bin). The
// server opens nothing else; in particular it never sees the dealer's
// private directory or the other server's files.
//
// Startup: mmap E/B from the share dir, connect the peer channel (S1
// connects to S0's listening peer port), pretouch, print READY, then accept
// the user connection and serve --queries queries. Each query's request
// carries k and the query-vector shares; the selection profile is resolved
// from the request's k and cross-checked against the pre-generated
// material's class.

#include <unistd.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "common.h"
#include "dealer.h"
#include "pir.h"
#include "query.h"
#include "transport.h"

using namespace p2rag;

int main(int argc, char **argv) {
    int party = (int)ArgInt(argc, argv, "--party", -1);
    std::string pub_path = ArgStr(argc, argv, "--public", "");
    std::string share_dir = ArgStr(argc, argv, "--share-dir", "");
    std::string qdir = ArgStr(argc, argv, "--qdir", share_dir);
    uint32_t N = (uint32_t)ArgInt(argc, argv, "--N", 0);
    uint32_t nq = (uint32_t)ArgInt(argc, argv, "--queries", 1);
    int peer_port = (int)ArgInt(argc, argv, "--peer-port", 0);
    int user_port = (int)ArgInt(argc, argv, "--user-port", 0);
    std::string peer_host = ArgStr(argc, argv, "--peer-host", "");
    int64_t delay_ns = ArgInt(argc, argv, "--delay-ns", 0);
    double bw_bps = (double)ArgInt(argc, argv, "--bw-bytes-per-s", 0);
    int threads = (int)ArgInt(argc, argv, "--threads", 1);
    uint32_t attempts = (uint32_t)ArgInt(argc, argv, "--attempts", 2);
    std::string out = ArgStr(argc, argv, "--out", "");
    const uint32_t qstart = (uint32_t)ArgInt(argc, argv, "--qid-start", 0);
    // Per-user plaintext extraction cap (documents); -1 = no limit.
    const int64_t budget_arg = ArgInt(argc, argv, "--budget", -1);
    if (party < 0 || pub_path.empty() || share_dir.empty() || N == 0 || peer_port == 0 ||
        user_port == 0 || budget_arg < -1) {
        fprintf(stderr,
            "p2rag_server --party 0|1 --public F --share-dir D [--qdir D] --N [--qid-start S] "
            "[--queries Q] [--attempts A] [--budget DOCS]\n"
            "  S0: --peer-port P   S1: --peer-host H --peer-port P\n"
            "  --user-port P --delay-ns N --bw-bytes-per-s B --threads T\n"
            "  --out stats.jsonl\n"
            "k comes from the user's request; supported k is the profile table's range\n"
            "for N. Every request consumes the next qid (from --qid-start), whatever\n"
            "its outcome.\n"
            "--budget caps the documents released per user id (default: no limit).\n");
        return 1;
    }
    ServerState state;
    state.next_qid = qstart;
    if (budget_arg >= 0) state.budget = (uint64_t)budget_arg;

    SetupMeta meta = LoadPublicMeta(pub_path);
    DcfInit(reinterpret_cast<const uint8_t (*)[16]>(meta.prg_state));
    if (meta.par.N != N || meta.par.m != kEmbdim) {
        fprintf(stderr, "setup N/m mismatch\n");
        return 1;
    }

    CorpusShares srv(N, kEmbdim, share_dir, threads);

    // Peer channel: S0 listens (and accepts only after READY, so the driver
    // can start S1 after seeing S0's READY), S1 connects with retries.
    int peer_fd;
    int user_lfd = ListenOn(user_port);
    int peer_lfd = -1;
    if (party == 0) {
        peer_lfd = ListenOn(peer_port);
    }
    srv.Pretouch();
    printf("READY\n");
    fflush(stdout);
    if (party == 0) {
        peer_fd = AcceptConn(peer_lfd);
        close(peer_lfd);
    } else {
        peer_fd = ConnectRetry(peer_host, peer_port, 600, 100);
    }
    Transport peer(peer_fd, delay_ns, bw_bps);

    FILE *statsf = nullptr;
    if (!out.empty()) {
        statsf = fopen(out.c_str(), "w");
        if (statsf == nullptr) {
            fprintf(stderr, "cannot create %s\n", out.c_str());
            return 1;
        }
    }

    // Payload key shares for this server.
    std::vector<uint64_t> K((size_t)N * 2);
    {
        char kpath[512];
        snprintf(kpath, sizeof(kpath), "%s/K.bin", share_dir.c_str());
        std::string kd = ReadFileBytes(kpath, (size_t)N * 16);
        if (kd.size() != (size_t)N * 16) {
            fprintf(stderr, "missing/short %s (rerun p2rag_dealer setup)\n", kpath);
            return 1;
        }
        memcpy(K.data(), kd.data(), kd.size());
    }
    // PIR service over this corpus's store (needs the public salt).
    PirService pir(party, share_dir, N, meta.doc_len, meta.pir_salt);
    // User connections, one at a time, until --queries requests were
    // handled. A connection that sent an unparseable frame is closed and
    // the next one accepted; the qid sequence continues across them.
    ServeResult rc = ServeResult::kServed;
    do {
        Transport user(AcceptConn(user_lfd), 0, 0);
        rc = ServeConnection(
            party, srv, K.data(), qdir, nq, attempts, &pir, user, peer, state, statsf);
        if (rc == ServeResult::kUserClosed)
            fprintf(stderr, "[srv%d] user connection closed after an unparseable frame\n", party);
    } while (rc == ServeResult::kUserClosed && state.handled < nq);
    close(user_lfd);
    if (statsf != nullptr) fclose(statsf);
    if (rc == ServeResult::kFatal) return 1;
    return 0;
}
