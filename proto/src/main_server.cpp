// Server binary: one process per server (S0 and S1).
//
// Inputs: the public parameter file (--public) and this server's own
// directories: --share-dir holds E.bin, B.bin, K.bin and store.bin of this
// party only (plus the server's own qid mark, qid_mark), --qdir its
// per-attempt material (q<qid>a<attempt>.bin). The server opens nothing
// else; in particular it never sees the dealer's private directory or the
// other server's files.
//
// Startup: mmap E/B from the share dir, pretouch, load the key shares,
// build the PIR layouts of every k class, print STARTUP (the one-time
// costs) and READY, connect the peer channel (S1 connects to S0's
// listening peer port), then accept user connections one at a time and
// serve --queries requests across them. Each query's request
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
    // Ablation only: an alternative selection-profile table (the dealer must
    // load the same file).
    const std::string profile_file = ArgStr(argc, argv, "--profile-file", "");
    if (!profile_file.empty()) LoadProfileFile(profile_file.c_str());
    int peer_port = (int)ArgInt(argc, argv, "--peer-port", 0);
    int user_port = (int)ArgInt(argc, argv, "--user-port", 0);
    std::string peer_host = ArgStr(argc, argv, "--peer-host", "");
    // Shim settings per link: --delay-ns / --bw-bytes-per-s shape the
    // server-server link, --user-delay-ns / --user-bw-bytes-per-s the
    // link to the user (the user binary takes the same user-link values).
    int64_t delay_ns = ArgInt(argc, argv, "--delay-ns", 0);
    double bw_bps = (double)ArgInt(argc, argv, "--bw-bytes-per-s", 0);
    int64_t user_delay_ns = ArgInt(argc, argv, "--user-delay-ns", 0);
    double user_bw_bps = (double)ArgInt(argc, argv, "--user-bw-bytes-per-s", 0);
    int threads = (int)ArgInt(argc, argv, "--threads", 1);
    uint32_t attempts = (uint32_t)ArgInt(argc, argv, "--attempts", 2);
    std::string out = ArgStr(argc, argv, "--out", "");
    // The qid sequence starts at the durable mark in the share dir
    // (<share-dir>/qid_mark, or --qid-mark F); --qid-start may only raise
    // it (both servers must start at the same qid, e.g. the larger mark).
    const int64_t qstart_arg = ArgInt(argc, argv, "--qid-start", -1);
    const std::string mark_path = ArgStr(argc, argv, "--qid-mark", share_dir + "/qid_mark");
    const int pair_timeout_ms = (int)ArgInt(argc, argv, "--pair-timeout-ms", 5000);
    // Per-user plaintext extraction cap (documents); -1 = no limit.
    const int64_t budget_arg = ArgInt(argc, argv, "--budget", -1);
    if (party < 0 || pub_path.empty() || share_dir.empty() || N == 0 || peer_port == 0 ||
        user_port == 0 || budget_arg < -1) {
        fprintf(stderr,
            "p2rag_server --party 0|1 --public F --share-dir D [--qdir D] --N [--qid-start S] "
            "[--qid-mark F] [--queries Q] [--attempts A] [--budget DOCS] [--pair-timeout-ms T]\n"
            "  S0: --peer-port P   S1: --peer-host H --peer-port P\n"
            "  --user-port P --delay-ns N --bw-bytes-per-s B --threads T\n"
            "  --user-delay-ns N --user-bw-bytes-per-s B (shim of the user link)\n"
            "  --out stats.jsonl\n"
            "k comes from the user's request; supported k is the profile table's range\n"
            "for N. Every request consumes the next qid, whatever its outcome. The\n"
            "sequence starts at the durable mark (default <share-dir>/qid_mark, kept\n"
            "above every qid the server has sent a frame for); --qid-start below the\n"
            "mark is refused. S1 answers a named user without a half after T ms\n"
            "(default 5000) as unparsable.\n"
            "--budget caps the documents released per user id (default: no limit).\n"
            "Before READY the server prints one STARTUP line (JSON) with its one-time\n"
            "costs: corpus mapping and pretouch, key shares, PIR layouts.\n");
        return 1;
    }
    ServerState state;
    state.mark_path = mark_path;
    if (!LoadQidMark(mark_path, &state.mark)) {
        fprintf(stderr, "malformed qid mark %s\n", mark_path.c_str());
        return 1;
    }
    if (qstart_arg >= 0 && (uint64_t)qstart_arg < state.mark) {
        fprintf(stderr, "--qid-start %lld is below the qid mark %u: qids below it may be used\n",
            (long long)qstart_arg, state.mark);
        return 1;
    }
    state.next_qid = qstart_arg >= 0 ? (uint32_t)qstart_arg : state.mark;
    if (budget_arg >= 0) state.budget = (uint64_t)budget_arg;

    SetupMeta meta = LoadPublicMeta(pub_path);
    DcfInit(reinterpret_cast<const uint8_t (*)[16]>(meta.prg_state));
    if (meta.par.N != N || meta.par.m != kEmbdim) {
        fprintf(stderr, "setup N/m mismatch\n");
        return 1;
    }

    const int64_t t_map = NowNs();
    CorpusShares srv(N, kEmbdim, share_dir, threads);

    // Peer channel: S0 listens (and accepts only after READY, so the driver
    // can start S1 after seeing S0's READY), S1 connects with retries.
    int peer_fd;
    int user_lfd = ListenOn(user_port);
    int peer_lfd = -1;
    if (party == 0) {
        peer_lfd = ListenOn(peer_port);
    }
    const int64_t t_touch = NowNs();
    srv.Pretouch();
    const int64_t t_ready = NowNs();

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
    // PIR service over this corpus's store (needs the public salt); it
    // builds every class's layout here, before READY.
    const int64_t t_keys = NowNs();
    PirService pir(party, share_dir, N, meta.doc_len, meta.pir_salt);
    {
        JsonLine j;
        j.Add("party", (int64_t)party);
        j.Add("N", (int64_t)N);
        j.Add("threads", (int64_t)threads);
        j.Add("map_ms", (double)(t_touch - t_map) / 1e6);
        j.Add("pretouch_ms", (double)(t_ready - t_touch) / 1e6);
        j.Add("keys_ms", (double)(t_keys - t_ready) / 1e6);
        j.Add("pir_layout_ms", pir.layout_build_ms());
        j.Add("pir_layouts", (int64_t)pir.layout_count());
        j.Add("peak_rss_kb", PeakRssKb());
        j.Add("next_qid", (int64_t)state.next_qid);
        printf("STARTUP %s\n", j.Render().c_str());
    }
    printf("READY\n");
    fflush(stdout);
    if (party == 0) {
        peer_fd = AcceptConn(peer_lfd);
        close(peer_lfd);
    } else {
        peer_fd = ConnectRetry(peer_host, peer_port, 600, 100);
    }
    Transport peer(peer_fd, delay_ns, bw_bps);
    // All user connections in one serving session: requests are paired
    // by user (S0 names the user, S1 takes that user's next half); the qid
    // sequence and the budget counters run across connections.
    ServerSession session(party, srv, K.data(), qdir, attempts, &pir, peer, state, statsf);
    session.SetListener(user_lfd, user_delay_ns, user_bw_bps);
    session.SetPairTimeoutMs(pair_timeout_ms);
    const ServeResult rc = session.Serve(nq);
    close(user_lfd);
    if (statsf != nullptr) fclose(statsf);
    if (rc == ServeResult::kFatal) return 1;
    return 0;
}
