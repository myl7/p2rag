// Server binary: one process per server (S0 and S1).
//
// Startup: mmap E/B from the setup dir, connect the peer channel (S1
// connects to S0's listening peer port), pretouch, print READY, then accept
// the user connection and serve --queries queries.

#include <unistd.h>

#include <omp.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <thread>
#include <vector>

#include "common.h"
#include "dcf_wrap.h"
#include "dealer.h"
#include "delta.h"
#include "preproc.h"
#include "protocol.h"
#include "transport.h"

using namespace p2rag;

int main(int argc, char** argv) {
  int party = (int)ArgInt(argc, argv, "--party", -1);
  std::string setup_dir = ArgStr(argc, argv, "--setup-dir", "");
  std::string qdir = ArgStr(argc, argv, "--qdir", setup_dir);
  Params par;
  par.N = (uint32_t)ArgInt(argc, argv, "--N", 0);
  par.k = (uint32_t)ArgInt(argc, argv, "--k", 0);
  par.m = (uint32_t)ArgInt(argc, argv, "--m", kEmbdim);
  par.mode = (int)ArgInt(argc, argv, "--mode", 0);
  uint32_t qstart = (uint32_t)ArgInt(argc, argv, "--qid-start", 0);
  uint32_t nq = (uint32_t)ArgInt(argc, argv, "--queries", 1);
  int peer_port = (int)ArgInt(argc, argv, "--peer-port", 0);
  int user_port = (int)ArgInt(argc, argv, "--user-port", 0);
  std::string peer_host = ArgStr(argc, argv, "--peer-host", "");
  int64_t delay_ns = ArgInt(argc, argv, "--delay-ns", 0);
  double bw_bps = (double)ArgInt(argc, argv, "--bw-bytes-per-s", 0);
  int threads = (int)ArgInt(argc, argv, "--threads", 1);
  bool test_mode = ArgInt(argc, argv, "--test", 1) != 0;
  std::string out = ArgStr(argc, argv, "--out", "");
  std::string protocol = ArgStr(argc, argv, "--protocol", "beta");
  uint32_t delta_attempts = (uint32_t)ArgInt(argc, argv, "--delta-attempts", 2);
  int d_variant = (int)ArgInt(argc, argv, "--delta-variant", 0);
  if (party < 0 || setup_dir.empty() || par.N == 0 || par.k == 0 ||
      peer_port == 0 || user_port == 0) {
    fprintf(stderr,
            "spike_server --party 0|1 --setup-dir D [--qdir D] --N --k "
            "[--mode 0|1] [--qid-start S] [--queries Q]\n"
            "  S0: --peer-port P   S1: --peer-host H --peer-port P\n"
            "  --user-port P --delay-ns N --bw-bytes-per-s B --threads T\n"
            "  --test 0|1 --out stats.jsonl [--protocol delta "
            "--delta-variant 0|1]\n");
    return 1;
  }

  SetupMeta meta = LoadSetupMeta(setup_dir);
  DcfInit(reinterpret_cast<const uint8_t(*)[16]>(meta.prg_state));
  if (meta.par.N != par.N || meta.par.m != par.m) {
    fprintf(stderr, "setup N/m mismatch\n");
    return 1;
  }

  Server srv(party, par, setup_dir, threads);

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
  srv.SetPeer(&peer);

  int user_fd = AcceptConn(user_lfd);
  Transport user(user_fd, 0, 0);
  close(user_lfd);

  FILE* statsf = nullptr;
  if (!out.empty()) {
    statsf = fopen(out.c_str(), "w");
    if (statsf == nullptr) {
      fprintf(stderr, "cannot create %s\n", out.c_str());
      return 1;
    }
  }

  if (protocol == "delta") {
    // Payload key shares for this server.
    std::vector<uint64_t> K((size_t)par.N * 2);
    {
      char kpath[512];
      snprintf(kpath, sizeof(kpath), "%s/s%d/K.bin", setup_dir.c_str(),
               party);
      std::string kd = ReadFileBytes(kpath, (size_t)par.N * 16);
      if (kd.size() != (size_t)par.N * 16) {
        fprintf(stderr, "missing/short %s (rerun spike_dealer setup)\n",
                kpath);
        return 1;
      }
      memcpy(K.data(), kd.data(), kd.size());
    }
    std::vector<uint64_t> p_share(par.m);
    for (uint32_t q = 0; q < nq; q++) {
      user.Recv(kPhUser, p_share.data(), (size_t)par.m * 8);
      // The selection profile is a fixed public constant: the server
      // cross-checks its own table lookup (a missing profile fails loudly
      // here) against the material the dealer provisioned.
      DeltaParams dp = DeltaParams::FromProfile(par.N, par.k, d_variant);
      DeltaStats st;
      std::vector<uint32_t> positions;
      std::vector<uint64_t> payload;
      DeltaStatus rc = DeltaStatus::kError;
      uint32_t att = 0;
      for (; att < delta_attempts; att++) {
        DeltaMaterial mat;
        char mpath[512];
        snprintf(mpath, sizeof(mpath), "%s/s%d/d%ua%u.bin", qdir.c_str(),
                 party, qstart + q, att);
        if (!mat.LoadFile(mpath)) {
          fprintf(stderr, "cannot load %s\n", mpath);
          return 1;
        }
        if (mat.params().N != par.N || mat.params().k != par.k ||
            mat.params().variant != dp.variant ||
            memcmp(mat.params().lvl_m, dp.lvl_m, sizeof(dp.lvl_m)) != 0 ||
            memcmp(mat.params().caps, dp.caps, sizeof(dp.caps)) != 0) {
          fprintf(stderr,
                  "delta material params mismatch (dealer/server profile "
                  "tables disagree)\n");
          return 1;
        }
        st.provisioned_bytes += mat.provisioned_bytes();
        rc = RunDeltaAttempt(party, dp, srv.E_ptr(), srv.B_ptr(), K.data(),
                             p_share.data(), mat, peer, &st, &positions,
                             &payload);
        st.used_bytes += mat.used_bytes();
        if (rc != DeltaStatus::kRestart) break;
      }
      if (rc == DeltaStatus::kRestart) {
        // Restart-exhausted: distinct exit code so the driver regenerates
        // fresh material and retries the query.
        fprintf(stderr, "delta query %u restart-exhausted after %u "
                "attempts\n", q, att);
        return 3;
      }
      if (rc != DeltaStatus::kComplete) {
        fprintf(stderr, "delta query %u failed after %u attempts\n", q,
                att);
        return 1;
      }
      fprintf(stderr, "[delta srv%d] q%u done: e2e=%.1fms\n", party, q,
              (double)st.e2e_ns / 1e6);
      st.restarts = (int)att;
      // Output round (outside the server-side timing).
      user.Send(kPhUser, positions.data(), (size_t)par.k * 4);
      user.Send(kPhUser, payload.data(), (size_t)par.k * 3 * 8);
      if (statsf != nullptr)
        fprintf(statsf, "%s\n",
                DeltaStatsToJson(st, party, q, dp).c_str());
    }
    if (statsf != nullptr) fclose(statsf);
    return 0;
  }

  std::vector<uint64_t> p_share(par.m);
  for (uint32_t q = 0; q < nq; q++) {
    user.Recv(kPhUser, p_share.data(), (size_t)par.m * 8);
    QueryMaterial mat;
    char path[512];
    snprintf(path, sizeof(path), "%s/s%d/q%u.bin", qdir.c_str(), party,
             qstart + q);
    mat.LoadFile(path);
    int64_t t_recv = NowNs();
    std::vector<uint8_t> sel;
    QueryStats st = srv.RunQuery(p_share.data(), mat, test_mode, &sel);
    if (test_mode) {
      user.Send(kPhUser, sel.data(), par.N);
    } else {
      uint8_t ack = 0;
      user.Send(kPhUser, &ack, 1);
    }
    if (statsf != nullptr)
      fprintf(statsf, "%s\n",
              StatsToJson(st, party, q, par, mat).c_str());
  }
  if (statsf != nullptr) fclose(statsf);
  return 0;
}
