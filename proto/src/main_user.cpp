// User binary: plays the client. Generates query shares, sends [p] shares
// to both servers, receives the selection and payload shares, and in test
// mode verifies the result against the plaintext top-k computed from X.

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "common.h"
#include "prng.h"
#include "query.h"
#include "transport.h"

using namespace p2rag;

namespace {

const uint64_t *MapX(const std::string &path, size_t bytes) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    void *p = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "cannot mmap %s\n", path.c_str());
        exit(1);
    }
    return (const uint64_t *)p;
}

}  // namespace

int main(int argc, char **argv) {
    std::string host0 = ArgStr(argc, argv, "--host0", "127.0.0.1");
    std::string host1 = ArgStr(argc, argv, "--host1", "127.0.0.1");
    int port0 = (int)ArgInt(argc, argv, "--port0", 0);
    int port1 = (int)ArgInt(argc, argv, "--port1", 0);
    uint32_t nq = (uint32_t)ArgInt(argc, argv, "--queries", 1);
    uint32_t N = (uint32_t)ArgInt(argc, argv, "--N", 0);
    uint32_t k = (uint32_t)ArgInt(argc, argv, "--k", 0);
    uint32_t m = (uint32_t)ArgInt(argc, argv, "--m", kEmbdim);
    std::string x_file = ArgStr(argc, argv, "--x-file", "");
    bool test_mode = ArgInt(argc, argv, "--test", 1) != 0;
    std::string out = ArgStr(argc, argv, "--out", "");
    if (port0 == 0 || port1 == 0 || N == 0 || k == 0 || (test_mode && x_file.empty())) {
        fprintf(stderr,
            "p2rag_user --host0 H --port0 P --host1 H --port1 P --queries Q "
            "--N --k [--m 1024] [--x-file F] [--test 0|1] [--out verify.jsonl] "
            "[--seed hex32]\n");
        return 1;
    }
    uint8_t seed[16];
    ArgSeed16(argc, argv, "--seed", seed);

    const uint64_t *X = nullptr;
    size_t x_bytes = (size_t)N * m * 8;
    if (test_mode) X = MapX(x_file, x_bytes);

    int fd0 = ConnectRetry(host0, port0, 600, 100);
    int fd1 = ConnectRetry(host1, port1, 600, 100);
    Transport t0(fd0, 0, 0), t1(fd1, 0, 0);

    FILE *outf = nullptr;
    if (!out.empty()) outf = fopen(out.c_str(), "w");

    uint32_t mismatches_total = 0;
    uint32_t rejects = 0;
    std::vector<uint64_t> p(m), p0(m), p1(m);
    for (uint32_t q = 0; q < nq; q++) {
        uint8_t qseed[16];
        PrfStream::DeriveKey(seed, 0x7fffffffu + q, qseed);
        GenQueryFixed(qseed, m, p.data());
        // p shares: p0 uniform, p1 = p - p0. The request (k || p share) is
        // sent once per query; the servers keep p for every attempt.
        PrfStream(qseed).Bytes((uint64_t)m * 8, (uint64_t)m * 8, (uint8_t *)p0.data());
        for (uint32_t t = 0; t < m; t++) p1[t] = p[t] - p0[t];
        uint8_t req0[4 + (size_t)m * 8], req1[4 + (size_t)m * 8];
        memcpy(req0, &k, 4);
        memcpy(req1, &k, 4);
        memcpy(req0 + 4, p0.data(), (size_t)m * 8);
        memcpy(req1 + 4, p1.data(), (size_t)m * 8);
        t0.Send(kPhUser, req0, sizeof(req0));
        t1.Send(kPhUser, req1, sizeof(req1));

        // Each server replies with a status byte; on ok follow k positions
        // + payload shares.
        uint8_t st0 = 0, st1 = 0;
        t0.Recv(kPhUser, &st0, 1);
        t1.Recv(kPhUser, &st1, 1);
        if (st0 != kReplyOk || st1 != kReplyOk) {
            rejects += st0 != kReplyOk || st1 != kReplyOk;
            printf("query %u: REJECT (status %u/%u)\n", q, st0, st1);
            JsonLine j;
            j.Add("query", (int64_t)q);
            j.Add("rejected", (int64_t)1);
            if (outf != nullptr) fprintf(outf, "%s\n", j.Render().c_str());
            continue;
        }
        std::vector<uint32_t> pos0(k), pos1(k);
        std::vector<uint64_t> pl0((size_t)k * 3), pl1((size_t)k * 3);
        t0.Recv(kPhUser, pos0.data(), (size_t)k * 4);
        t0.Recv(kPhUser, pl0.data(), (size_t)k * 3 * 8);
        t1.Recv(kPhUser, pos1.data(), (size_t)k * 4);
        t1.Recv(kPhUser, pl1.data(), (size_t)k * 3 * 8);
        uint32_t mism = 0;
        bool agree = pos0 == pos1;
        if (!agree) {
            mism = N + 2;
        } else if (test_mode) {
            // The composite key w = u*2^b + j makes the output an exact top-k
            // by score with the index tie-break, so the check is exact.
            std::vector<uint8_t> want = PlainTopK(X, p.data(), N, m, k);
            std::vector<uint8_t> got(N, 0);
            for (uint32_t i = 0; i < k; i++) {
                uint64_t idx = pl0[i * 3] + pl1[i * 3];
                if (idx >= N) {
                    mism = N + 3;
                    break;
                }
                got[idx] = 1;
            }
            if (mism == 0)
                for (uint32_t jj = 0; jj < N; jj++) mism += got[jj] != want[jj];
        }
        mismatches_total += mism;
        JsonLine j;
        j.Add("query", (int64_t)q);
        j.Add("parties_agree", (int64_t)(agree ? 1 : 0));
        j.Add("mismatches", (int64_t)mism);
        printf("query %u: %s (%u mismatches)\n", q, mism == 0 ? "OK" : "FAIL", mism);
        if (outf != nullptr) fprintf(outf, "%s\n", j.Render().c_str());
    }
    if (outf != nullptr) fclose(outf);
    printf(
        "user done: %u queries, %u rejects, %u total mismatches\n", nq, rejects, mismatches_total);
    return (mismatches_total == 0 && rejects == 0) ? 0 : 1;
}
