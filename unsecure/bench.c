// SPDX-License-Identifier: Apache-2.0
#define _POSIX_C_SOURCE 199309L

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define kDim 1024
#define kDefaultN 131072
#define kDefaultTopK 10
#define kSeed 114514

typedef struct {
    float score;
    int id;
} Entry;

static int cmp_desc(const void *a, const void *b) {
    float fa = ((const Entry *)a)->score;
    float fb = ((const Entry *)b)->score;
    if (fa > fb) return -1;
    if (fa < fb) return 1;
    return 0;
}

static inline double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1.0e-9;
}

int main() {
    srand(kSeed);

    const char *env_n = getenv("BENCH_N");
    const char *env_k = getenv("BENCH_TOPK");
    int n = env_n ? (int)strtol(env_n, NULL, 10) : kDefaultN;
    int top_k = env_k ? (int)strtol(env_k, NULL, 10) : kDefaultTopK;

    printf("Unsecure Retrieval Benchmark\n");
    printf("N: %d\n", n);
    printf("topK: %d\n", top_k);
    printf("Dim: %d\n", kDim);

    float *query = (float *)malloc(kDim * sizeof(float));
    float *docs = (float *)malloc((size_t)n * kDim * sizeof(float));
    Entry *entries = (Entry *)malloc((size_t)n * sizeof(Entry));

    for (int k = 0; k < kDim; ++k) query[k] = rand() / (float)RAND_MAX;
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < kDim; ++k) docs[(size_t)i * kDim + k] = rand() / (float)RAND_MAX;

    double start = get_time();

#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        float score = 0.0f;
        const float *doc = docs + (size_t)i * kDim;
        for (int k = 0; k < kDim; ++k) score += query[k] * doc[k];
        entries[i].score = score;
        entries[i].id = i;
    }

    qsort(entries, n, sizeof(Entry), cmp_desc);

    double end = get_time();

    printf("Time: %lf ms\n", (end - start) * 1e3);
    printf("Top-%d IDs:", top_k);
    for (int j = 0; j < top_k; ++j) printf(" %d", entries[j].id);
    printf("\n");

    free(query);
    free(docs);
    free(entries);
    return 0;
}
