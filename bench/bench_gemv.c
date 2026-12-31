#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <mkl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void gemv_single(float *w, float *x, float *y, int64_t N, int64_t K);
extern void gemv_mt(float *w, float *x, float *y, int64_t N, int64_t K, int64_t nthreads);

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float *alloc_f32(size_t count) {
    size_t bytes = count * sizeof(float);
    size_t aligned = (bytes + 63u) & ~(size_t)63u;
    if (aligned == 0) aligned = 64;
    float *p = (float *)aligned_alloc(64, aligned);
    if (!p) {
        fprintf(stderr, "aligned_alloc failed (%zu bytes)\n", aligned);
        exit(1);
    }
    return p;
}

static void fill_rand(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)(s >> 8) * (1.0f / 16777216.0f)) - 0.5f;
    }
}

static volatile uint8_t flush_sink = 0;
static void flush_cache(uint8_t *buf, size_t bytes) {
    uint8_t acc = 0;
    for (size_t i = 0; i < bytes; i += 64) {
        buf[i] = (uint8_t)(buf[i] + 1);
        acc ^= buf[i];
    }
    flush_sink = acc;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <ours|mkl|both> <N> <K> [iters]\n", argv[0]);
        return 1;
    }

    const char *mode = argv[1];
    int64_t N = atoll(argv[2]);
    int64_t K = atoll(argv[3]);
    int iters = (argc >= 5) ? atoi(argv[4]) : 20;
    if (iters < 1) iters = 1;

    int64_t nthreads = getenv("THREADS") ? atoll(getenv("THREADS")) : 4;
    if (nthreads < 1) nthreads = 1;

    int do_flush = getenv("FLUSH") ? atoi(getenv("FLUSH")) : 0;
    const size_t flush_bytes = 32u * 1024u * 1024u;
    uint8_t *flush_buf = do_flush ? (uint8_t *)malloc(flush_bytes) : NULL;
    if (flush_buf) memset(flush_buf, 1, flush_bytes);

    int run_ours = (strcmp(mode, "ours") == 0 || strcmp(mode, "both") == 0);
    int run_mkl  = (strcmp(mode, "mkl")  == 0 || strcmp(mode, "both") == 0);
    if (!run_ours && !run_mkl) {
        fprintf(stderr, "Mode must be ours, mkl, or both\n");
        return 1;
    }

    float *W  = alloc_f32((size_t)N * (size_t)K);
    float *x  = alloc_f32((size_t)K);
    float *y1 = alloc_f32((size_t)N);
    float *y2 = alloc_f32((size_t)N);

    fill_rand(W, (size_t)N * (size_t)K, 12345u);
    fill_rand(x, (size_t)K, 67890u);

    for (int64_t i = 0; i < N; i++) {
        y1[i] = -999.0f;
        y2[i] =  999.0f;
    }

    if (run_ours) {
        gemv_mt(W, x, y1, N, K, nthreads);
    }
    if (run_mkl) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (MKL_INT)N, (MKL_INT)K,
                    1.0f, W, (MKL_INT)K, x, 1, 0.0f, y2, 1);
    }

    if (run_ours && run_mkl) {
        float max_err = 0.0f;
        int64_t max_idx = 0;
        for (int64_t i = 0; i < N; i++) {
            float err = fabsf(y1[i] - y2[i]);
            if (err > max_err) {
                max_err = err;
                max_idx = i;
            }
        }
        printf("Verify (%ldx%ld): max_abs_err = %.3e (at y[%ld])\n",
               (long)N, (long)K, max_err, (long)max_idx);
    }

    double bytes = (double)((N * K) + K + N) * 4.0;
    double flops = 2.0 * (double)N * (double)K;
    double best_ours = 1e30, best_mkl = 1e30;

    if (run_ours) {
        for (int it = 0; it < iters; it++) {
            if (flush_buf) flush_cache(flush_buf, flush_bytes);
            double t0 = now_sec();
            gemv_mt(W, x, y1, N, K, nthreads);
            double dt = now_sec() - t0;
            if (dt < best_ours) best_ours = dt;
        }
        printf("Ours (best of %d): %7.3f ms  |  %6.2f GB/s  |  %6.2f GFLOP/s\n",
               iters, best_ours * 1e3, (bytes / best_ours) * 1e-9, (flops / best_ours) * 1e-9);
    }

    if (run_mkl) {
        for (int it = 0; it < iters; it++) {
            if (flush_buf) flush_cache(flush_buf, flush_bytes);
            double t0 = now_sec();
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (MKL_INT)N, (MKL_INT)K,
                        1.0f, W, (MKL_INT)K, x, 1, 0.0f, y2, 1);
            double dt = now_sec() - t0;
            if (dt < best_mkl) best_mkl = dt;
        }
        printf("MKL  (best of %d): %7.3f ms  |  %6.2f GB/s  |  %6.2f GFLOP/s\n",
               iters, best_mkl * 1e3, (bytes / best_mkl) * 1e-9, (flops / best_mkl) * 1e-9);
    }

    if (run_ours && run_mkl) {
        printf("Ratio: %.1f%% of MKL (%ld threads%s)\n",
               100.0 * (best_mkl / best_ours), (long)nthreads,
               do_flush ? ", cold LLC" : "");
    }

    free(flush_buf);
    free(W);
    free(x);
    free(y1);
    free(y2);
    return 0;
}