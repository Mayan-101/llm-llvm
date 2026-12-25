#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <mkl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void gemm_mt(float *a, float *b, float *c,
                    int64_t M, int64_t N, int64_t K,
                    int64_t Nc, int64_t Mc, int64_t Kc,
                    int64_t nthreads);

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float *alloc_mat(size_t elems) {
  size_t bytes = ((elems * sizeof(float)) + 63ULL) & ~63ULL;
  float *p = (float *)aligned_alloc(64, bytes);
  if (!p) { perror("aligned_alloc"); exit(1); }
  return p;
}

static void fill_rand(float *p, size_t n, uint32_t seed) {
  uint32_t x = seed;
  for (size_t i = 0; i < n; i++) {
    x = x * 1664525u + 1013904223u;
    p[i] = ((float)(x >> 8) * (1.0f / 16777216.0f)) - 0.5f;
  }
}

static void run_mkl(const float *A, const float *B, float *C,
                    int64_t M, int64_t N, int64_t K) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
              (MKL_INT)M, (MKL_INT)N, (MKL_INT)K,
              1.0f, A, (MKL_INT)K,
              B, (MKL_INT)N,
              1.0f, C, (MKL_INT)N);
}

int main(int argc, char **argv) {
  if (argc < 8) {
    fprintf(stderr, "Usage: %s <both|ours|mkl> <M> <N> <K> <NC> <MC> <KC> [iters]\n", argv[0]);
    return 1;
  }
  int64_t nthreads = getenv("THREADS") ? atoll(getenv("THREADS")) : 4;
if (nthreads < 1) nthreads = 1;

  const char *mode = argv[1];
  int64_t M  = atoll(argv[2]), N  = atoll(argv[3]), K  = atoll(argv[4]);
  int64_t NC = atoll(argv[5]), MC = atoll(argv[6]), KC = atoll(argv[7]);
  int iters  = (argc >= 9) ? atoi(argv[8]) : 3;

  size_t nA = (size_t)M * (size_t)K;
  size_t nB = (size_t)K * (size_t)N;
  size_t nC = (size_t)M * (size_t)N;

  float *A  = alloc_mat(nA);
  float *B  = alloc_mat(nB);
  float *C1 = alloc_mat(nC);
  float *C2 = alloc_mat(nC);

  fill_rand(A, nA, 12345u);
  fill_rand(B, nB, 67890u);

  double flops = 2.0 * (double)M * (double)N * (double)K;

  if (strcmp(mode, "ours") == 0) {
    for (int it = 0; it < iters; it++) {
      memset(C1, 0, nC * sizeof(float));
      double t0 = now_sec();
      gemm_mt(A, B, C1, M, N, K, NC, MC, KC, nthreads);
      double dt = now_sec() - t0;
      printf("ours [%d]: %.4f s  (%.2f GFLOP/s)\n", it, dt, flops / (dt * 1e9));
    }
  } else if (strcmp(mode, "mkl") == 0) {
    for (int it = 0; it < iters; it++) {
      memset(C2, 0, nC * sizeof(float));
      double t0 = now_sec();
      run_mkl(A, B, C2, M, N, K);
      double dt = now_sec() - t0;
      printf("mkl  [%d]: %.4f s  (%.2f GFLOP/s)\n", it, dt, flops / (dt * 1e9));
    }
  } else if (strcmp(mode, "both") == 0) {
    // Warmup + correctness check
    memset(C1, 0, nC * sizeof(float));
    memset(C2, 0, nC * sizeof(float));
    gemm_mt(A, B, C1, M, N, K, NC, MC, KC, nthreads);
    run_mkl(A, B, C2, M, N, K);

    float max_err = 0.0f;
    for (size_t i = 0; i < nC; i++) {
      float err = fabsf(C1[i] - C2[i]);
      if (err > max_err) max_err = err;
    }
    printf("Verify (%ldx%ldx%ld): max_abs_err = %.3e\n", M, N, K, max_err);

    double best_ours = 1e30, best_mkl = 1e30;
    for (int it = 0; it < iters; it++) {
      memset(C1, 0, nC * sizeof(float));
      double t0 = now_sec();
      gemm_mt(A, B, C1, M, N, K, NC, MC, KC, nthreads);
      double dt1 = now_sec() - t0;
      if (dt1 < best_ours) best_ours = dt1;

      memset(C2, 0, nC * sizeof(float));
      t0 = now_sec();
      run_mkl(A, B, C2, M, N, K);
      double dt2 = now_sec() - t0;
      if (dt2 < best_mkl) best_mkl = dt2;
    }

    double gf_ours = flops / (best_ours * 1e9);
    double gf_mkl  = flops / (best_mkl  * 1e9);
    printf("Ours (best of %d): %.4f s  |  %.2f GFLOP/s\n", iters, best_ours, gf_ours);
    printf("MKL  (best of %d): %.4f s  |  %.2f GFLOP/s\n", iters, best_mkl,  gf_mkl);
    printf("Ratio: %.1f%% of single-threaded MKL\n", 100.0 * gf_ours / gf_mkl);
  } else {
    fprintf(stderr, "Unknown mode: %s\n", mode);
    return 1;
  }

  free(A); free(B); free(C1); free(C2);
  return 0;
}