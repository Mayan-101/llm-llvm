#pragma once
#include <stdint.h>

// Runtime thread pool (kernels/runtime/pool.ll)
void pool_init(int64_t nthreads);
void pool_destroy(void);
void pool_dispatch(void (*fn)(int64_t tid, int64_t T, void *ctx), void *ctx);

// BLAS (kernels/blas/)
void gemm(float *a, float *b, float *c,
          int64_t M, int64_t N, int64_t K,
          int64_t Nc, int64_t Mc, int64_t Kc);
void gemm_mt(float *a, float *b, float *c,
             int64_t M, int64_t N, int64_t K,
             int64_t Nc, int64_t Mc, int64_t Kc, int64_t nthreads);
void gemv_single(float *w, float *x, float *y, int64_t N, int64_t K);
void gemv_mt(float *w, float *x, float *y, int64_t N, int64_t K, int64_t nthreads);

float fast_exp_s(float x);
float fast_log_f32(float x);
float fast_sigmoid_f32(float x);

void   transpose_2d(const float *src, float *dst, int64_t rows, int64_t cols);

// RoPE table init (kernels/ops/rope.ll)
void init_rope(float *cos_tab, float *sin_tab,
               int64_t max_seq, int64_t rope_dim, float rope_theta);
// Core ops (kernels/ops/)
void rmsnorm_f32(const float *x, const float *w, float *out,
                 int64_t rows, int64_t cols, float eps, int32_t add_one);
void rmsnorm_gated_silu_f32(const float *x, const float *z, const float *w, float *out,
                            int64_t rows, int64_t cols, float eps);
void l2norm_f32(const float *x, float *out,
                int64_t rows, int64_t cols, float eps, float scale);
void rope_apply_neox(float *x, const float *cos_tab, const float *sin_tab,
                     int64_t N, int64_t n_heads,
                     int64_t tok_stride, int64_t head_stride, int64_t rotary_dim);
void swiglu_f32(const float *gate, const float *up, float *out, int64_t n);
void vec_add_inplace_f32(float *dst, const float *src, int64_t n);
void causal_conv1d_decode(const float *x, const float *w, const float *bias,
                          float *state, float *out,
                          int64_t D, int64_t K, int32_t apply_silu);
void causal_conv1d_prefill(const float *x, const float *w, const float *bias,
                           float *state, float *out,
                           int64_t N, int64_t D, int64_t K, int32_t apply_silu);
void embedding_lookup_f32(const float *table, const int32_t *tokens, float *out,
                          int64_t N, int64_t dim);

// Attention — single head & multi-head GQA (kernels/attn/)
void DeltaNetDecodeHead(float *S, float *q, float *k, float *v, float *o,
                        float beta, float alpha, int64_t dimk);
void DeltaNetPrefillHead(float *S, const float *Q, const float *K, const float *V,
                         const float *g, const float *beta, float *O,
                         int64_t N, int64_t dk, int64_t dv, int64_t C, int64_t nthreads);
void DeltaNetPrefillMultiHead(float *S, const float *Q, const float *K, const float *V,
                              const float *g, const float *beta, float *O,
                              int64_t N, int64_t dk, int64_t dv,
                              int64_t n_k_heads, int64_t n_v_heads,
                              int64_t C, int64_t nthreads);
void DeltaNetDecodeMultiHead(float *S, const float *q, const float *k, const float *v,
                             float *o, const float *beta, const float *alpha,
                             int64_t dimk, int64_t n_k_heads, int64_t n_v_heads,
                             int64_t nthreads);

void GatedFlashAttnPrefillHead(const float *Q, const float *G, const float *K,
                               const float *V, float *O,
                               int64_t Nq, int64_t Nkv, int64_t d, int64_t pos_offset,
                               float scale, int64_t Br, int64_t Bc, int64_t nthreads);
void GatedFlashAttnDecodeHead(const float *Q, const float *G, const float *K_cache,
                              const float *V_cache, float *O,
                              int64_t Nkv, int64_t d, float scale, int64_t Bc);
void GatedFlashAttnPrefillGQA(const float *Q, const float *G, const float *K,
                              const float *V, float *O,
                              int64_t Nq, int64_t Nkv, int64_t kv_cap, int64_t d,
                              int64_t pos_offset, int64_t n_q_heads, int64_t n_kv_heads,
                              float scale, int64_t Br, int64_t Bc, int64_t nthreads);
void GatedFlashAttnDecodeGQA(const float *Q, const float *G, const float *K_cache,
                             const float *V_cache, float *O,
                             int64_t Nkv, int64_t kv_cap, int64_t d,
                             int64_t n_q_heads, int64_t n_kv_heads,
                             float scale, int64_t Bc, int64_t nthreads);