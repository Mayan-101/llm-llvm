#pragma once
#include "gguf.h"
#include <stdint.h>

typedef struct {
  int64_t vocab_size;
  int64_t hidden_size;
  int64_t intermediate_size;
  int64_t num_layers;
  int64_t full_attn_interval;
  int64_t attn_q_heads;
  int64_t attn_kv_heads;
  int64_t attn_head_dim;
  int64_t rope_dim;
  double  rope_theta;
  int64_t lin_k_heads;
  int64_t lin_v_heads;
  int64_t lin_k_dim;
  int64_t lin_v_dim;
  int64_t conv_k;
  float   rms_eps;
  int64_t max_seq;
  int64_t chunk_size;
  int64_t flash_br;
  int64_t flash_bc;
} Qwen35Config;

typedef struct {
  const float *input_layernorm;
  const float *post_attention_layernorm;

  const float *gate_proj;
  const float *up_proj;
  const float *down_proj;

  int is_full_attn;

  // Full attention
  const float *q_proj;
  const float *k_proj;
  const float *v_proj;
  const float *o_proj;
  const float *q_norm;
  const float *k_norm;

  // Gated DeltaNet
  const float *in_proj_qkv;
  const float *in_proj_z;
  const float *in_proj_b;
  const float *in_proj_a;
  float       *conv_weight; // heap-allocated [conv_k, qkv_dim] transpose
  const float *conv_bias;
  const float *ssm_a;       // GGUF stores -exp(A_log) directly
  const float *dt_bias;
  const float *deltanet_norm;
  const float *out_proj;
} Qwen35LayerWeights;

typedef struct {
  Qwen35Config cfg;
  const float *embed_tokens;
  const float *final_norm;
  const float *lm_head;
  Qwen35LayerWeights *layers;
  float *cos_tab;
  float *sin_tab;
} Qwen35Model;

typedef struct {
  int64_t pos;
  float **k_cache;
  float **v_cache;
  float **delta_S;
  float **conv_st;
  int64_t max_batch;
  float *x, *x_norm, *buf_a, *buf_b, *buf_c, *buf_d, *buf_e, *logits;
} Qwen35State;

int  qwen35_load_gguf(Qwen35Model *m, GgufFile *gf, const char *path, int64_t max_seq);
void qwen35_state_init(Qwen35State *st, const Qwen35Config *c, int64_t max_batch);
void qwen35_forward(const Qwen35Model *m, Qwen35State *st,
                    const int32_t *tokens, int64_t N, int64_t nthreads);