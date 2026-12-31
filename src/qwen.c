#define _POSIX_C_SOURCE 200809L
#include "qwen.h"
#include "kernels.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *alloc64(size_t elems) {
  size_t bytes = ((elems * sizeof(float)) + 63ULL) & ~63ULL;
  if (bytes == 0) bytes = 64;
  float *p = (float *)aligned_alloc(64, bytes);
  if (!p) { perror("aligned_alloc"); exit(1); }
  memset(p, 0, bytes);
  return p;
}

static inline float sigmoid_s(float x) {
  if (x < -80.0f) return 0.0f;
  if (x >  80.0f) return 1.0f;
  return 1.0f / (1.0f + expf(-x));
}

static inline float softplus_s(float x) {
  if (x > 20.0f) return x;
  return log1pf(expf(x));
}

static void linear_f32(const float *X, const float *W, float *Y,
                       int64_t N, int64_t out_d, int64_t in_d,
                       float *wt_scratch, int64_t nthreads) {
  if (N < 6) {
    for (int64_t t = 0; t < N; t++) {
      gemv_mt((float *)W, (float *)(X + t * in_d), Y + t * out_d,
              out_d, in_d, nthreads);
    }
    return;
  }
  for (int64_t r = 0; r < out_d; r++) {
    const float *wr = W + r * in_d;
    for (int64_t c = 0; c < in_d; c++) wt_scratch[c * out_d + r] = wr[c];
  }
  memset(Y, 0, (size_t)N * (size_t)out_d * sizeof(float));
  int64_t Nc = ((out_d + 15) & ~15LL); if (Nc > 2048) Nc = 2048;
  int64_t Mc = (((N + 5) / 6) * 6);    if (Mc > 288)  Mc = 288;
  int64_t Kc = (in_d > 384) ? 384 : in_d;
  gemm_mt((float *)X, wt_scratch, Y, N, out_d, in_d, Nc, Mc, Kc, nthreads);
}

static void qwen35_init_rope(Qwen35Model *m) {
  int64_t half = m->cfg.rope_dim / 2;
  m->cos_tab = alloc64((size_t)m->cfg.max_seq * (size_t)half);
  m->sin_tab = alloc64((size_t)m->cfg.max_seq * (size_t)half);
  for (int64_t p = 0; p < m->cfg.max_seq; p++) {
    for (int64_t i = 0; i < half; i++) {
      double inv_freq = 1.0 / pow(m->cfg.rope_theta, (2.0 * (double)i) / (double)m->cfg.rope_dim);
      double ang = (double)p * inv_freq;
      m->cos_tab[p * half + i] = (float)cos(ang);
      m->sin_tab[p * half + i] = (float)sin(ang);
    }
  }
}

int qwen35_load_gguf(Qwen35Model *m, GgufFile *gf, const char *path, int64_t max_seq) {
  memset(m, 0, sizeof(*m));
  if (gguf_open(gf, path) != 0) return -1;

  const GgufTensor *emb = gguf_find(gf, "token_embd.weight");
  if (!emb || emb->type != 0) {
    fprintf(stderr, "Missing or non-F32 token_embd.weight\n");
    return -1;
  }

  Qwen35Config *c = &m->cfg;
  c->hidden_size        = (int64_t)emb->ne[0];
  c->vocab_size         = (int64_t)emb->ne[1];
  c->num_layers         = gf->block_count;
  c->intermediate_size  = gf->feed_forward_length;
  c->full_attn_interval = gf->full_attn_interval;
  c->attn_q_heads       = gf->head_count;
  c->attn_kv_heads      = gf->head_count_kv;
  c->attn_head_dim      = gf->head_dim ? gf->head_dim : 256;
  c->rope_dim           = gf->rope_dim ? gf->rope_dim : 64;
  c->rope_theta         = gf->rope_theta;
  c->conv_k             = gf->ssm_conv_kernel;
  c->lin_k_dim          = gf->ssm_state_size ? gf->ssm_state_size : 128;
  c->lin_k_heads        = gf->ssm_group_count ? gf->ssm_group_count : 16;
  c->lin_v_heads        = gf->ssm_time_step_rank ? gf->ssm_time_step_rank : 16;
  c->lin_v_dim          = gf->ssm_inner_size ? (gf->ssm_inner_size / c->lin_v_heads) : c->lin_k_dim;
  c->rms_eps            = gf->rms_eps;
  c->max_seq            = max_seq;
  c->chunk_size         = 48;
  c->flash_br           = 48;
  c->flash_bc           = 64;

  const int64_t H = c->hidden_size, I = c->intermediate_size;
  m->embed_tokens = emb->data;
  m->final_norm   = gguf_require_f32(gf, "output_norm.weight", H);
  const GgufTensor *out_t = gguf_find(gf, "output.weight");
  m->lm_head      = (out_t && out_t->type == 0) ? out_t->data : m->embed_tokens;

  m->layers = (Qwen35LayerWeights *)calloc((size_t)c->num_layers, sizeof(Qwen35LayerWeights));
  char name[128];

  for (int64_t l = 0; l < c->num_layers; l++) {
    Qwen35LayerWeights *lw = &m->layers[l];

    snprintf(name, sizeof(name), "blk.%ld.attn_norm.weight", (long)l);
    lw->input_layernorm = gguf_require_f32(gf, name, H);

    snprintf(name, sizeof(name), "blk.%ld.post_attention_norm.weight", (long)l);
    const GgufTensor *pan = gguf_find(gf, name);
    if (!pan) {
      snprintf(name, sizeof(name), "blk.%ld.ffn_norm.weight", (long)l);
      pan = gguf_find(gf, name);
    }
    if (!pan || pan->type != 0) {
      fprintf(stderr, "Missing post_attention_norm / ffn_norm at layer %ld\n", (long)l);
      return -1;
    }
    lw->post_attention_layernorm = pan->data;

    snprintf(name, sizeof(name), "blk.%ld.ffn_gate.weight", (long)l);
    lw->gate_proj = gguf_require_f32(gf, name, I * H);
    snprintf(name, sizeof(name), "blk.%ld.ffn_up.weight", (long)l);
    lw->up_proj   = gguf_require_f32(gf, name, I * H);
    snprintf(name, sizeof(name), "blk.%ld.ffn_down.weight", (long)l);
    lw->down_proj = gguf_require_f32(gf, name, H * I);

    snprintf(name, sizeof(name), "blk.%ld.attn_q.weight", (long)l);
    if (gguf_find(gf, name) != NULL) {
      lw->is_full_attn = 1;
      int64_t hd = c->attn_head_dim, qtot = c->attn_q_heads * hd, kvtot = c->attn_kv_heads * hd;

      lw->q_proj = gguf_require_f32(gf, name, 2 * qtot * H);
      snprintf(name, sizeof(name), "blk.%ld.attn_k.weight", (long)l);
      lw->k_proj = gguf_require_f32(gf, name, kvtot * H);
      snprintf(name, sizeof(name), "blk.%ld.attn_v.weight", (long)l);
      lw->v_proj = gguf_require_f32(gf, name, kvtot * H);
      snprintf(name, sizeof(name), "blk.%ld.attn_output.weight", (long)l);
      lw->o_proj = gguf_require_f32(gf, name, H * qtot);
      snprintf(name, sizeof(name), "blk.%ld.attn_q_norm.weight", (long)l);
      lw->q_norm = gguf_require_f32(gf, name, hd);
      snprintf(name, sizeof(name), "blk.%ld.attn_k_norm.weight", (long)l);
      lw->k_norm = gguf_require_f32(gf, name, hd);
    } else {
      lw->is_full_attn = 0;
      int64_t qkv_d = 2 * c->lin_k_heads * c->lin_k_dim + c->lin_v_heads * c->lin_v_dim;
      int64_t v_tot = c->lin_v_heads * c->lin_v_dim;

      snprintf(name, sizeof(name), "blk.%ld.attn_qkv.weight", (long)l);
      lw->in_proj_qkv   = gguf_require_f32(gf, name, qkv_d * H);
      snprintf(name, sizeof(name), "blk.%ld.attn_gate.weight", (long)l);
      lw->in_proj_z     = gguf_require_f32(gf, name, v_tot * H);
      snprintf(name, sizeof(name), "blk.%ld.ssm_beta.weight", (long)l);
      lw->in_proj_b     = gguf_require_f32(gf, name, c->lin_v_heads * H);
      snprintf(name, sizeof(name), "blk.%ld.ssm_alpha.weight", (long)l);
      lw->in_proj_a     = gguf_require_f32(gf, name, c->lin_v_heads * H);
      snprintf(name, sizeof(name), "blk.%ld.ssm_a", (long)l);
      lw->ssm_a         = gguf_require_f32(gf, name, c->lin_v_heads);
      snprintf(name, sizeof(name), "blk.%ld.ssm_dt.bias", (long)l);
      lw->dt_bias       = gguf_require_f32(gf, name, c->lin_v_heads);
      snprintf(name, sizeof(name), "blk.%ld.ssm_norm.weight", (long)l);
      lw->deltanet_norm = gguf_require_f32(gf, name, c->lin_v_dim);
      snprintf(name, sizeof(name), "blk.%ld.ssm_out.weight", (long)l);
      lw->out_proj      = gguf_require_f32(gf, name, H * v_tot);

      snprintf(name, sizeof(name), "blk.%ld.ssm_conv1d.weight", (long)l);
      const float *cw_raw = gguf_require_f32(gf, name, qkv_d * c->conv_k);
      float *cw_t = alloc64((size_t)c->conv_k * (size_t)qkv_d);
      for (int64_t ch = 0; ch < qkv_d; ch++)
        for (int64_t k = 0; k < c->conv_k; k++)
          cw_t[k * qkv_d + ch] = cw_raw[ch * c->conv_k + k];
      lw->conv_weight = cw_t;

      snprintf(name, sizeof(name), "blk.%ld.ssm_conv1d.bias", (long)l);
      const GgufTensor *cb = gguf_find(gf, name);
      lw->conv_bias = (cb && cb->type == 0) ? cb->data : NULL;
    }
  }

  qwen35_init_rope(m);
  return 0;
}

void qwen35_state_init(Qwen35State *st, const Qwen35Config *c, int64_t max_batch) {
  memset(st, 0, sizeof(*st));
  st->max_batch = max_batch;
  st->k_cache = (float **)calloc((size_t)c->num_layers, sizeof(float *));
  st->v_cache = (float **)calloc((size_t)c->num_layers, sizeof(float *));
  st->delta_S = (float **)calloc((size_t)c->num_layers, sizeof(float *));
  st->conv_st = (float **)calloc((size_t)c->num_layers, sizeof(float *));

  int64_t qkv_lin = 2 * c->lin_k_heads * c->lin_k_dim + c->lin_v_heads * c->lin_v_dim;
  int64_t v_tot   = c->lin_v_heads * c->lin_v_dim;
  int64_t q_tot   = c->attn_q_heads * c->attn_head_dim;
  int64_t max_w   = qkv_lin;
  if (2 * q_tot > max_w) max_w = 2 * q_tot;
  if (c->intermediate_size > max_w) max_w = c->intermediate_size;

  for (int64_t l = 0; l < c->num_layers; l++) {
    int is_full = ((l + 1) % c->full_attn_interval == 0);
    if (is_full) {
      size_t kv_el = (size_t)c->attn_kv_heads * (size_t)c->max_seq * (size_t)c->attn_head_dim;
      st->k_cache[l] = alloc64(kv_el);
      st->v_cache[l] = alloc64(kv_el);
    } else {
      st->delta_S[l] = alloc64((size_t)c->lin_v_heads * (size_t)c->lin_k_dim * (size_t)c->lin_v_dim);
      st->conv_st[l] = alloc64((size_t)(c->conv_k - 1) * (size_t)qkv_lin);
    }
  }

  st->x      = alloc64((size_t)max_batch * (size_t)c->hidden_size);
  st->x_norm = alloc64((size_t)max_batch * (size_t)c->hidden_size);
  st->buf_a  = alloc64((size_t)max_batch * (size_t)max_w);
  st->buf_b  = alloc64((size_t)max_batch * (size_t)max_w);
  st->buf_c  = alloc64((size_t)max_batch * (size_t)max_w);
  st->buf_d  = alloc64((size_t)max_batch * (size_t)max_w);
  st->buf_e  = alloc64((size_t)max_batch * (size_t)(q_tot > v_tot ? q_tot : v_tot));
  st->logits = alloc64((size_t)c->vocab_size);
}

void qwen35_forward(const Qwen35Model *m, Qwen35State *st,
                    const int32_t *tokens, int64_t N, int64_t nthreads) {
  const Qwen35Config *c = &m->cfg;
  const int64_t H = c->hidden_size;
  const int64_t I = c->intermediate_size;
  const int64_t pos0 = st->pos;
  const int64_t qkv_lin_dim = (c->lin_k_heads * 2) * c->lin_k_dim + c->lin_v_heads * c->lin_v_dim;
  const int64_t lin_v_tot   = c->lin_v_heads * c->lin_v_dim;
  const int64_t attn_q_tot  = c->attn_q_heads * c->attn_head_dim;
  const int64_t attn_kv_tot = c->attn_kv_heads * c->attn_head_dim;

  int64_t max_proj_w = qkv_lin_dim;
  if (2 * attn_q_tot > max_proj_w) max_proj_w = 2 * attn_q_tot;
  if (I > max_proj_w) max_proj_w = I;
  float *wt_tmp = (N >= 6) ? alloc64((size_t)max_proj_w * (size_t)H) : NULL;

  float *b_raw   = alloc64((size_t)c->lin_v_heads * (size_t)N);
  float *a_raw   = alloc64((size_t)c->lin_v_heads * (size_t)N);
  float *g_hm    = alloc64((size_t)c->lin_v_heads * (size_t)N);
  float *beta_hm = alloc64((size_t)c->lin_v_heads * (size_t)N);

  embedding_lookup_f32(m->embed_tokens, tokens, st->x, N, H);

  for (int64_t l = 0; l < c->num_layers; l++) {
    const Qwen35LayerWeights *lw = &m->layers[l];
    rmsnorm_f32(st->x, lw->input_layernorm, st->x_norm, N, H, c->rms_eps, 0);

    if (lw->is_full_attn) {
      const int64_t hd   = c->attn_head_dim;
      const int64_t nqh  = c->attn_q_heads;
      const int64_t nkvh = c->attn_kv_heads;
      const float scale  = 1.0f / sqrtf((float)hd);

      float *qg_raw = st->buf_a;
      float *k_raw  = st->buf_b;
      float *v_raw  = st->buf_c;
      linear_f32(st->x_norm, lw->q_proj, qg_raw, N, 2 * attn_q_tot, H, wt_tmp, nthreads);
      linear_f32(st->x_norm, lw->k_proj, k_raw,  N, attn_kv_tot,    H, wt_tmp, nthreads);
      linear_f32(st->x_norm, lw->v_proj, v_raw,  N, attn_kv_tot,    H, wt_tmp, nthreads);

      float *Q_hm = st->buf_d;
      float *G_hm = st->buf_d + (size_t)N * (size_t)attn_q_tot;
      for (int64_t t = 0; t < N; t++) {
        for (int64_t h = 0; h < nqh; h++) {
          const float *src = qg_raw + (t * nqh + h) * (2 * hd);
          memcpy(Q_hm + (h * N + t) * hd, src,      (size_t)hd * sizeof(float));
          memcpy(G_hm + (h * N + t) * hd, src + hd, (size_t)hd * sizeof(float));
        }
        for (int64_t h = 0; h < nkvh; h++) {
          memcpy(st->k_cache[l] + (h * c->max_seq + pos0 + t) * hd,
                 k_raw + (t * nkvh + h) * hd, (size_t)hd * sizeof(float));
          memcpy(st->v_cache[l] + (h * c->max_seq + pos0 + t) * hd,
                 v_raw + (t * nkvh + h) * hd, (size_t)hd * sizeof(float));
        }
      }

      rmsnorm_f32(Q_hm, lw->q_norm, Q_hm, nqh * N, hd, c->rms_eps, 0);
      for (int64_t h = 0; h < nkvh; h++) {
        float *kh = st->k_cache[l] + (h * c->max_seq + pos0) * hd;
        rmsnorm_f32(kh, lw->k_norm, kh, N, hd, c->rms_eps, 0);
      }
      const int64_t half = c->rope_dim / 2;
      const float *cos_p = m->cos_tab + pos0 * half;
      const float *sin_p = m->sin_tab + pos0 * half;
      rope_apply_neox(Q_hm, cos_p, sin_p, N, nqh, hd, N * hd, c->rope_dim);
      rope_apply_neox(st->k_cache[l] + pos0 * hd, cos_p, sin_p,
                      N, nkvh, hd, c->max_seq * hd, c->rope_dim);

      float *O_hm = st->buf_e;
      if (N == 1) {
        GatedFlashAttnDecodeGQA(Q_hm, G_hm, st->k_cache[l], st->v_cache[l], O_hm,
                                pos0 + 1, c->max_seq, hd, nqh, nkvh,
                                scale, c->flash_bc, nthreads);
      } else {
        GatedFlashAttnPrefillGQA(Q_hm, G_hm, st->k_cache[l], st->v_cache[l], O_hm,
                                 N, pos0 + N, c->max_seq, hd, pos0, nqh, nkvh,
                                 scale, c->flash_br, c->flash_bc, nthreads);
      }

      float *O_tm = st->buf_a;
      for (int64_t t = 0; t < N; t++)
        for (int64_t h = 0; h < nqh; h++)
          memcpy(O_tm + (t * nqh + h) * hd, O_hm + (h * N + t) * hd, (size_t)hd * sizeof(float));

      linear_f32(O_tm, lw->o_proj, st->buf_b, N, H, attn_q_tot, wt_tmp, nthreads);
      vec_add_inplace_f32(st->x, st->buf_b, N * H);

    } else {
      const int64_t nkh = c->lin_k_heads, nvh = c->lin_v_heads;
      const int64_t dk  = c->lin_k_dim,   dv  = c->lin_v_dim;
      const int64_t q_dim = nkh * dk, k_dim = nkh * dk;

      float *qkv_raw = st->buf_a;
      float *qkv_act = st->buf_b;
      float *z_buf   = st->buf_c;

      linear_f32(st->x_norm, lw->in_proj_qkv, qkv_raw, N, qkv_lin_dim, H, wt_tmp, nthreads);
      linear_f32(st->x_norm, lw->in_proj_z,   z_buf,   N, lin_v_tot,   H, wt_tmp, nthreads);
      linear_f32(st->x_norm, lw->in_proj_b,   b_raw,   N, nvh,         H, wt_tmp, nthreads);
      linear_f32(st->x_norm, lw->in_proj_a,   a_raw,   N, nvh,         H, wt_tmp, nthreads);

      if (N == 1) {
        causal_conv1d_decode(qkv_raw, lw->conv_weight, lw->conv_bias,
                             st->conv_st[l], qkv_act, qkv_lin_dim, c->conv_k, 1);
      } else {
        causal_conv1d_prefill(qkv_raw, lw->conv_weight, lw->conv_bias,
                              st->conv_st[l], qkv_act, N, qkv_lin_dim, c->conv_k, 1);
      }

      float *Q_hm = st->buf_d;
      float *K_hm = Q_hm + (size_t)N * (size_t)q_dim;
      float *V_hm = K_hm + (size_t)N * (size_t)k_dim;
      for (int64_t t = 0; t < N; t++) {
        const float *row = qkv_act + t * qkv_lin_dim;
        for (int64_t h = 0; h < nkh; h++) {
          memcpy(Q_hm + (h * N + t) * dk, row + h * dk,         (size_t)dk * sizeof(float));
          memcpy(K_hm + (h * N + t) * dk, row + q_dim + h * dk, (size_t)dk * sizeof(float));
        }
        for (int64_t h = 0; h < nvh; h++) {
          memcpy(V_hm + (h * N + t) * dv, row + q_dim + k_dim + h * dv, (size_t)dv * sizeof(float));
        }
      }
      l2norm_f32(Q_hm, Q_hm, nkh * N, dk, c->rms_eps, 1.0f / sqrtf((float)dk));
      l2norm_f32(K_hm, K_hm, nkh * N, dk, c->rms_eps, 1.0f);

      for (int64_t t = 0; t < N; t++) {
        for (int64_t h = 0; h < nvh; h++) {
          float g_val = lw->ssm_a[h] * softplus_s(a_raw[t * nvh + h] + lw->dt_bias[h]);
          g_hm[h * N + t]    = (N == 1) ? expf(g_val) : g_val;
          beta_hm[h * N + t] = sigmoid_s(b_raw[t * nvh + h]);
        }
      }

      float *O_hm = st->buf_e;
      if (N == 1) {
        DeltaNetDecodeMultiHead(st->delta_S[l], Q_hm, K_hm, V_hm, O_hm,
                                beta_hm, g_hm, dk, nkh, nvh, nthreads);
      } else {
        DeltaNetPrefillMultiHead(st->delta_S[l], Q_hm, K_hm, V_hm, g_hm, beta_hm, O_hm,
                                 N, dk, dv, nkh, nvh, c->chunk_size, nthreads);
      }

      float *O_tm = st->buf_a;
      for (int64_t t = 0; t < N; t++)
        for (int64_t h = 0; h < nvh; h++)
          memcpy(O_tm + (t * nvh + h) * dv, O_hm + (h * N + t) * dv, (size_t)dv * sizeof(float));

      rmsnorm_gated_silu_f32(O_tm, z_buf, lw->deltanet_norm, O_tm, N * nvh, dv, c->rms_eps);
      linear_f32(O_tm, lw->out_proj, st->buf_b, N, H, lin_v_tot, wt_tmp, nthreads);
      vec_add_inplace_f32(st->x, st->buf_b, N * H);
    }

    rmsnorm_f32(st->x, lw->post_attention_layernorm, st->x_norm, N, H, c->rms_eps, 0);
    linear_f32(st->x_norm, lw->gate_proj, st->buf_a, N, I, H, wt_tmp, nthreads);
    linear_f32(st->x_norm, lw->up_proj,   st->buf_b, N, I, H, wt_tmp, nthreads);
    swiglu_f32(st->buf_a, st->buf_b, st->buf_a, N * I);
    linear_f32(st->buf_a, lw->down_proj, st->buf_b, N, H, I, wt_tmp, nthreads);
    vec_add_inplace_f32(st->x, st->buf_b, N * H);
  }

  float *last_x = st->x + (N - 1) * H;
  rmsnorm_f32(last_x, m->final_norm, st->x_norm, 1, H, c->rms_eps, 0);
  gemv_mt((float *)m->lm_head, st->x_norm, st->logits, c->vocab_size, H, nthreads);

  st->pos += N;
  free(wt_tmp);
  free(b_raw);
  free(a_raw);
  free(g_hm);
  free(beta_hm);
}