#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
  char    *name;
  uint32_t n_dims;
  uint64_t ne[4];
  uint32_t type;    // 0 == GGML_TYPE_F32
  uint64_t offset;  // relative to data section
  const float *data;
} GgufTensor;

typedef struct {
  void   *mmap_base;
  size_t  mmap_size;
  int     fd;

  uint32_t version;
  uint64_t alignment;
  uint64_t data_offset;

  // Parsed Qwen3.5 hyperparameters (with safe defaults if omitted)
  int64_t block_count;
  int64_t embedding_length;
  int64_t feed_forward_length;
  int64_t head_count;
  int64_t head_count_kv;
  int64_t head_dim;
  int64_t rope_dim;
  double  rope_theta;
  float   rms_eps;
  int64_t full_attn_interval;
  int64_t ssm_conv_kernel;
  int64_t ssm_state_size;
  int64_t ssm_group_count;
  int64_t ssm_time_step_rank;
  int64_t ssm_inner_size;

  // Decodable vocabulary strings from tokenizer.ggml.tokens (optional)
  char   **vocab;
  int64_t  vocab_len;
  int32_t  eos_token_id;

  GgufTensor *tensors;
  uint64_t    n_tensors;
} GgufFile;

int  gguf_open(GgufFile *gf, const char *path);
void gguf_close(GgufFile *gf);
const GgufTensor *gguf_find(const GgufFile *gf, const char *name);
const float *gguf_require_f32(const GgufFile *gf, const char *name, int64_t expected_elems);
void gguf_print_summary(const GgufFile *gf);