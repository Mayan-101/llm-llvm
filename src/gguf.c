#define _POSIX_C_SOURCE 200809L
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
  GGUF_TYPE_UINT8   = 0,  GGUF_TYPE_INT8    = 1,
  GGUF_TYPE_UINT16  = 2,  GGUF_TYPE_INT16   = 3,
  GGUF_TYPE_UINT32  = 4,  GGUF_TYPE_INT32   = 5,
  GGUF_TYPE_FLOAT32 = 6,  GGUF_TYPE_BOOL    = 7,
  GGUF_TYPE_STRING  = 8,  GGUF_TYPE_ARRAY   = 9,
  GGUF_TYPE_UINT64  = 10, GGUF_TYPE_INT64   = 11,
  GGUF_TYPE_FLOAT64 = 12,
};

typedef struct {
  const uint8_t *base;
  size_t pos;
  size_t len;
} Reader;

static int rd_bytes(Reader *r, void *dst, size_t n) {
  if (r->pos + n > r->len) return -1;
  if (dst) memcpy(dst, r->base + r->pos, n);
  r->pos += n;
  return 0;
}

static int rd_u32(Reader *r, uint32_t *v) { return rd_bytes(r, v, 4); }
static int rd_u64(Reader *r, uint64_t *v) { return rd_bytes(r, v, 8); }
static int rd_f32(Reader *r, float    *v) { return rd_bytes(r, v, 4); }

static char *rd_str(Reader *r) {
  uint64_t n = 0;
  if (rd_u64(r, &n) != 0 || r->pos + n > r->len) return NULL;
  char *s = (char *)malloc((size_t)n + 1);
  if (!s) return NULL;
  memcpy(s, r->base + r->pos, (size_t)n);
  s[n] = '\0';
  r->pos += (size_t)n;
  return s;
}

static int skip_val(Reader *r, uint32_t t) {
  switch (t) {
    case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL:
      return rd_bytes(r, NULL, 1);
    case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16:
      return rd_bytes(r, NULL, 2);
    case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32:
      return rd_bytes(r, NULL, 4);
    case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64:
      return rd_bytes(r, NULL, 8);
    case GGUF_TYPE_STRING: {
      uint64_t n = 0;
      if (rd_u64(r, &n) != 0) return -1;
      return rd_bytes(r, NULL, (size_t)n);
    }
    case GGUF_TYPE_ARRAY: {
      uint32_t et = 0; uint64_t cnt = 0;
      if (rd_u32(r, &et) != 0 || rd_u64(r, &cnt) != 0) return -1;
      for (uint64_t i = 0; i < cnt; i++) {
        if (skip_val(r, et) != 0) return -1;
      }
      return 0;
    }
    default: return -1;
  }
}

static int rd_int_any(Reader *r, uint32_t t, int64_t *out) {
  uint8_t u8; int8_t i8; uint16_t u16; int16_t i16;
  uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
  switch (t) {
    case GGUF_TYPE_UINT8:  if (rd_bytes(r, &u8,  1)) return -1; *out = u8;  return 0;
    case GGUF_TYPE_INT8:   if (rd_bytes(r, &i8,  1)) return -1; *out = i8;  return 0;
    case GGUF_TYPE_UINT16: if (rd_bytes(r, &u16, 2)) return -1; *out = u16; return 0;
    case GGUF_TYPE_INT16:  if (rd_bytes(r, &i16, 2)) return -1; *out = i16; return 0;
    case GGUF_TYPE_UINT32: if (rd_bytes(r, &u32, 4)) return -1; *out = (int64_t)u32; return 0;
    case GGUF_TYPE_INT32:  if (rd_bytes(r, &i32, 4)) return -1; *out = i32; return 0;
    case GGUF_TYPE_UINT64: if (rd_bytes(r, &u64, 8)) return -1; *out = (int64_t)u64; return 0;
    case GGUF_TYPE_INT64:  if (rd_bytes(r, &i64, 8)) return -1; *out = i64; return 0;
    default: return -1;
  }
}

static int rd_num_f64(Reader *r, uint32_t t, double *out) {
  if (t == GGUF_TYPE_FLOAT32) {
    float f = 0; if (rd_f32(r, &f)) return -1; *out = (double)f; return 0;
  }
  if (t == GGUF_TYPE_FLOAT64) {
    return rd_bytes(r, out, 8);
  }
  int64_t iv = 0;
  if (rd_int_any(r, t, &iv)) return -1;
  *out = (double)iv;
  return 0;
}

static int suffix_eq(const char *key, const char *suf) {
  size_t lk = strlen(key), ls = strlen(suf);
  return lk >= ls && strcmp(key + lk - ls, suf) == 0;
}

int gguf_open(GgufFile *gf, const char *path) {
  memset(gf, 0, sizeof(*gf));
  gf->fd = open(path, O_RDONLY);
  if (gf->fd < 0) { perror("open gguf"); return -1; }

  struct stat st;
  if (fstat(gf->fd, &st) != 0) { perror("fstat"); close(gf->fd); return -1; }
  gf->mmap_size = (size_t)st.st_size;
  gf->mmap_base = mmap(NULL, gf->mmap_size, PROT_READ, MAP_PRIVATE, gf->fd, 0);
  if (gf->mmap_base == MAP_FAILED) { perror("mmap"); close(gf->fd); return -1; }

  // Defaults for Qwen3.5-0.8B if any metadata key is omitted
  gf->alignment          = 32;
  gf->rope_theta         = 10000000.0;
  gf->rms_eps            = 1e-6f;
  gf->full_attn_interval = 4;
  gf->ssm_conv_kernel    = 4;
  gf->eos_token_id       = -1;

  Reader r = { (const uint8_t *)gf->mmap_base, 0, gf->mmap_size };
  uint32_t magic = 0;
  uint64_t n_kv = 0;
  if (rd_u32(&r, &magic) || magic != 0x46554747u) {
    fprintf(stderr, "Not a valid GGUF file: %s\n", path);
    gguf_close(gf); return -1;
  }
  if (rd_u32(&r, &gf->version) || (gf->version != 2 && gf->version != 3)) {
    fprintf(stderr, "Unsupported GGUF version: %u\n", gf->version);
    gguf_close(gf); return -1;
  }
  if (rd_u64(&r, &gf->n_tensors) || rd_u64(&r, &n_kv)) {
    gguf_close(gf); return -1;
  }

  for (uint64_t i = 0; i < n_kv; i++) {
    char *key = rd_str(&r);
    uint32_t vtype = 0;
    if (!key || rd_u32(&r, &vtype)) { free(key); gguf_close(gf); return -1; }

    int64_t iv = 0; double fv = 0.0;
    int handled = 1;
    if (strcmp(key, "general.alignment") == 0 && rd_int_any(&r, vtype, &iv) == 0) {
      gf->alignment = (uint64_t)iv;
    } else if (suffix_eq(key, ".block_count") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->block_count = iv;
    } else if (suffix_eq(key, ".embedding_length") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->embedding_length = iv;
    } else if (suffix_eq(key, ".feed_forward_length") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->feed_forward_length = iv;
    } else if (suffix_eq(key, ".attention.head_count") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->head_count = iv;
    } else if (suffix_eq(key, ".attention.head_count_kv") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->head_count_kv = iv;
    } else if (suffix_eq(key, ".attention.key_length") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->head_dim = iv;
    } else if (suffix_eq(key, ".attention.layer_norm_rms_epsilon") && rd_num_f64(&r, vtype, &fv) == 0) {
      gf->rms_eps = (float)fv;
    } else if (suffix_eq(key, ".rope.dimension_count") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->rope_dim = iv;
    } else if (suffix_eq(key, ".rope.freq_base") && rd_num_f64(&r, vtype, &fv) == 0) {
      gf->rope_theta = fv;
    } else if (suffix_eq(key, ".full_attention_interval") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->full_attn_interval = iv;
    } else if (suffix_eq(key, ".ssm.conv_kernel") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->ssm_conv_kernel = iv;
    } else if (suffix_eq(key, ".ssm.state_size") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->ssm_state_size = iv;
    } else if (suffix_eq(key, ".ssm.group_count") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->ssm_group_count = iv;
    } else if (suffix_eq(key, ".ssm.time_step_rank") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->ssm_time_step_rank = iv;
    } else if (suffix_eq(key, ".ssm.inner_size") && rd_int_any(&r, vtype, &iv) == 0) {
      gf->ssm_inner_size = iv;
    } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0 && rd_int_any(&r, vtype, &iv) == 0) {
      gf->eos_token_id = (int32_t)iv;
    } else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vtype == GGUF_TYPE_ARRAY) {
      uint32_t et = 0; uint64_t cnt = 0;
      if (rd_u32(&r, &et) || rd_u64(&r, &cnt) || et != GGUF_TYPE_STRING) {
        free(key); gguf_close(gf); return -1;
      }
      gf->vocab = (char **)calloc((size_t)cnt, sizeof(char *));
      gf->vocab_len = (int64_t)cnt;
      for (uint64_t j = 0; j < cnt; j++) {
        gf->vocab[j] = rd_str(&r);
        if (!gf->vocab[j]) { free(key); gguf_close(gf); return -1; }
      }
    } else {
      handled = 0;
    }

    if (!handled && skip_val(&r, vtype) != 0) {
      fprintf(stderr, "Failed skipping metadata key: %s (type %u)\n", key, vtype);
      free(key); gguf_close(gf); return -1;
    }
    free(key);
  }

  gf->tensors = (GgufTensor *)calloc((size_t)gf->n_tensors, sizeof(GgufTensor));
  for (uint64_t i = 0; i < gf->n_tensors; i++) {
    GgufTensor *t = &gf->tensors[i];
    t->name = rd_str(&r);
    if (!t->name || rd_u32(&r, &t->n_dims) || t->n_dims > 4) {
      gguf_close(gf); return -1;
    }
    t->ne[0] = t->ne[1] = t->ne[2] = t->ne[3] = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) {
      if (rd_u64(&r, &t->ne[d])) { gguf_close(gf); return -1; }
    }
    if (rd_u32(&r, &t->type) || rd_u64(&r, &t->offset)) {
      gguf_close(gf); return -1;
    }
  }

  uint64_t a = gf->alignment ? gf->alignment : 32;
  gf->data_offset = (r.pos + a - 1) & ~(a - 1);
  for (uint64_t i = 0; i < gf->n_tensors; i++) {
    gf->tensors[i].data = (const float *)((const uint8_t *)gf->mmap_base +
                                          gf->data_offset + gf->tensors[i].offset);
  }
  return 0;
}

void gguf_close(GgufFile *gf) {
  if (gf->vocab) {
    for (int64_t i = 0; i < gf->vocab_len; i++) free(gf->vocab[i]);
    free(gf->vocab);
  }
  if (gf->tensors) {
    for (uint64_t i = 0; i < gf->n_tensors; i++) free(gf->tensors[i].name);
    free(gf->tensors);
  }
  if (gf->mmap_base && gf->mmap_base != MAP_FAILED) munmap(gf->mmap_base, gf->mmap_size);
  if (gf->fd >= 0) close(gf->fd);
  memset(gf, 0, sizeof(*gf));
  gf->fd = -1;
}

const GgufTensor *gguf_find(const GgufFile *gf, const char *name) {
  for (uint64_t i = 0; i < gf->n_tensors; i++) {
    if (strcmp(gf->tensors[i].name, name) == 0) return &gf->tensors[i];
  }
  return NULL;
}

const float *gguf_require_f32(const GgufFile *gf, const char *name, int64_t expected_elems) {
  const GgufTensor *t = gguf_find(gf, name);
  if (!t) {
    fprintf(stderr, "Missing GGUF tensor: %s\n", name);
    exit(1);
  }
  if (t->type != 0) {
    fprintf(stderr, "Tensor %s has ggml type %u, expected F32 (0)\n", name, t->type);
    exit(1);
  }
  int64_t elems = (int64_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
  if (expected_elems > 0 && elems != expected_elems) {
    fprintf(stderr, "Tensor %s size mismatch: got %ld, expected %ld\n",
            name, (long)elems, (long)expected_elems);
    exit(1);
  }
  return t->data;
}

void gguf_print_summary(const GgufFile *gf) {
  printf("GGUF v%u | %llu tensors | data_offset=%llu | align=%llu\n",
         gf->version, (unsigned long long)gf->n_tensors,
         (unsigned long long)gf->data_offset, (unsigned long long)gf->alignment);
  printf("  layers=%ld H=%ld I=%ld | attn: Q=%ld KV=%ld hd=%ld rope=%ld theta=%.0f\n",
         (long)gf->block_count, (long)gf->embedding_length, (long)gf->feed_forward_length,
         (long)gf->head_count, (long)gf->head_count_kv, (long)gf->head_dim,
         (long)gf->rope_dim, gf->rope_theta);
  printf("  ssm: K=%ld dk=%ld k_heads=%ld v_heads=%ld inner=%ld | vocab=%ld eos=%d\n",
         (long)gf->ssm_conv_kernel, (long)gf->ssm_state_size,
         (long)gf->ssm_group_count, (long)gf->ssm_time_step_rank,
         (long)gf->ssm_inner_size, (long)gf->vocab_len, gf->eos_token_id);
}