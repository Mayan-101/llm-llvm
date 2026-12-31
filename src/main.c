#define _POSIX_C_SOURCE 200809L
#include "gguf.h"
#include "kernels.h"
#include "qwen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Declarations from qwen35.c / qwen35_gguf.c
int  qwen35_load_gguf(Qwen35Model *m, GgufFile *gf, const char *path, int64_t max_seq);
void qwen35_state_init(Qwen35State *st, const Qwen35Config *c, int64_t max_batch);
void qwen35_forward(const Qwen35Model *m, Qwen35State *st,
                    const int32_t *tokens, int64_t N, int64_t nthreads);

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int32_t argmax_f32(const float *x, int64_t n) {
  int32_t best = 0;
  float bv = x[0];
  for (int64_t i = 1; i < n; i++) {
    if (x[i] > bv) { bv = x[i]; best = (int32_t)i; }
  }
  return best;
}

// Print GPT-2 byte-level BPE token (replaces Ġ -> ' ', Ċ -> '\n')
static void print_token(const GgufFile *gf, int32_t id) {
  if (!gf->vocab || id < 0 || id >= gf->vocab_len) { printf("[%d]", id); return; }
  const unsigned char *s = (const unsigned char *)gf->vocab[id];
  while (*s) {
    if (s[0] == 0xC4 && s[1] == 0xA0) { putchar(' ');  s += 2; }
    else if (s[0] == 0xC4 && s[1] == 0x8A) { putchar('\n'); s += 2; }
    else { putchar(*s++); }
  }
  fflush(stdout);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "Usage:\n  %s <model.gguf> --inspect\n  %s <model.gguf> <n_gen> <tok1,tok2,...> [threads]\n",
            argv[0], argv[0]);
    return 1;
  }

  GgufFile gf;
  if (strcmp(argv[2], "--inspect") == 0) {
    if (gguf_open(&gf, argv[1]) != 0) return 1;
    gguf_print_summary(&gf);
    for (uint64_t i = 0; i < gf.n_tensors && i < 40; i++) {
      GgufTensor *t = &gf.tensors[i];
      printf("  [%3llu] %-36s type=%u shape=[%llu,%llu]\n",
             (unsigned long long)i, t->name, t->type,
             (unsigned long long)t->ne[0], (unsigned long long)t->ne[1]);
    }
    gguf_close(&gf);
    return 0;
  }

  int n_gen = atoi(argv[2]);
  int64_t nthreads = (argc >= 5) ? atoll(argv[4]) : 4;

  // Parse comma-separated prompt token IDs
  int32_t prompt[4096];
  int64_t n_prompt = 0;
  char *tok_str = strdup(argv[3]);
  for (char *p = strtok(tok_str, ","); p && n_prompt < 4096; p = strtok(NULL, ",")) {
    prompt[n_prompt++] = atoi(p);
  }
  free(tok_str);

  Qwen35Model model;
  Qwen35State state;
  if (qwen35_load_gguf(&model, &gf, argv[1], n_prompt + n_gen + 64) != 0) return 1;
  gguf_print_summary(&gf);
  // Verify GGUF weight conventions (expected: attn_norm~1, q_norm~1, ssm_norm~1, ssm_a < 0)
  float m_an = 0, m_qn = 0, m_sn = 0, m_sa = 0;
  for (int i = 0; i < model.cfg.hidden_size; i++) m_an += model.layers[0].input_layernorm[i];
  for (int i = 0; i < model.cfg.attn_head_dim; i++) m_qn += model.layers[3].q_norm[i];
  for (int i = 0; i < model.cfg.lin_v_dim; i++) m_sn += model.layers[0].deltanet_norm[i];
  for (int i = 0; i < model.cfg.lin_v_heads; i++) m_sa += model.layers[0].ssm_a[i];
  printf("Weight means: attn_norm=%.3f q_norm=%.3f ssm_norm=%.3f ssm_a=%.3f\n",
         m_an / model.cfg.hidden_size, m_qn / model.cfg.attn_head_dim,
         m_sn / model.cfg.lin_v_dim,   m_sa / model.cfg.lin_v_heads);

  printf("Prompt: ");
  for (int64_t i = 0; i < n_prompt; i++) print_token(&gf, prompt[i]);
  printf("\n\n");
  qwen35_state_init(&state, &model.cfg, n_prompt > 64 ? n_prompt : 64);

  // Prefill
  double t0 = now_sec();
  qwen35_forward(&model, &state, prompt, n_prompt, nthreads);
  double t_prefill = now_sec() - t0;
  int32_t next = argmax_f32(state.logits, model.cfg.vocab_size);
  print_token(&gf, next);

  // Greedy decode
  double t1 = now_sec();
  int generated = 1;
  for (int step = 1; step < n_gen; step++) {
    if (next == gf.eos_token_id) break;
    qwen35_forward(&model, &state, &next, 1, nthreads);
    next = argmax_f32(state.logits, model.cfg.vocab_size);
    print_token(&gf, next);
    generated++;
  }
  double t_dec = now_sec() - t1;
  printf("\n\nPrefill: %ld toks in %.3f s (%.2f tok/s) | Decode: %d toks in %.3f s (%.2f tok/s)\n",
         (long)n_prompt, t_prefill, (double)n_prompt / t_prefill,
         generated, t_dec, (generated > 1) ? (double)(generated - 1) / t_dec : 0.0);
  // Usage: ./build/qwen35 model.gguf --find "<|im_start|>" "user" "Hello" "The" "Ġcapital" "Ġof" "ĠFrance" "Ġis"
  if (strcmp(argv[2], "--find") == 0) {
    if (gguf_open(&gf, argv[1]) != 0) return 1;
    for (int a = 3; a < argc; a++) {
      int found = -1;
      for (int64_t i = 0; i < gf.vocab_len; i++) {
        if (strcmp(gf.vocab[i], argv[a]) == 0) { found = (int)i; break; }
      }
      printf("  %-16s -> %d\n", argv[a], found);
    }
    gguf_close(&gf);
    return 0;
  }
  pool_destroy();
  gguf_close(&gf);
  return 0;
}