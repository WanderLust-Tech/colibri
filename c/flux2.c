/* flux2.c -- FLUX.2 [klein] (4B and 9B) text-to-image and editing in pure C.   (work in progress, see docs/flux2.md)
 *
 * The checkpoint is a diffusers directory (black-forest-labs/FLUX.2-klein-9B) with three networks that are never
 * needed at the same time:
 *
 *   text_encoder  a Qwen3 (36 layers; hidden 4096 in the 9B, 2560 in the 4B). Only a prefill, over the prompt padded
 *                 to exactly 512 tokens, and only the first 27 layers: the prompt's embedding is the hidden state
 *                 after layers 9, 18 and 27 (diffusers' hidden_states[9], [18], [27], none of them normed) stacked
 *                 into one 3 x hidden vector per token. Layers 28 to 36 and lm_head are not read.
 *   transformer   Flux2Transformer2DModel: double-stream blocks, then single-stream blocks, 4-axis RoPE.
 *   vae           AutoencoderKLFlux2: 32 latent channels, 2x2 latent patches, batch-norm latent statistics.
 *
 * Weights are read straight from the checkpoint's safetensors and kept in int8 with one scale per row by default
 * (COLI_IMG_BITS=16 keeps bf16, 32 f32). Activations stay f32. Every matrix product runs through qi_gemm.h, the same
 * kernels as qwenimage.c and zimage.c, which this file was written beside.
 *
 * Usage:
 *   flux2 --model DIR --ref REFDIR   compare every stage with a reference dump (tools/flux2_ref.py) */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "st.h"
#include "json.h"
#include "tok.h"
#include "qwen38_nfc.h"
#include "qi_gemm.h"
#include "serve_poll.h"
#ifdef COLI_VULKAN
/* VK=1 and COLI_VULKAN=1: the DiT's matrices run on the GPU, all the image tokens of a product in one call. One command
 * buffer: main thread only. */
#include "backend_vulkan.h"
static int g_vk_ready, g_vk_tried;
#endif

static double now_s(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void *xmalloc(size_t n){
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "[flux2] out of memory (%zu bytes)\n", n); exit(1); }
    return p;
}
static float *fmalloc(size_t n){ return (float *)xmalloc(n * sizeof(float)); }

static char *read_file(const char *path){
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = xmalloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    b[n] = 0; fclose(f);
    return b;
}
static jval *read_json(const char *dir, const char *file, char **arena){
    char path[2048]; snprintf(path, sizeof path, "%s/%s", dir, file);
    char *text = read_file(path);
    if (!text) { fprintf(stderr, "[flux2] cannot read %s\n", path); exit(1); }
    jval *v = json_parse(text, arena);
    free(text);
    if (!v) { fprintf(stderr, "[flux2] bad JSON in %s\n", path); exit(1); }
    return v;
}
static double jnum(jval *o, const char *k, double def){
    jval *v = o ? json_get(o, k) : NULL;
    return v && v->t == J_NUM ? v->num : def;
}
static int jbool(jval *o, const char *k, int def){
    jval *v = o ? json_get(o, k) : NULL;
    return v && v->t == J_BOOL ? v->boolean : def;
}

/* ---- weights ------------------------------------------------------------ */

static int g_bits = 8;   /* COLI_IMG_BITS: storage of the big matrices */
static int g_act8 = 1;   /* COLI_IMG_ACT8=0 turns off the int8 activations of the DiT blocks (VNNI) */

/* act8: this matrix may take int8 activations (COLI_IMG_ACT8). Only the DiT's
 * block matrices do. Measured on the real model: the text encoder's hidden
 * states carry a few huge channels, and one int8 scale per token wipes out the
 * rest (last layer 124% off, against 7% with int8 weights alone), while the
 * DiT blocks keep the picture (30.1 dB against 35.6 for int8 weights alone). */
typedef struct {
    QiMat m; void *own; float *own_sc; int act8;
    float *bias;    /* added to every output row, when the layer has one */
    int gpu;        /* may run on the GPU (COLI_VULKAN): the DiT's matrices */
    void *vk;       /* its device copy, made on first use */
    int vk_off;     /* the upload failed: this one stays on the CPU */
} Lin;

static st_tensor *need_tensor(shards *S, const char *name, int64_t n0, int64_t n1){
    st_tensor *t = st_find(S, name);
    if (!t) { fprintf(stderr, "[flux2] missing tensor %s\n", name); exit(1); }
    int64_t numel = 1; for (int i = 0; i < t->rank; i++) numel *= t->shape[i];
    if (numel != n0 * n1) {
        fprintf(stderr, "[flux2] %s has %lld values, expected %lld x %lld\n",
                name, (long long)numel, (long long)n0, (long long)n1);
        exit(1);
    }
    return t;
}

/* How many layers load at once (COLI_IMG_LOAD_THREADS, default 4): each thread holds
 * one matrix's bf16 bytes while it quantizes them (up to ~140 MB for the text encoder's
 * MLP), so the count bounds the load's transient memory as well as its speed. */
static int qi_load_threads(void){
    static int n = 0;
    if (!n) {
        const char *e = getenv("COLI_IMG_LOAD_THREADS");
        n = e && atoi(e) > 0 ? atoi(e) : 4;
#ifdef _OPENMP
        if (n > omp_get_max_threads()) n = omp_get_max_threads();
#endif
        if (n < 1) n = 1;
    }
    return n;
}

/* bits: 8 = int8 rows, 16 = bf16, 32 = f32. Small matrices ask for 32. */
static void lin_load(shards *S, const char *name, int N, int K, int bits, Lin *out){
    st_tensor *t = need_tensor(S, name, N, K);
    if (bits == 8 && t->dtype == 0 && t->nbytes == (int64_t)N * K * 2) {
        /* bf16 rows straight to int8 rows: the same values as through an f32 copy */
        uint16_t *raw = xmalloc((size_t)N * K * 2);
        st_read_raw_cap(S, name, raw, (int64_t)N * K * 2, 1);
        memset(out, 0, sizeof *out);
        out->m.N = N; out->m.K = K;
        int8_t *q = xmalloc((size_t)N * K);
        float *sc = fmalloc(N);
        qi_quantize_i8_bf16(raw, N, K, q, sc);
        free(raw);
        out->m.fmt = QI_I8; out->m.w = out->own = q; out->m.sc = out->own_sc = sc;
        return;
    }
    float *tmp = fmalloc((size_t)N * K);
    st_read_f32_cap(S, name, tmp, (int64_t)N * K, 1);
    memset(out, 0, sizeof *out);
    out->m.N = N; out->m.K = K;
    if (bits == 32) {
        out->m.fmt = QI_F32; out->m.w = out->own = tmp;
    } else if (bits == 16) {
        uint16_t *b = xmalloc((size_t)N * K * 2);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)N * K; i++) {
            union { float f; uint32_t u; } v; v.f = tmp[i];
            b[i] = (uint16_t)((v.u + 0x7fff + ((v.u >> 16) & 1)) >> 16);
        }
        free(tmp);
        out->m.fmt = QI_BF16; out->m.w = out->own = b;
    } else {
        int8_t *q = xmalloc((size_t)N * K);
        float *sc = fmalloc(N);
        qi_quantize_i8(tmp, N, K, q, sc);
        free(tmp);
        out->m.fmt = QI_I8; out->m.w = out->own = q; out->m.sc = out->own_sc = sc;
    }
}
static void lin_free(Lin *l){
#ifdef COLI_VULKAN
    if (l->vk) coli_vk_tensor_free((ColiVkTensor *)l->vk);
#endif
    free(l->own); free(l->own_sc); free(l->bias); memset(l, 0, sizeof *l);
}
static size_t lin_bytes(const Lin *l){
    size_t e = l->m.fmt == QI_F32 ? 4 : l->m.fmt == QI_BF16 ? 2 : 1;
    return (size_t)l->m.N * l->m.K * e + (l->own_sc ? (size_t)l->m.N * 4 : 0);
}
static float *vec_load(shards *S, const char *name, int n){
    need_tensor(S, name, n, 1);
    float *v = fmalloc(n);
    st_read_f32_cap(S, name, v, n, 1);
    return v;
}
/* Y[M][N] = X . W^T on the GPU, for every row of X in one call. Each storage format is one of the shader's as it is
 * stored: QI_I8 is fmt 1 (int8 [N][K], one f32 scale per row), QI_BF16 fmt 11, QI_F32 fmt 10. The activations stay f32,
 * so the result is the CPU's f32-activation product up to summation order (COLI_IMG_ACT8 is a CPU kernel). The bias is
 * added here. 0 when the product stays on the CPU. */
static int qi_vk_linear(float *y, const float *x, int M, const Lin *l){
#ifdef COLI_VULKAN
    if (!g_vk_ready || !coli_vk_dense() || !l->gpu || l->vk_off || l->m.ld || M < 1) return 0;
#ifdef _OPENMP
    if (omp_in_parallel()) return 0;
#endif
    int fmt = l->m.fmt == QI_I8 ? 1 : l->m.fmt == QI_BF16 ? 11 : l->m.fmt == QI_F32 ? 10 : -1;
    if (fmt < 0) return 0;
    Lin *dev = (Lin *)l;    /* the device copy is a cache inside a read-only matrix */
    if (coli_vk_matmul((ColiVkTensor **)&dev->vk, y, x, l->m.w, fmt == 1 ? l->m.sc : NULL, fmt,
                       M, l->m.K, l->m.N, 0)) {
        if (l->bias) {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < M; r++) for (int i = 0; i < l->m.N; i++) y[(int64_t)r * l->m.N + i] += l->bias[i];
        }
        return 1;
    }
    if (!dev->vk) dev->vk_off = 1;
#endif
    (void)y; (void)x; (void)M; (void)l;
    return 0;
}

/* FLUX2_PROF=1: where a step's time goes (linears, attention, the rest) */
static int g_prof; static double g_t_lin, g_t_att;
static inline void linear(float *y, const float *x, int M, const Lin *l){
    double t0 = g_prof ? now_s() : 0;
    if (!qi_vk_linear(y, x, M, l)) {
        if (g_act8 && l->act8 && l->m.fmt == QI_I8) qi_gemm_act8(y, l->m.N, x, l->m.K, M, &l->m, l->bias);
        else qi_gemm(y, x, M, &l->m, l->bias);
    }
    if (g_prof) g_t_lin += now_s() - t0;
}

/* ---- small kernels -------------------------------------------------------- */

static void rmsnorm_rows(float *y, const float *x, const float *w, int T, int D, float eps, int plus_one){
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *r = x + (int64_t)t * D; float *o = y + (int64_t)t * D;
        double ss = 0; for (int i = 0; i < D; i++) ss += (double)r[i] * r[i];
        float s = 1.f / sqrtf((float)(ss / D) + eps);
        for (int i = 0; i < D; i++) o[i] = r[i] * s * (plus_one ? w[i] + 1.f : w[i]);
    }
}
/* LayerNorm without affine, then * (1 + scale). */
static void layernorm_mod(float *y, const float *x, const float *scale, int T, int D, float eps){
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *r = x + (int64_t)t * D; float *o = y + (int64_t)t * D;
        double m = 0; for (int i = 0; i < D; i++) m += r[i];
        m /= D;
        double v = 0; for (int i = 0; i < D; i++) { double d = r[i] - m; v += d * d; }
        v /= D;
        float inv = 1.f / sqrtf((float)v + eps), mf = (float)m;
        for (int i = 0; i < D; i++) o[i] = (r[i] - mf) * inv * (1.f + scale[i]);
    }
}
static inline float silu(float x){ return x / (1.f + expf(-x)); }
static inline float gelu_tanh(float x){
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

/* Attention for every head: out[Tq][heads*hd] = softmax(Q K^T / sqrt(hd)) V.
 * Q rows have stride ldq, K/V rows stride ldk; query head h reads kv head
 * h / (heads/kvheads). causal >= 0: query i sees keys j <= i + causal.
 * qlim, when not NULL, gives each query its own count of visible keys (the first
 * qlim[i]) and replaces causal: how a bidirectional image block sits in a causal sequence. */
static void attention(float *out, int ldo, const float *Q, int ldq, int Tq,
                      const float *K, const float *V, int ldk, int Tk,
                      int heads, int kvheads, int hd, int causal, const int *qlim){
    double tprof = g_prof ? now_s() : 0;
    float *S = fmalloc((size_t)Tq * Tk);
    float *vt = fmalloc((size_t)hd * Tk);
    const float scale = 1.f / sqrtf((float)hd);
    int group = heads / kvheads, vt_head = -1;
    for (int h = 0; h < heads; h++) {
        int kh = h / group;
        QiMat Km = { QI_F32, Tk, hd, K + (int64_t)kh * hd, NULL, ldk };
        qi_gemm_ld(S, Tk, Q + (int64_t)h * hd, ldq, Tq, &Km, NULL);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < Tq; i++) {
            float *r = S + (int64_t)i * Tk;
            int lim = qlim ? qlim[i] : causal >= 0 ? i + causal + 1 : Tk;
            if (lim > Tk) lim = Tk;
            float mx = -INFINITY;
            for (int j = 0; j < lim; j++) { r[j] *= scale; if (r[j] > mx) mx = r[j]; }
            double sum = 0;
            for (int j = 0; j < lim; j++) { r[j] = expf(r[j] - mx); sum += r[j]; }
            float inv = (float)(1.0 / sum);
            for (int j = 0; j < lim; j++) r[j] *= inv;
            for (int j = lim; j < Tk; j++) r[j] = 0.f;
        }
        if (kh != vt_head) {
            #pragma omp parallel for schedule(static)
            for (int d = 0; d < hd; d++)
                for (int j = 0; j < Tk; j++) vt[(int64_t)d * Tk + j] = V[(int64_t)j * ldk + (int64_t)kh * hd + d];
            vt_head = kh;
        }
        QiMat Vm = { QI_F32, hd, Tk, vt, NULL, 0 };
        qi_gemm_ld(out + (int64_t)h * hd, ldo, S, Tk, Tq, &Vm, NULL);
    }
    free(S); free(vt);
    if (g_prof) g_t_att += now_s() - tprof;
}

/* ---- text encoder (Qwen3, prefill only, 512 padded tokens, three taps) ---------------- */

#define TE_SEQ   512            /* the pipeline pads every prompt to exactly this many tokens */
#define TE_TAPS  3
static const int g_te_tap[TE_TAPS] = { 9, 18, 27 };   /* hidden_states[k]: the state after k layers */

typedef struct { Lin q, k, v, o, gate, up, down; float *ln1, *ln2, *qn, *kn; } TeLayer;
typedef struct {
    int hidden, layers, heads, kv, hd, inter, vocab;
    float eps, theta;
    shards S; int open;
    st_tensor *embed;
    TeLayer *L; int loaded;
    Tok tok; int tok_loaded;
    int pad_id;
} Te;
#define TE_USED (g_te_tap[TE_TAPS - 1])     /* layers 28 and up are never read */

static void te_config(Te *te, const char *model){
    char dir[2048]; snprintf(dir, sizeof dir, "%s/text_encoder", model);
    char *arena = NULL;
    jval *c = read_json(dir, "config.json", &arena);
    te->hidden = (int)jnum(c, "hidden_size", 0);
    te->layers = (int)jnum(c, "num_hidden_layers", 0);
    te->heads = (int)jnum(c, "num_attention_heads", 0);
    te->kv = (int)jnum(c, "num_key_value_heads", te->heads);
    te->hd = (int)jnum(c, "head_dim", te->heads ? te->hidden / te->heads : 0);
    te->inter = (int)jnum(c, "intermediate_size", 0);
    te->vocab = (int)jnum(c, "vocab_size", 0);
    te->eps = (float)jnum(c, "rms_norm_eps", 1e-6);
    te->theta = (float)jnum(c, "rope_theta", 1000000.0);
    json_free(c); free(arena);
    /* Model files come from mirrors nobody vouches for: every dimension that sizes a buffer is bounded,
     * and products are formed in 64 bits, so a config cannot wrap an int into a small allocation. */
    if (te->hidden <= 0 || te->hidden > 65536 || te->layers < TE_USED || te->layers > 1024 ||
        te->heads <= 0 || te->heads > 1024 || te->kv <= 0 || te->hd <= 0 || te->hd > 1024 ||
        te->heads % te->kv || te->inter <= 0 || te->inter > (1 << 18) || te->vocab <= 0 ||
        te->vocab > (1 << 22) || te->hd % 2 || (int64_t)te->heads * te->hd > 65536) {
        fprintf(stderr, "[flux2] text_encoder/config.json: unsupported shape (needs at least %d layers)\n", TE_USED);
        exit(1);
    }
}

static void te_open(Te *te, const char *model){
    if (te->open) return;
    char dir[2048]; snprintf(dir, sizeof dir, "%s/text_encoder", model);
    memset(&te->S, 0, sizeof te->S);
    st_init(&te->S, dir);
    te->open = 1;
    te->embed = need_tensor(&te->S, "model.embed_tokens.weight", te->vocab, te->hidden);
    if (te->embed->dtype != 0 && te->embed->dtype != 2) {
        fprintf(stderr, "[flux2] embed_tokens must be bf16 or f32\n"); exit(1);
    }
}

/* Layers 0 .. TE_USED-1 only: the three taps are all at or before layer 27, and nothing after them is read. */
static void te_load(Te *te, const char *model){
    if (te->loaded) return;
    te_open(te, model);
    double t0 = now_s();
    int nl = TE_USED;
    te->L = calloc(nl, sizeof(TeLayer));
    int H = te->hidden, qd = te->heads * te->hd, kd = te->kv * te->hd;
    size_t bytes = 0;
    /* a few layers at once: each reads and quantizes its own matrices (COLI_IMG_LOAD_THREADS) */
    #pragma omp parallel for schedule(dynamic, 1) num_threads(qi_load_threads()) reduction(+:bytes)
    for (int l = 0; l < nl; l++) {
        TeLayer *L = &te->L[l];
        char n[256];
#define TN(s) (snprintf(n, sizeof n, "model.layers.%d.%s", l, s), n)
        lin_load(&te->S, TN("self_attn.q_proj.weight"), qd, H, g_bits, &L->q);
        lin_load(&te->S, TN("self_attn.k_proj.weight"), kd, H, g_bits, &L->k);
        lin_load(&te->S, TN("self_attn.v_proj.weight"), kd, H, g_bits, &L->v);
        lin_load(&te->S, TN("self_attn.o_proj.weight"), H, qd, g_bits, &L->o);
        lin_load(&te->S, TN("mlp.gate_proj.weight"), te->inter, H, g_bits, &L->gate);
        lin_load(&te->S, TN("mlp.up_proj.weight"), te->inter, H, g_bits, &L->up);
        lin_load(&te->S, TN("mlp.down_proj.weight"), H, te->inter, g_bits, &L->down);
        L->ln1 = vec_load(&te->S, TN("input_layernorm.weight"), H);
        L->ln2 = vec_load(&te->S, TN("post_attention_layernorm.weight"), H);
        L->qn = vec_load(&te->S, TN("self_attn.q_norm.weight"), te->hd);
        L->kn = vec_load(&te->S, TN("self_attn.k_norm.weight"), te->hd);
#undef TN
        bytes += lin_bytes(&L->q) + lin_bytes(&L->k) + lin_bytes(&L->v) + lin_bytes(&L->o) +
                 lin_bytes(&L->gate) + lin_bytes(&L->up) + lin_bytes(&L->down);
    }
    te->loaded = 1;
    fprintf(stderr, "[flux2] text encoder: %d of %d layers, %.2f GB resident (%s), %.1f s\n",
            nl, te->layers, bytes / 1e9, g_bits == 8 ? "int8" : g_bits == 16 ? "bf16" : "f32", now_s() - t0);
}

static void te_unload(Te *te){
    if (!te->loaded) return;
    for (int l = 0; l < TE_USED; l++) {
        TeLayer *L = &te->L[l];
        lin_free(&L->q); lin_free(&L->k); lin_free(&L->v); lin_free(&L->o);
        lin_free(&L->gate); lin_free(&L->up); lin_free(&L->down);
        free(L->ln1); free(L->ln2); free(L->qn); free(L->kn);
    }
    free(te->L); te->L = NULL; te->loaded = 0;
}

static void te_tokenizer(Te *te, const char *model){
    if (te->tok_loaded) return;
    char path[2048]; snprintf(path, sizeof path, "%s/tokenizer/tokenizer.json", model);
    memset(&te->tok, 0, sizeof te->tok);
    tok_load(&te->tok, path);
    te->tok_loaded = 1;
    /* the padding token is the tokenizer's own (tokenizer_config.json "pad_token"), whatever the model */
    char dir[2048]; snprintf(dir, sizeof dir, "%s/tokenizer", model);
    char *arena = NULL;
    jval *c = read_json(dir, "tokenizer_config.json", &arena);
    jval *pt = json_get(c, "pad_token");
    te->pad_id = pt && pt->t == J_STR ? tok_id_of(&te->tok, pt->str) : -1;
    json_free(c); free(arena);
    if (te->pad_id < 0) { fprintf(stderr, "[flux2] tokenizer has no usable pad_token\n"); exit(1); }
}

/* The pipeline's template: the prompt as a user turn of Qwen3's chat template, the assistant's turn opened with the
 * empty think block (enable_thinking=False), tokenised, cut at 512 tokens (the tail goes first, as truncation does),
 * and padded on the right with the pad token up to 512. ids[TE_SEQ]; *n_real is the count before the padding. */
static int *te_encode_prompt(Te *te, const char *prompt, int *n_real){
    char *norm = NULL; size_t norm_len = 0;
    const char *p = prompt ? prompt : "";
    if (q38_nfc_normalize(p, strlen(p), &norm, &norm_len) != 0) { norm = strdup(p); norm_len = strlen(p); }
    size_t cap = norm_len + 128;
    char *text = xmalloc(cap);
    snprintf(text, cap, "<|im_start|>user\n%.*s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
             (int)norm_len, norm);
    int max = (int)strlen(text) + 16;
    int *tmp = xmalloc(sizeof(int) * max);
    int n = tok_encode(&te->tok, text, (int)strlen(text), tmp, max);
    int *ids = xmalloc(sizeof(int) * TE_SEQ);
    if (n > TE_SEQ) n = TE_SEQ;
    for (int i = 0; i < TE_SEQ; i++) ids[i] = i < n ? tmp[i] : te->pad_id;
    free(tmp); free(text); free(norm);
    *n_real = n;
    return ids;
}

/* rotate-half RoPE over the full head (the plain 1-D rotary: position = row index) */
static void te_rope(float *x, int T, int nh, int hd, int ld, float theta){
    int half = hd / 2;
    float *inv = fmalloc(half);
    for (int i = 0; i < half; i++) inv[i] = 1.f / powf(theta, (float)(2 * i) / (float)hd);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int h = 0; h < nh; h++) {
            float *r = x + (int64_t)t * ld + (int64_t)h * hd;
            for (int i = 0; i < half; i++) {
                float a = (float)t * inv[i], c = cosf(a), s = sinf(a);
                float x0 = r[i], x1 = r[i + half];
                r[i] = x0 * c - x1 * s;
                r[i + half] = x1 * c + x0 * s;
            }
        }
    free(inv);
}

/* ids[TE_SEQ], n_real -> out[TE_SEQ][TE_TAPS * hidden]: the hidden states after layers 9, 18 and 27, side by side
 * (token-major: tap 0's hidden values, then tap 1's, then tap 2's).
 * The sequence is causal and the attention mask hides the padding: a real token i sees keys 0..i (as in an unpadded
 * run), and a PADDING query, whose position is its row index like any other, sees exactly the n_real real keys. Its own
 * row still goes through every layer, because the transformer receives all 512 rows. */
static float *te_forward(Te *te, const int *ids, int n_real){
    const int T = TE_SEQ;
    int H = te->hidden, qd = te->heads * te->hd, kd = te->kv * te->hd, I = te->inter;
    float *x = fmalloc((size_t)T * H), *h = fmalloc((size_t)T * H);
    float *q = fmalloc((size_t)T * qd), *k = fmalloc((size_t)T * kd), *v = fmalloc((size_t)T * kd);
    float *a = fmalloc((size_t)T * qd), *g = fmalloc((size_t)T * I), *u = fmalloc((size_t)T * I);
    float *out = fmalloc((size_t)T * TE_TAPS * H);
    int *qlim = xmalloc(sizeof(int) * T);
    for (int i = 0; i < T; i++) qlim[i] = i < n_real ? i + 1 : n_real;
    int esz = te->embed->dtype == 0 ? 2 : 4;
    void *row = xmalloc((size_t)H * esz);
    for (int t = 0; t < T; t++) {
        float *dst = x + (int64_t)t * H;
        if (ids[t] < 0 || ids[t] >= te->vocab) { fprintf(stderr, "[flux2] token id %d out of range\n", ids[t]); exit(1); }
        st_pread_full(te->embed->fd, row, (int64_t)H * esz, te->embed->off + (int64_t)ids[t] * H * esz, "embed row");
        if (esz == 2) for (int i = 0; i < H; i++) dst[i] = qi_bf16(((uint16_t *)row)[i]);
        else memcpy(dst, row, (size_t)H * 4);
    }
    free(row);
    for (int l = 0; l < TE_USED; l++) {
        TeLayer *L = &te->L[l];
        rmsnorm_rows(h, x, L->ln1, T, H, te->eps, 0);
        linear(q, h, T, &L->q); linear(k, h, T, &L->k); linear(v, h, T, &L->v);
        rmsnorm_rows(q, q, L->qn, T * te->heads, te->hd, te->eps, 0);
        rmsnorm_rows(k, k, L->kn, T * te->kv, te->hd, te->eps, 0);
        te_rope(q, T, te->heads, te->hd, qd, te->theta);
        te_rope(k, T, te->kv, te->hd, kd, te->theta);
        attention(a, qd, q, qd, T, k, v, kd, T, te->heads, te->kv, te->hd, 0, qlim);
        linear(h, a, T, &L->o);
        for (int64_t i = 0; i < (int64_t)T * H; i++) x[i] += h[i];
        rmsnorm_rows(h, x, L->ln2, T, H, te->eps, 0);
        linear(g, h, T, &L->gate); linear(u, h, T, &L->up);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)T * I; i++) g[i] = silu(g[i]) * u[i];
        linear(h, g, T, &L->down);
        for (int64_t i = 0; i < (int64_t)T * H; i++) x[i] += h[i];
        for (int j = 0; j < TE_TAPS; j++)
            if (l + 1 == g_te_tap[j])
                for (int t = 0; t < T; t++)
                    memcpy(out + ((int64_t)t * TE_TAPS + j) * H, x + (int64_t)t * H, (size_t)H * sizeof(float));
    }
    free(x); free(h); free(q); free(k); free(v); free(a); free(g); free(u); free(qlim);
    return out;
}

/* ---- transformer (Flux2Transformer2DModel) -------------------------------------------- */

/* Double-stream block: separate image and text projections (to_q/k/v, add_q/k/v_proj), one joint attention over
 * [text ; image], separate output projections and feed-forwards. Single-stream block: one fused projection to q, k, v
 * and the SwiGLU's two halves, one fused output projection. No bias anywhere. */
typedef struct { Lin q, k, v, o, aq, ak, av, ao, fi, fo, cfi, cfo; float *nq, *nk, *naq, *nak; } DBlock;
typedef struct { Lin qkvm, out; float *nq, *nk; } SBlock;
typedef struct {
    int dim, heads, hd, in_ch, joint, tch, nd, ns, inner;   /* inner = the feed-forward width (dim x mlp_ratio) */
    float eps, theta;
    int axes[4];
    int loaded;
    Lin xe, ce, t1, t2, mi, mt, ms, no, po;
    DBlock *D; SBlock *Sg;
} Dit;

static void dit_config(Dit *d, const char *model){
    char dir[2048]; snprintf(dir, sizeof dir, "%s/transformer", model);
    char *arena = NULL;
    jval *c = read_json(dir, "config.json", &arena);
    d->heads = (int)jnum(c, "num_attention_heads", 0);
    d->hd = (int)jnum(c, "attention_head_dim", 0);
    d->in_ch = (int)jnum(c, "in_channels", 0);
    d->joint = (int)jnum(c, "joint_attention_dim", 0);
    d->tch = (int)jnum(c, "timestep_guidance_channels", 256);
    d->nd = (int)jnum(c, "num_layers", 0);
    d->ns = (int)jnum(c, "num_single_layers", 0);
    double ratio = jnum(c, "mlp_ratio", 3.0);
    d->eps = (float)jnum(c, "eps", 1e-6);
    d->theta = (float)jnum(c, "rope_theta", 2000);
    int patch = (int)jnum(c, "patch_size", 1), guid = jbool(c, "guidance_embeds", 0), outc = (int)jnum(c, "out_channels", 0);
    jval *ax = c ? json_get(c, "axes_dims_rope") : NULL;
    int nax = ax && ax->t == J_ARR ? ax->len : 0, axsum = 0;
    for (int i = 0; i < 4; i++) { d->axes[i] = i < nax && ax->kids[i]->t == J_NUM ? (int)ax->kids[i]->num : 0; axsum += d->axes[i]; }
    json_free(c); free(arena);
    d->dim = d->heads * d->hd;
    d->inner = (int)(d->dim * ratio);
    /* bounded like every config that sizes a buffer; klein is not guidance-distilled into an input and has no patching */
    if (d->heads <= 0 || d->heads > 1024 || d->hd <= 0 || d->hd > 1024 || d->hd % 2 || d->dim > 65536 ||
        d->in_ch <= 0 || d->in_ch > 4096 || d->joint <= 0 || d->joint > 1 << 20 || d->tch < 2 || d->tch > 4096 ||
        d->tch % 2 || d->nd < 0 || d->nd > 256 || d->ns < 0 || d->ns > 512 || nax != 4 || axsum != d->hd ||
        d->axes[0] % 2 || d->axes[1] % 2 || d->axes[2] % 2 || d->axes[3] % 2 || ratio < 1 || ratio > 16 ||
        d->inner <= 0 || patch != 1 || guid || (outc && outc != d->in_ch)) {
        fprintf(stderr, "[flux2] transformer/config.json: unsupported shape (patch_size 1, no guidance embedding, "
                        "4 rope axes that sum to the head width)\n");
        exit(1);
    }
}

static void dblock_load(shards *S, const char *pre, const Dit *d, DBlock *B){
    char n[256];
    int D = d->dim, I = d->inner;
#define BN(s) (snprintf(n, sizeof n, "%s.%s", pre, s), n)
    lin_load(S, BN("attn.to_q.weight"), D, D, g_bits, &B->q);
    lin_load(S, BN("attn.to_k.weight"), D, D, g_bits, &B->k);
    lin_load(S, BN("attn.to_v.weight"), D, D, g_bits, &B->v);
    lin_load(S, BN("attn.to_out.0.weight"), D, D, g_bits, &B->o);
    lin_load(S, BN("attn.add_q_proj.weight"), D, D, g_bits, &B->aq);
    lin_load(S, BN("attn.add_k_proj.weight"), D, D, g_bits, &B->ak);
    lin_load(S, BN("attn.add_v_proj.weight"), D, D, g_bits, &B->av);
    lin_load(S, BN("attn.to_add_out.weight"), D, D, g_bits, &B->ao);
    lin_load(S, BN("ff.linear_in.weight"), 2 * I, D, g_bits, &B->fi);
    lin_load(S, BN("ff.linear_out.weight"), D, I, g_bits, &B->fo);
    lin_load(S, BN("ff_context.linear_in.weight"), 2 * I, D, g_bits, &B->cfi);
    lin_load(S, BN("ff_context.linear_out.weight"), D, I, g_bits, &B->cfo);
    B->nq = vec_load(S, BN("attn.norm_q.weight"), d->hd);
    B->nk = vec_load(S, BN("attn.norm_k.weight"), d->hd);
    B->naq = vec_load(S, BN("attn.norm_added_q.weight"), d->hd);
    B->nak = vec_load(S, BN("attn.norm_added_k.weight"), d->hd);
#undef BN
    Lin *all[] = { &B->q, &B->k, &B->v, &B->o, &B->aq, &B->ak, &B->av, &B->ao, &B->fi, &B->fo, &B->cfi, &B->cfo };
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) all[i]->act8 = all[i]->gpu = 1;
}
static void sblock_load(shards *S, const char *pre, const Dit *d, SBlock *B){
    char n[256];
    int D = d->dim, I = d->inner;
#define BN(s) (snprintf(n, sizeof n, "%s.%s", pre, s), n)
    lin_load(S, BN("attn.to_qkv_mlp_proj.weight"), 3 * D + 2 * I, D, g_bits, &B->qkvm);
    lin_load(S, BN("attn.to_out.weight"), D, D + I, g_bits, &B->out);
    B->nq = vec_load(S, BN("attn.norm_q.weight"), d->hd);
    B->nk = vec_load(S, BN("attn.norm_k.weight"), d->hd);
#undef BN
    B->qkvm.act8 = B->qkvm.gpu = B->out.act8 = B->out.gpu = 1;
}
static size_t dblock_bytes(const DBlock *B){
    return lin_bytes(&B->q) + lin_bytes(&B->k) + lin_bytes(&B->v) + lin_bytes(&B->o) + lin_bytes(&B->aq) +
           lin_bytes(&B->ak) + lin_bytes(&B->av) + lin_bytes(&B->ao) + lin_bytes(&B->fi) + lin_bytes(&B->fo) +
           lin_bytes(&B->cfi) + lin_bytes(&B->cfo);
}

static void dit_load(Dit *d, const char *model){
    if (d->loaded) return;
    char dir[2048]; snprintf(dir, sizeof dir, "%s/transformer", model);
    shards S; memset(&S, 0, sizeof S);
    st_init(&S, dir);
    double t0 = now_s();
    int D = d->dim;
    /* the small, shared matrices stay f32: they are read once a step and the whole picture depends on them */
    lin_load(&S, "x_embedder.weight", D, d->in_ch, 32, &d->xe);
    lin_load(&S, "context_embedder.weight", D, d->joint, g_bits, &d->ce);
    lin_load(&S, "time_guidance_embed.timestep_embedder.linear_1.weight", D, d->tch, 32, &d->t1);
    lin_load(&S, "time_guidance_embed.timestep_embedder.linear_2.weight", D, D, 32, &d->t2);
    lin_load(&S, "double_stream_modulation_img.linear.weight", 6 * D, D, 32, &d->mi);
    lin_load(&S, "double_stream_modulation_txt.linear.weight", 6 * D, D, 32, &d->mt);
    lin_load(&S, "single_stream_modulation.linear.weight", 3 * D, D, 32, &d->ms);
    lin_load(&S, "norm_out.linear.weight", 2 * D, D, 32, &d->no);
    lin_load(&S, "proj_out.weight", d->in_ch, D, 32, &d->po);
    d->xe.gpu = d->ce.gpu = d->t1.gpu = d->t2.gpu = d->mi.gpu = d->mt.gpu = d->ms.gpu = d->no.gpu = d->po.gpu = 1;
    d->D = calloc(d->nd ? d->nd : 1, sizeof(DBlock));
    d->Sg = calloc(d->ns ? d->ns : 1, sizeof(SBlock));
    size_t bytes = lin_bytes(&d->ce);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(qi_load_threads()) reduction(+:bytes)
    for (int l = 0; l < d->nd; l++) {
        char pre[96]; snprintf(pre, sizeof pre, "transformer_blocks.%d", l);
        dblock_load(&S, pre, d, &d->D[l]);
        bytes += dblock_bytes(&d->D[l]);
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(qi_load_threads()) reduction(+:bytes)
    for (int l = 0; l < d->ns; l++) {
        char pre[96]; snprintf(pre, sizeof pre, "single_transformer_blocks.%d", l);
        sblock_load(&S, pre, d, &d->Sg[l]);
        bytes += lin_bytes(&d->Sg[l].qkvm) + lin_bytes(&d->Sg[l].out);
    }
    st_destroy(&S);
    d->loaded = 1;
    fprintf(stderr, "[flux2] transformer: %d double + %d single blocks, %.2f GB resident, %.1f s\n",
            d->nd, d->ns, bytes / 1e9, now_s() - t0);
}

/* The timestep embedding: `t` is what the transformer ends up with after its own x 1000 (the pipeline hands it
 * t / 1000), sinusoids [cos | sin] of tch values (flip_sin_to_cos, no frequency shift, max period 10000), then
 * Linear, SiLU, Linear. temb[dim]. */
static void dit_temb(const Dit *d, float t, float *temb){
    int half = d->tch / 2;
    float *e = fmalloc(d->tch), *h = fmalloc(d->dim);
    for (int i = 0; i < half; i++) {
        float f = expf(-logf(10000.f) * (float)i / (float)half), a = t * f;
        e[i] = cosf(a); e[half + i] = sinf(a);
    }
    linear(h, e, 1, &d->t1);
    for (int i = 0; i < d->dim; i++) h[i] = silu(h[i]);
    linear(temb, h, 1, &d->t2);
    free(e); free(h);
}

/* The 4-axis rotary table for N positions: ids[N][4] -> cs, sn [N][hd]. Axis a owns axes[a] of the head's values, with
 * one frequency per PAIR of values (1 / theta^(2j / axes[a])), each repeated for both members of the pair. */
static void dit_rope_table(const Dit *d, const int64_t *ids, int N, float *cs, float *sn){
    int off = 0;
    for (int a = 0; a < 4; a++) {
        int da = d->axes[a];
        for (int j = 0; j < da / 2; j++) {
            double f = 1.0 / pow((double)d->theta, (double)(2 * j) / (double)da);
            for (int t = 0; t < N; t++) {
                double ang = (double)ids[(int64_t)t * 4 + a] * f;
                float c = (float)cos(ang), s = (float)sin(ang);
                cs[(int64_t)t * d->hd + off + 2 * j] = cs[(int64_t)t * d->hd + off + 2 * j + 1] = c;
                sn[(int64_t)t * d->hd + off + 2 * j] = sn[(int64_t)t * d->hd + off + 2 * j + 1] = s;
            }
        }
        off += da;
    }
}
/* x[N][heads*hd] (row stride ld): rotate adjacent pairs, out[2i] = x[2i] c - x[2i+1] s, out[2i+1] = x[2i+1] c + x[2i] s. */
static void dit_rope_apply(float *x, int N, int heads, int hd, int ld, const float *cs, const float *sn){
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < N; t++)
        for (int h = 0; h < heads; h++) {
            float *r = x + (int64_t)t * ld + (int64_t)h * hd;
            const float *c = cs + (int64_t)t * hd, *s = sn + (int64_t)t * hd;
            for (int i = 0; i < hd; i += 2) {
                float x0 = r[i], x1 = r[i + 1];
                r[i] = x0 * c[i] - x1 * s[i];
                r[i + 1] = x1 * c[i + 1] + x0 * s[i + 1];
            }
        }
}

/* y = LayerNorm(x) (no affine) * (1 + scale) + shift, shift and scale being ONE vector for all rows (the modulation
 * comes from the timestep alone). */
static void layernorm_ss(float *y, const float *x, const float *shift, const float *scale, int T, int D, float eps){
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *r = x + (int64_t)t * D; float *o = y + (int64_t)t * D;
        double m = 0; for (int i = 0; i < D; i++) m += r[i];
        m /= D;
        double v = 0; for (int i = 0; i < D; i++) { double dd = r[i] - m; v += dd * dd; }
        v /= D;
        float inv = 1.f / sqrtf((float)v + eps), mf = (float)m;
        for (int i = 0; i < D; i++) o[i] = (r[i] - mf) * inv * (1.f + scale[i]) + shift[i];
    }
}
/* x += gate * y, the gate being one vector for all rows */
static void add_gated(float *x, const float *y, const float *gate, int T, int D){
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        float *xr = x + (int64_t)t * D; const float *yr = y + (int64_t)t * D;
        for (int i = 0; i < D; i++) xr[i] += gate[i] * yr[i];
    }
}
/* SwiGLU over rows of [a | b] (2n wide): out[n] = silu(a) * b */
static void swiglu_rows(float *out, const float *in, int T, int n){
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *r = in + (int64_t)t * 2 * n; float *o = out + (int64_t)t * n;
        for (int i = 0; i < n; i++) o[i] = silu(r[i]) * r[n + i];
    }
}

/* Taps for the oracle: any non-NULL pointer is filled (copied) when the forward passes that point. */
typedef struct {
    float *temb, *mod_i, *mod_t, *mod_s, *xe, *ce, *norm_out;
    float **dbl_c, **dbl_x;     /* per double block: the text stream and the image stream after it */
    float *sgl_first, *sgl_last;    /* the whole [text ; image] sequence after the first and the last single block */
} DitTap;

/* Text rows come first. txt[Nt][joint], img[Ni][in_ch], ids [N][4] (text ids then image ids), out[Ni][in_ch]. */
static void dit_forward(Dit *d, const float *txt, int Nt, const float *img, int Ni, const int64_t *ids, float t,
                        float *out, DitTap *tap){
    const int D = d->dim, I = d->inner, N = Nt + Ni, hd = d->hd, H = d->heads;
    float *temb = fmalloc(D), *act = fmalloc(D);
    dit_temb(d, t, temb);
    for (int i = 0; i < D; i++) act[i] = silu(temb[i]);
    float *mod_i = fmalloc(6 * D), *mod_t = fmalloc(6 * D), *mod_s = fmalloc(3 * D);
    linear(mod_i, act, 1, &d->mi); linear(mod_t, act, 1, &d->mt); linear(mod_s, act, 1, &d->ms);
    if (tap && tap->temb) memcpy(tap->temb, temb, (size_t)D * 4);
    if (tap && tap->mod_i) memcpy(tap->mod_i, mod_i, (size_t)6 * D * 4);
    if (tap && tap->mod_t) memcpy(tap->mod_t, mod_t, (size_t)6 * D * 4);
    if (tap && tap->mod_s) memcpy(tap->mod_s, mod_s, (size_t)3 * D * 4);

    float *hs = fmalloc((size_t)N * D);                 /* [text ; image] */
    linear(hs, txt, Nt, &d->ce);
    linear(hs + (int64_t)Nt * D, img, Ni, &d->xe);
    if (tap && tap->ce) memcpy(tap->ce, hs, (size_t)Nt * D * 4);
    if (tap && tap->xe) memcpy(tap->xe, hs + (int64_t)Nt * D, (size_t)Ni * D * 4);

    float *cs = fmalloc((size_t)N * hd), *sn = fmalloc((size_t)N * hd);
    dit_rope_table(d, ids, N, cs, sn);

    int wide = 3 * D + 2 * I;                            /* the single block's fused projection */
    if (2 * I > wide) wide = 2 * I;
    float *nh = fmalloc((size_t)N * D), *q = fmalloc((size_t)N * D), *k = fmalloc((size_t)N * D), *v = fmalloc((size_t)N * D);
    float *at = fmalloc((size_t)N * D), *pr = fmalloc((size_t)N * D), *ff = fmalloc((size_t)N * wide);
    float *sw = fmalloc((size_t)N * I);

    for (int l = 0; l < d->nd; l++) {
        DBlock *B = &d->D[l];
        float *xt = hs, *xi = hs + (int64_t)Nt * D;       /* the two streams, in place */
        const float *si = mod_i, *ci = mod_i + D, *gi = mod_i + 2 * D, *sm = mod_i + 3 * D, *cm = mod_i + 4 * D, *gm = mod_i + 5 * D;
        const float *ts = mod_t, *tc = mod_t + D, *tg = mod_t + 2 * D, *tsm = mod_t + 3 * D, *tcm = mod_t + 4 * D, *tgm = mod_t + 5 * D;
        layernorm_ss(nh + (int64_t)Nt * D, xi, si, ci, Ni, D, d->eps);
        layernorm_ss(nh, xt, ts, tc, Nt, D, d->eps);
        linear(q + (int64_t)Nt * D, nh + (int64_t)Nt * D, Ni, &B->q);
        linear(k + (int64_t)Nt * D, nh + (int64_t)Nt * D, Ni, &B->k);
        linear(v + (int64_t)Nt * D, nh + (int64_t)Nt * D, Ni, &B->v);
        linear(q, nh, Nt, &B->aq); linear(k, nh, Nt, &B->ak); linear(v, nh, Nt, &B->av);
        rmsnorm_rows(q + (int64_t)Nt * D, q + (int64_t)Nt * D, B->nq, Ni * H, hd, d->eps, 0);
        rmsnorm_rows(k + (int64_t)Nt * D, k + (int64_t)Nt * D, B->nk, Ni * H, hd, d->eps, 0);
        rmsnorm_rows(q, q, B->naq, Nt * H, hd, d->eps, 0);
        rmsnorm_rows(k, k, B->nak, Nt * H, hd, d->eps, 0);
        dit_rope_apply(q, N, H, hd, D, cs, sn);
        dit_rope_apply(k, N, H, hd, D, cs, sn);
        attention(at, D, q, D, N, k, v, D, N, H, H, hd, -1, NULL);
        linear(pr + (int64_t)Nt * D, at + (int64_t)Nt * D, Ni, &B->o);
        linear(pr, at, Nt, &B->ao);
        add_gated(xi, pr + (int64_t)Nt * D, gi, Ni, D);
        add_gated(xt, pr, tg, Nt, D);
        /* feed-forwards, per stream */
        layernorm_ss(nh + (int64_t)Nt * D, xi, sm, cm, Ni, D, d->eps);
        linear(ff, nh + (int64_t)Nt * D, Ni, &B->fi);
        swiglu_rows(sw, ff, Ni, I);
        linear(pr + (int64_t)Nt * D, sw, Ni, &B->fo);
        add_gated(xi, pr + (int64_t)Nt * D, gm, Ni, D);
        layernorm_ss(nh, xt, tsm, tcm, Nt, D, d->eps);
        linear(ff, nh, Nt, &B->cfi);
        swiglu_rows(sw, ff, Nt, I);
        linear(pr, sw, Nt, &B->cfo);
        add_gated(xt, pr, tgm, Nt, D);
        if (tap && tap->dbl_c && tap->dbl_c[l]) memcpy(tap->dbl_c[l], xt, (size_t)Nt * D * 4);
        if (tap && tap->dbl_x && tap->dbl_x[l]) memcpy(tap->dbl_x[l], xi, (size_t)Ni * D * 4);
    }
    float *cat = fmalloc((size_t)N * (D + I));
    for (int l = 0; l < d->ns; l++) {
        SBlock *B = &d->Sg[l];
        layernorm_ss(nh, hs, mod_s, mod_s + D, N, D, d->eps);
        linear(ff, nh, N, &B->qkvm);                     /* per row: [q | k | v | mlp gate and up halves] */
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < N; t++) {
            const float *r = ff + (int64_t)t * wide;
            memcpy(q + (int64_t)t * D, r, (size_t)D * 4);
            memcpy(k + (int64_t)t * D, r + D, (size_t)D * 4);
            memcpy(v + (int64_t)t * D, r + 2 * D, (size_t)D * 4);
            const float *m = r + 3 * D; float *o = cat + (int64_t)t * (D + I) + D;
            for (int i = 0; i < I; i++) o[i] = silu(m[i]) * m[I + i];
        }
        rmsnorm_rows(q, q, B->nq, N * H, hd, d->eps, 0);
        rmsnorm_rows(k, k, B->nk, N * H, hd, d->eps, 0);
        dit_rope_apply(q, N, H, hd, D, cs, sn);
        dit_rope_apply(k, N, H, hd, D, cs, sn);
        attention(at, D, q, D, N, k, v, D, N, H, H, hd, -1, NULL);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < N; t++) memcpy(cat + (int64_t)t * (D + I), at + (int64_t)t * D, (size_t)D * 4);
        linear(pr, cat, N, &B->out);
        add_gated(hs, pr, mod_s + 2 * D, N, D);
        if (tap && l == 0 && tap->sgl_first) memcpy(tap->sgl_first, hs, (size_t)N * D * 4);
        if (tap && l == d->ns - 1 && tap->sgl_last) memcpy(tap->sgl_last, hs, (size_t)N * D * 4);
    }
    /* the image rows only: adaptive LayerNorm from the timestep (scale first, then shift), then the output projection */
    float *emb = fmalloc(2 * D);
    linear(emb, act, 1, &d->no);
    float *xi = hs + (int64_t)Nt * D;
    layernorm_ss(nh, xi, emb + D, emb, Ni, D, d->eps);
    if (tap && tap->norm_out) memcpy(tap->norm_out, nh, (size_t)Ni * D * 4);
    linear(out, nh, Ni, &d->po);
    free(temb); free(act); free(mod_i); free(mod_t); free(mod_s); free(hs); free(cs); free(sn); free(nh); free(q); free(k);
    free(v); free(at); free(pr); free(ff); free(sw); free(cat); free(emb);
}

/* ---- oracle: every stage against a reference dump (tools/flux2_ref.py) ---------------- */

/* Compare a computed tensor with the reference: max abs error and the ratio of norms of the error and the reference. */
static double cmp(const char *what, const float *got, const float *want, size_t n){
    double emax = 0, en = 0, wn = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)got[i] - want[i];
        if (fabs(d) > emax) emax = fabs(d);
        en += d * d; wn += (double)want[i] * want[i];
    }
    double rel = wn > 0 ? sqrt(en / wn) : sqrt(en);
    fprintf(stderr, "[oracle] %-26s n=%-9zu max|err| %.3e  rel %.3e\n", what, n, emax, rel);
    return rel;
}
static float *ref_tensor(shards *S, const char *name, int64_t *n){
    st_tensor *t = st_find(S, name);
    if (!t) return NULL;
    int64_t numel = 1; for (int i = 0; i < t->rank; i++) numel *= t->shape[i];
    float *v = fmalloc((size_t)numel);
    if (t->dtype == 6) {    /* int64 ids */
        int64_t *raw = xmalloc((size_t)numel * 8);
        st_pread_full(t->fd, raw, numel * 8, t->off, "ref");
        for (int64_t i = 0; i < numel; i++) v[i] = (float)raw[i];
        free(raw);
    } else st_read_f32(S, name, v, 0);
    if (n) *n = numel;
    return v;
}

/* int8 weights keep a few percent; f32 weights (COLI_IMG_BITS=32) must match to summation order */
static double oracle_limit(double f32, double bf16, double i8){ return g_bits == 32 ? f32 : g_bits == 16 ? bf16 : i8; }

static int run_oracle(const char *model, const char *refdir){
    shards R; memset(&R, 0, sizeof R);
    st_init(&R, refdir);
    static Te te;
    te_config(&te, model);
    te_tokenizer(&te, model);
    int rc = 0;

    /* 1. the tokenizer: the reference's chat text is in prompt_text.txt next to the dump */
    char path[2048]; snprintf(path, sizeof path, "%s/prompt_text.txt", refdir);
    char *ptext = read_file(path);
    int64_t nref = 0, nmask = 0;
    float *ids_ref = ref_tensor(&R, "ids", &nref), *mask_ref = ref_tensor(&R, "mask", &nmask);
    if (!ids_ref || !mask_ref || nref != TE_SEQ || nmask != TE_SEQ) { fprintf(stderr, "[oracle] the dump has no ids/mask of %d\n", TE_SEQ); return 1; }
    int nreal_ref = 0; for (int i = 0; i < TE_SEQ; i++) nreal_ref += mask_ref[i] > 0.5f;
    /* the user's words sit between the markers of the chat text */
    const char *u0 = ptext ? strstr(ptext, "<|im_start|>user\n") : NULL;
    const char *u1 = ptext ? strstr(ptext, "<|im_end|>\n<|im_start|>assistant\n") : NULL;
    if (!u0 || !u1) { fprintf(stderr, "[oracle] prompt_text.txt is not the expected chat text\n"); return 1; }
    u0 += strlen("<|im_start|>user\n");
    char *prompt = xmalloc((size_t)(u1 - u0) + 1);
    memcpy(prompt, u0, (size_t)(u1 - u0)); prompt[u1 - u0] = 0;
    int n; int *ids = te_encode_prompt(&te, prompt, &n);
    int same = n == nreal_ref;
    for (int i = 0; same && i < TE_SEQ; i++) same = ids[i] == (int)ids_ref[i];
    fprintf(stderr, "[oracle] %-26s %d real of %d ids, %s\n", "tokenizer", n, TE_SEQ, same ? "identical to the reference (padding included)" : "DIFFERENT");
    if (!same) rc = 1;

    /* 2. the text encoder, from the reference's own ids */
    int rid[TE_SEQ]; for (int i = 0; i < TE_SEQ; i++) rid[i] = (int)ids_ref[i];
    te_load(&te, model);
    double t0 = now_s();
    float *emb = te_forward(&te, rid, nreal_ref);
    fprintf(stderr, "[oracle] text encoder forward %.1f s\n", now_s() - t0);
    int64_t ne = 0; float *emb_ref = ref_tensor(&R, "embeds", &ne);
    if (!emb_ref || ne != (int64_t)TE_SEQ * TE_TAPS * te.hidden) { fprintf(stderr, "[oracle] bad embeds in the dump\n"); return 1; }
    /* the real rows and the padding rows apart: a wrong mask shows in the padding rows only */
    size_t rw = (size_t)TE_TAPS * te.hidden;
    double rel = cmp("text encoder", emb, emb_ref, (size_t)ne);
    double rel_real = cmp("  real rows", emb, emb_ref, (size_t)nreal_ref * rw);
    double rel_pad = cmp("  padding rows", emb + (size_t)nreal_ref * rw, emb_ref + (size_t)nreal_ref * rw,
                         (size_t)(TE_SEQ - nreal_ref) * rw);
    double limit = oracle_limit(2e-4, 2e-2, 0.12);
    if (!(rel < limit) || !(rel_real < limit) || !(rel_pad < limit)) {
        fprintf(stderr, "[oracle] text encoder: rel %.3e / %.3e / %.3e is over %.1e\n", rel, rel_real, rel_pad, limit);
        rc = 1;
    }
    free(emb); free(ids);
    te_unload(&te);

    /* 3. the transformer, from the reference's prompt embeddings (not ours): one evaluation at step 0, with taps */
    static Dit dit;
    dit_config(&dit, model);
    dit_load(&dit, model);
    {
        int64_t nl = 0, nti = 0, nii = 0, nts = 0;
        st_tensor *lt = st_find(&R, "init_latent");
        float *lat0 = ref_tensor(&R, "init_latent", &nl), *tid = ref_tensor(&R, "text_ids", &nti);
        float *iid = ref_tensor(&R, "img_ids", &nii), *tsr = ref_tensor(&R, "timesteps", &nts);
        if (!lat0 || !lt || lt->rank != 4 || !tid || !iid || !tsr || nts < 1) { fprintf(stderr, "[oracle] bad init_latent/ids/timesteps\n"); return 1; }
        int C = (int)lt->shape[1], gh = (int)lt->shape[2], gw = (int)lt->shape[3];
        int Nt = TE_SEQ, Ni = gh * gw;
        if (C != dit.in_ch || nti != (int64_t)Nt * 4 || nii != (int64_t)Ni * 4 || dit.joint != TE_TAPS * te.hidden) {
            fprintf(stderr, "[oracle] the dump does not fit the transformer (C %d vs %d, joint %d vs %d)\n", C, dit.in_ch, dit.joint, TE_TAPS * te.hidden);
            return 1;
        }
        float *tok = fmalloc((size_t)Ni * C);     /* the noise packed: token n = row * gw + col, the channels C */
        for (int n = 0; n < Ni; n++) for (int c = 0; c < C; c++) tok[(int64_t)n * C + c] = lat0[(int64_t)c * Ni + n];
        int64_t *ids64 = xmalloc(sizeof(int64_t) * (size_t)(Nt + Ni) * 4);
        for (int i = 0; i < Nt * 4; i++) ids64[i] = (int64_t)tid[i];
        for (int i = 0; i < Ni * 4; i++) ids64[(int64_t)Nt * 4 + i] = (int64_t)iid[i];
        const int D = dit.dim, N = Nt + Ni;
        DitTap tp; memset(&tp, 0, sizeof tp);
        tp.temb = fmalloc(D); tp.mod_i = fmalloc(6 * D); tp.mod_t = fmalloc(6 * D); tp.mod_s = fmalloc(3 * D);
        tp.xe = fmalloc((size_t)Ni * D); tp.ce = fmalloc((size_t)Nt * D); tp.norm_out = fmalloc((size_t)Ni * D);
        tp.sgl_first = fmalloc((size_t)N * D); tp.sgl_last = fmalloc((size_t)N * D);
        tp.dbl_c = calloc(dit.nd ? dit.nd : 1, sizeof(float *)); tp.dbl_x = calloc(dit.nd ? dit.nd : 1, sizeof(float *));
        for (int l = 0; l < dit.nd; l++) { tp.dbl_c[l] = fmalloc((size_t)Nt * D); tp.dbl_x[l] = fmalloc((size_t)Ni * D); }
        float *pred = fmalloc((size_t)Ni * C);
        t0 = now_s();
        dit_forward(&dit, emb_ref, Nt, tok, Ni, ids64, tsr[0], pred, &tp);
        fprintf(stderr, "[oracle] transformer forward %.1f s (%d text + %d image tokens)\n", now_s() - t0, Nt, Ni);
        double lim = oracle_limit(3e-6, 3e-6, 0.15);   /* the tiny fixture's weights are bf16-exact: 16 bits is as exact as 32 */
        struct { const char *name; const float *got; size_t n; } rows[64]; int nr = 0;
        char names[64][40];
#define ROW(nm, ptr, cnt) do { snprintf(names[nr], 40, "%s", nm); rows[nr].name = names[nr]; rows[nr].got = (ptr); rows[nr].n = (cnt); nr++; } while (0)
        ROW("dit_temb", tp.temb, (size_t)D); ROW("dit_mod_img", tp.mod_i, (size_t)6 * D);
        ROW("dit_mod_txt", tp.mod_t, (size_t)6 * D); ROW("dit_mod_single", tp.mod_s, (size_t)3 * D);
        ROW("dit_x_embed", tp.xe, (size_t)Ni * D); ROW("dit_ctx_embed", tp.ce, (size_t)Nt * D);
        for (int l = 0; l < dit.nd && nr < 60; l++) {
            char nm[40];
            snprintf(nm, sizeof nm, "dit_double%d_0", l); ROW(nm, tp.dbl_c[l], (size_t)Nt * D);
            snprintf(nm, sizeof nm, "dit_double%d_1", l); ROW(nm, tp.dbl_x[l], (size_t)Ni * D);
        }
        { char nm[40]; snprintf(nm, sizeof nm, "dit_single%d", 0); ROW(nm, tp.sgl_first, (size_t)N * D);
          snprintf(nm, sizeof nm, "dit_single%d", dit.ns - 1); ROW(nm, tp.sgl_last, (size_t)N * D); }
        ROW("dit_norm_out", tp.norm_out, (size_t)Ni * D); ROW("dit_pred0", pred, (size_t)Ni * C);
#undef ROW
        for (int i = 0; i < nr; i++) {
            int64_t nn = 0; float *want = ref_tensor(&R, rows[i].name, &nn);
            if (!want || (size_t)nn != rows[i].n) { fprintf(stderr, "[oracle] %s: missing or the wrong size in the dump\n", rows[i].name); rc = 1; free(want); continue; }
            double r = cmp(rows[i].name, rows[i].got, want, rows[i].n);
            if (!(r < lim)) { fprintf(stderr, "[oracle] %s: rel %.3e is over %.1e\n", rows[i].name, r, lim); rc = 1; }
            free(want);
        }
        free(tok); free(ids64); free(pred); free(lat0); free(tid); free(iid); free(tsr);
    }
    free(emb_ref);
    fprintf(stderr, "[oracle] %s\n", rc ? "FAILED" : "all stages so far agree with the reference");
    return rc;
}

static void usage(void){
    fprintf(stderr,
        "usage: flux2 --model DIR --ref REFDIR   compare every stage with a reference dump (tools/flux2_ref.py)\n"
        "       (text to picture, serving and editing are not built yet)\n"
        "env:   COLI_IMG_BITS=8|16|32 weight storage (default 8: int8 rows)\n"
        "       COLI_IMG_ACT8=0  f32 activations in the DiT (default where VNNI exists: int8)\n"
        "       COLI_IMG_LOAD_THREADS=n  layers loaded at once (default 4)\n");
}

int main(int argc, char **argv){
    coli_serve_binary_mode();
    const char *model = NULL, *ref = NULL;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--model") && v) { model = v; i++; }
        else if (!strcmp(a, "--ref") && v) { ref = v; i++; }
        else if (!strcmp(a, "--threads") && v) {
#ifdef _OPENMP
            omp_set_num_threads(atoi(v));
#endif
            i++;
        }
        else { usage(); return 2; }
    }
    if (!model || !ref) { usage(); return 2; }
    const char *b = getenv("COLI_IMG_BITS");
    if (b && *b) { g_bits = atoi(b); if (g_bits != 8 && g_bits != 16 && g_bits != 32) { usage(); return 2; } }
    const char *a8 = getenv("COLI_IMG_ACT8");
    g_act8 = !(a8 && *a8 == '0');
#ifndef QI_HAVE_VNNI
    g_act8 = 0;
#endif
    g_prof = getenv("FLUX2_PROF") != NULL;
    return run_oracle(model, ref);
}
