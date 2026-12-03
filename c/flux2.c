/* flux2.c -- FLUX.2 [klein] (4B and 9B) text-to-image and editing with reference pictures in pure C.   (see docs/flux2.md)
 *
 * The checkpoint is a diffusers directory (black-forest-labs/FLUX.2-klein-9B) with three networks that are never
 * needed at the same time:
 *
 *   text_encoder  a Qwen3 (36 layers; hidden 4096 in the 9B, 2560 in the 4B). Only a prefill, over the prompt padded
 *                 to exactly 512 tokens, and only the first 27 layers: the prompt's embedding is the hidden state
 *                 after layers 9, 18 and 27 (diffusers' hidden_states[9], [18], [27], none of them normed) stacked
 *                 into one 3 x hidden vector per token. Layers 28 to 36 and lm_head are not read.
 *   transformer   Flux2Transformer2DModel: double-stream blocks, then single-stream blocks, 4-axis RoPE.
 *   vae           AutoencoderKLFlux2: 32 latent channels, 2x2 latent patches, batch-norm latent statistics. Its decoder
 *                 makes the picture; its encoder (read only when a picture is sent to edit) turns each reference
 *                 picture into tokens that ride along with the image's own in every step.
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
#include "qwenimage_resize.h"    /* Pillow's Lanczos resize of RGBA, for the reference pictures of an edit */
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
        { Lin *all[] = { &L->q, &L->k, &L->v, &L->o, &L->gate, &L->up, &L->down };
          for (size_t i = 0; i < sizeof all / sizeof *all; i++) all[i]->gpu = 1; }   /* the card, when there is one */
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
typedef struct { Lin q, k, v, o, aq, ak, av, ao, fi, fo, cfi, cfo; float *nq, *nk, *naq, *nak;
                Lin fg, fu, cfg, cfu; /* the chain's row views of fi and cfi (flux2_chain.h) */ } DBlock;
typedef struct { Lin qkvm, out; float *nq, *nk;
                Lin q, k, v, g, u, oa, om; /* the chain's views of qkvm and its copies of out's halves */ } SBlock;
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

#ifdef COLI_VULKAN
#include "flux2_chain.h"   /* COLI_VK_CHAIN: the whole step on the device */
#endif

/* Taps for the oracle: any non-NULL pointer is filled (copied) when the forward passes that point. */
typedef struct {
    float *temb, *mod_i, *mod_t, *mod_s, *xe, *ce, *norm_out;
    float **dbl_c, **dbl_x;     /* per double block: the text stream and the image stream after it */
    float *sgl_first, *sgl_last;    /* the whole [text ; image] sequence after the first and the last single block */
} DitTap;

/* Text rows come first. txt[Nt][joint], img[Ni][in_ch], ids [N][4] (text ids then image ids), out[Nout][in_ch].
 * img holds the picture's own rows first and then any reference pictures' (editing): all Ni rows go through the blocks,
 * the prediction is made for the first Nout only (the rest of the output would be thrown away). */
static void dit_forward_rows(Dit *d, const float *txt, int Nt, const float *img, int Ni, int Nout, const int64_t *ids, float t,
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

    float *cs = fmalloc((size_t)N * hd), *sn = fmalloc((size_t)N * hd);
    dit_rope_table(d, ids, N, cs, sn);
#ifdef COLI_VULKAN
    if (!tap && g_vk_ready) {      /* the whole step on the device; a tap run stays on the CPU */
        float *emb = fmalloc(2 * D);
        linear(emb, act, 1, &d->no);
        int took = fc_step(d, txt, Nt, img, Ni, Nout, cs, sn, mod_i, mod_t, mod_s, emb, out);
        free(emb);
        if (took) { free(temb); free(act); free(mod_i); free(mod_t); free(mod_s); free(cs); free(sn); return; }
    }
#endif
    float *hs = fmalloc((size_t)N * D);                 /* [text ; image] */
    linear(hs, txt, Nt, &d->ce);
    linear(hs + (int64_t)Nt * D, img, Ni, &d->xe);
    if (tap && tap->ce) memcpy(tap->ce, hs, (size_t)Nt * D * 4);
    if (tap && tap->xe) memcpy(tap->xe, hs + (int64_t)Nt * D, (size_t)Ni * D * 4);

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
    layernorm_ss(nh, xi, emb + D, emb, Nout, D, d->eps);
    if (tap && tap->norm_out) memcpy(tap->norm_out, nh, (size_t)Nout * D * 4);
    linear(out, nh, Nout, &d->po);
    free(temb); free(act); free(mod_i); free(mod_t); free(mod_s); free(hs); free(cs); free(sn); free(nh); free(q); free(k);
    free(v); free(at); free(pr); free(ff); free(sw); free(cat); free(emb);
}
static void dit_forward(Dit *d, const float *txt, int Nt, const float *img, int Ni, const int64_t *ids, float t,
                        float *out, DitTap *tap){
    dit_forward_rows(d, txt, Nt, img, Ni, Ni, ids, t, out, tap);
}

/* ---- VAE decoder (AutoencoderKLFlux2: 32 latent channels, a 1x1 post-quant convolution, batch-norm latents) -------- */

/* Everything is NHWC f32: a pixel's channels are contiguous, so a 3x3 convolution is one matrix product over
 * im2col rows (taps in (ky, kx, channel) order) and its output rows are already NHWC. Convolutions run in bands of
 * rows so that the im2col matrix stays a few hundred MB at any size. */
typedef struct { int cin, cout, k; float *w, *b; void *vk; int bo; } Conv;   /* vk, bo: the device's copy and its bias (flux2_vae_vk.h) */
typedef struct { float *g, *b; int wo; } GNorm;
typedef struct { GNorm n1, n2; Conv c1, c2, sc; int has_sc, cin, cout; } VRes;
typedef struct { GNorm gn; Lin q, k, v, o; } VAttn;
typedef struct {
    Conv pq, in, out; GNorm nout; int has_pq;
    float *bn_mean, *bn_std;      /* [4 x latent_ch]: the running statistics of the 2x2-patched latents */
    float bn_eps;
    VRes mid[2]; VAttn att;
    VRes up[4][3]; Conv upc[4];
    int ch[4];                   /* channels of the up blocks, in decoding order */
    int groups, latent_ch; float eps, scaling, shift;
    int loaded;
    /* the encoder, read when a picture is to be edited (vae_enc_load): the down blocks run through ch[3] .. ch[0] */
    Conv ein, eout, equant, edc[3]; GNorm enorm; VRes edown[4][2], emid[2]; VAttn eatt;
    int has_q, eloaded;
} Vae;

static void conv_load(shards *S, const char *name, int cin, int cout, int k, Conv *c){
    char wn[256], bn[256];
    snprintf(wn, sizeof wn, "%s.weight", name); snprintf(bn, sizeof bn, "%s.bias", name);
    int64_t n = (int64_t)cout * cin * k * k;
    need_tensor(S, wn, cout, (int64_t)cin * k * k);
    float *raw = fmalloc((size_t)n);
    st_read_f32_cap(S, wn, raw, n, 1);
    c->cin = cin; c->cout = cout; c->k = k;
    c->w = fmalloc((size_t)n);
    for (int co = 0; co < cout; co++)
        for (int ci = 0; ci < cin; ci++)
            for (int ky = 0; ky < k; ky++)
                for (int kx = 0; kx < k; kx++)
                    c->w[(int64_t)co * k * k * cin + (kx * k + ky) * cin + ci] = raw[(((int64_t)co * cin + ci) * k + ky) * k + kx];
    free(raw);
    c->b = vec_load(S, bn, cout);
}
static void conv_free(Conv *c){
#ifdef COLI_VULKAN
    if (c->vk) coli_vk_tensor_free((ColiVkTensor *)c->vk);
#endif
    free(c->w); free(c->b); memset(c, 0, sizeof *c);
}
static void gnorm_load(shards *S, const char *name, int C, GNorm *g){
    char n[256];
    snprintf(n, sizeof n, "%s.weight", name); g->g = vec_load(S, n, C);
    snprintf(n, sizeof n, "%s.bias", name); g->b = vec_load(S, n, C);
}
static void gnorm_free(GNorm *g){ free(g->g); free(g->b); memset(g, 0, sizeof *g); }

static void vres_load(shards *S, const char *pre, int cin, int cout, VRes *r){
    char n[256];
    r->cin = cin; r->cout = cout;
    snprintf(n, sizeof n, "%s.norm1", pre); gnorm_load(S, n, cin, &r->n1);
    snprintf(n, sizeof n, "%s.conv1", pre); conv_load(S, n, cin, cout, 3, &r->c1);
    snprintf(n, sizeof n, "%s.norm2", pre); gnorm_load(S, n, cout, &r->n2);
    snprintf(n, sizeof n, "%s.conv2", pre); conv_load(S, n, cout, cout, 3, &r->c2);
    r->has_sc = cin != cout;
    if (r->has_sc) { snprintf(n, sizeof n, "%s.conv_shortcut", pre); conv_load(S, n, cin, cout, 1, &r->sc); }
}
static void vres_free(VRes *r){
    gnorm_free(&r->n1); gnorm_free(&r->n2); conv_free(&r->c1); conv_free(&r->c2);
    if (r->has_sc) conv_free(&r->sc);
    memset(r, 0, sizeof *r);
}

static void vae_config(Vae *v, const char *model){
    char dir[2048]; snprintf(dir, sizeof dir, "%s/vae", model);
    char *arena = NULL;
    jval *c = read_json(dir, "config.json", &arena);
    v->latent_ch = (int)jnum(c, "latent_channels", 32);
    v->groups = (int)jnum(c, "norm_num_groups", 32);
    v->scaling = (float)jnum(c, "scaling_factor", 1.0);   /* the Flux2 VAE has none: z is used as it comes */
    v->shift = (float)jnum(c, "shift_factor", 0.0);
    int lpb = (int)jnum(c, "layers_per_block", 2);
    int mid_attn = jbool(c, "mid_block_add_attention", 1);
    v->bn_eps = (float)jnum(c, "batch_norm_eps", 1e-4);
    jval *ps = json_get(c, "patch_size");
    int patch_ok = !ps || (ps->t == J_ARR && ps->len == 2 && ps->kids[0]->t == J_NUM && ps->kids[1]->t == J_NUM && (int)ps->kids[0]->num == 2 && (int)ps->kids[1]->num == 2);
    int pq = jbool(c, "use_post_quant_conv", 1);
    v->has_q = jbool(c, "use_quant_conv", 1);
    jval *bo = json_get(c, "block_out_channels");
    int ok = bo && bo->t == J_ARR && bo->len == 4;
    for (int i = 0; ok && i < 4; i++) {
        double x = bo->kids[i]->t == J_NUM ? bo->kids[i]->num : -1;
        ok = x > 0 && x <= 4096;
        if (ok) v->ch[3 - i] = (int)x;               /* the decoder walks the list backwards */
    }
    json_free(c); free(arena);
    v->eps = 1e-6f; v->has_pq = pq;
    if (!ok || lpb != 2 || !mid_attn || !patch_ok || v->latent_ch <= 0 || v->latent_ch > 64 || v->groups <= 0 || v->groups > 256) {
        fprintf(stderr, "[flux2] vae/config.json: unsupported shape (needs four blocks, layers_per_block 2, a mid attention, 2x2 latent patches)\n");
        exit(1);
    }
    for (int i = 0; i < 4; i++) if (v->ch[i] % v->groups) { fprintf(stderr, "[flux2] vae/config.json: channels not divisible by the groups\n"); exit(1); }
}

static void vae_load(Vae *v, const char *model){
    if (v->loaded) return;
    char dir[2048]; snprintf(dir, sizeof dir, "%s/vae", model);
    shards S; memset(&S, 0, sizeof S);
    st_init(&S, dir);
    double t0 = now_s();
    char n[256];
    if (v->has_pq) conv_load(&S, "post_quant_conv", v->latent_ch, v->latent_ch, 1, &v->pq);
    { int nb = 4 * v->latent_ch;
      float *var = vec_load(&S, "bn.running_var", nb);
      v->bn_mean = vec_load(&S, "bn.running_mean", nb); v->bn_std = fmalloc(nb);
      for (int i = 0; i < nb; i++) v->bn_std[i] = sqrtf(var[i] + v->bn_eps);
      free(var); }
    conv_load(&S, "decoder.conv_in", v->latent_ch, v->ch[0], 3, &v->in);
    for (int i = 0; i < 2; i++) { snprintf(n, sizeof n, "decoder.mid_block.resnets.%d", i); vres_load(&S, n, v->ch[0], v->ch[0], &v->mid[i]); }
    int C = v->ch[0];
    gnorm_load(&S, "decoder.mid_block.attentions.0.group_norm", C, &v->att.gn);
#define AT(s) (snprintf(n, sizeof n, "decoder.mid_block.attentions.0.%s", s), n)
    lin_load(&S, AT("to_q.weight"), C, C, 32, &v->att.q); v->att.q.bias = vec_load(&S, AT("to_q.bias"), C);
    lin_load(&S, AT("to_k.weight"), C, C, 32, &v->att.k); v->att.k.bias = vec_load(&S, AT("to_k.bias"), C);
    lin_load(&S, AT("to_v.weight"), C, C, 32, &v->att.v); v->att.v.bias = vec_load(&S, AT("to_v.bias"), C);
    lin_load(&S, AT("to_out.0.weight"), C, C, 32, &v->att.o); v->att.o.bias = vec_load(&S, AT("to_out.0.bias"), C);
#undef AT
    int prev = v->ch[0];
    for (int b = 0; b < 4; b++)
        for (int r = 0; r < 3; r++) {
            snprintf(n, sizeof n, "decoder.up_blocks.%d.resnets.%d", b, r);
            vres_load(&S, n, r == 0 ? prev : v->ch[b], v->ch[b], &v->up[b][r]);
            if (r == 2) prev = v->ch[b];
        }
    for (int b = 0; b < 3; b++) { snprintf(n, sizeof n, "decoder.up_blocks.%d.upsamplers.0.conv", b); conv_load(&S, n, v->ch[b], v->ch[b], 3, &v->upc[b]); }
    gnorm_load(&S, "decoder.conv_norm_out", v->ch[3], &v->nout);
    conv_load(&S, "decoder.conv_out", v->ch[3], 3, 3, &v->out);
    st_destroy(&S);
    v->loaded = 1;
    fprintf(stderr, "[flux2] vae decoder loaded, %.1f s\n", now_s() - t0);
}

static void vae_enc_free(Vae *v){
    if (!v->eloaded) return;
    conv_free(&v->ein); conv_free(&v->eout); gnorm_free(&v->enorm);
    if (v->has_q) conv_free(&v->equant);
    for (int b = 0; b < 4; b++) for (int r = 0; r < 2; r++) vres_free(&v->edown[b][r]);
    for (int b = 0; b < 3; b++) conv_free(&v->edc[b]);
    for (int i = 0; i < 2; i++) vres_free(&v->emid[i]);
    gnorm_free(&v->eatt.gn); lin_free(&v->eatt.q); lin_free(&v->eatt.k); lin_free(&v->eatt.v); lin_free(&v->eatt.o);
    v->eloaded = 0;
}

/* The encoder's weights (the decoder must have been loaded: its config is read). The down blocks start at the narrowest
 * width, ch[3], and widen to ch[0], where the mid block works. */
static void vae_enc_load(Vae *v, const char *model){
    if (v->eloaded) return;
    char dir[2048]; snprintf(dir, sizeof dir, "%s/vae", model);
    shards S; memset(&S, 0, sizeof S);
    st_init(&S, dir);
    double t0 = now_s();
    char n[256];
    const int ce[4] = { v->ch[3], v->ch[2], v->ch[1], v->ch[0] }, L = v->latent_ch;
    conv_load(&S, "encoder.conv_in", 3, ce[0], 3, &v->ein);
    for (int b = 0; b < 4; b++)
        for (int r = 0; r < 2; r++) {
            snprintf(n, sizeof n, "encoder.down_blocks.%d.resnets.%d", b, r);
            vres_load(&S, n, r == 0 ? ce[b ? b - 1 : 0] : ce[b], ce[b], &v->edown[b][r]);
        }
    for (int b = 0; b < 3; b++) { snprintf(n, sizeof n, "encoder.down_blocks.%d.downsamplers.0.conv", b); conv_load(&S, n, ce[b], ce[b], 3, &v->edc[b]); }
    for (int i = 0; i < 2; i++) { snprintf(n, sizeof n, "encoder.mid_block.resnets.%d", i); vres_load(&S, n, ce[3], ce[3], &v->emid[i]); }
    int C = ce[3];
    gnorm_load(&S, "encoder.mid_block.attentions.0.group_norm", C, &v->eatt.gn);
#define AT(s) (snprintf(n, sizeof n, "encoder.mid_block.attentions.0.%s", s), n)
    lin_load(&S, AT("to_q.weight"), C, C, 32, &v->eatt.q); v->eatt.q.bias = vec_load(&S, AT("to_q.bias"), C);
    lin_load(&S, AT("to_k.weight"), C, C, 32, &v->eatt.k); v->eatt.k.bias = vec_load(&S, AT("to_k.bias"), C);
    lin_load(&S, AT("to_v.weight"), C, C, 32, &v->eatt.v); v->eatt.v.bias = vec_load(&S, AT("to_v.bias"), C);
    lin_load(&S, AT("to_out.0.weight"), C, C, 32, &v->eatt.o); v->eatt.o.bias = vec_load(&S, AT("to_out.0.bias"), C);
#undef AT
    gnorm_load(&S, "encoder.conv_norm_out", ce[3], &v->enorm);
    conv_load(&S, "encoder.conv_out", ce[3], 2 * L, 3, &v->eout);
    if (v->has_q) conv_load(&S, "quant_conv", 2 * L, 2 * L, 1, &v->equant);
    st_destroy(&S);
    v->eloaded = 1;
    fprintf(stderr, "[flux2] vae encoder loaded, %.1f s\n", now_s() - t0);
}

static void vae_free(Vae *v){
    if (!v->loaded) return;
    vae_enc_free(v);
    if (v->has_pq) conv_free(&v->pq);
    free(v->bn_mean); free(v->bn_std);
    conv_free(&v->in); conv_free(&v->out); gnorm_free(&v->nout);
    for (int i = 0; i < 2; i++) vres_free(&v->mid[i]);
    gnorm_free(&v->att.gn); lin_free(&v->att.q); lin_free(&v->att.k); lin_free(&v->att.v); lin_free(&v->att.o);
    for (int b = 0; b < 4; b++) for (int r = 0; r < 3; r++) vres_free(&v->up[b][r]);
    for (int b = 0; b < 3; b++) conv_free(&v->upc[b]);
    memset(v, 0, sizeof *v);
}

/* y[H][W][cout] = conv(x[H][W][cin]), zero padding, k = 3 or 1; the taps in (kx, ky, channel) order, like the weights */
static void conv_fwd(const Conv *c, const float *x, int H, int W, float *y){
    int K = c->k * c->k * c->cin;
    QiMat m = { QI_F32, c->cout, K, c->w, NULL, 0 };
    if (c->k == 1) { qi_gemm(y, x, H * W, &m, c->b); return; }
    int R = (int)((48u << 20) / ((size_t)W * K));
    if (R < 1) R = 1;
    if (R > H) R = H;
    float *col = fmalloc((size_t)R * W * K);
    for (int y0 = 0; y0 < H; y0 += R) {
        int rows = R < H - y0 ? R : H - y0;
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < rows * W; p++) {
            int yy = y0 + p / W, xx = p % W;
            float *o = col + (size_t)p * K;
            for (int kx = 0; kx < 3; kx++)
                for (int ky = 0; ky < 3; ky++) {
                    int sy = yy + ky - 1, sx = xx + kx - 1;
                    if (sy < 0 || sy >= H || sx < 0 || sx >= W) memset(o, 0, (size_t)c->cin * 4);
                    else memcpy(o, x + ((size_t)sy * W + sx) * c->cin, (size_t)c->cin * 4);
                    o += c->cin;
                }
        }
        qi_gemm(y + (size_t)y0 * W * c->cout, col, rows * W, &m, c->b);
    }
    free(col);
}

/* GroupNorm over [HW][C] (the groups are runs of C / groups channels), optionally followed by SiLU. */
static void gnorm_fwd(float *y, const float *x, const GNorm *gn, int HW, int C, int groups, float eps, int act){
    int cg = C / groups;
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < groups; g++) {
        double s = 0, s2 = 0;
        for (int p = 0; p < HW; p++) {
            const float *r = x + (size_t)p * C + (size_t)g * cg;
            for (int i = 0; i < cg; i++) { s += r[i]; s2 += (double)r[i] * r[i]; }
        }
        double n = (double)HW * cg, mean = s / n, var = s2 / n - mean * mean;
        if (var < 0) var = 0;
        float inv = (float)(1.0 / sqrt(var + eps)), mf = (float)mean;
        for (int p = 0; p < HW; p++) {
            const float *r = x + (size_t)p * C + (size_t)g * cg; float *o = y + (size_t)p * C + (size_t)g * cg;
            for (int i = 0; i < cg; i++) {
                float t = (r[i] - mf) * inv * gn->g[g * cg + i] + gn->b[g * cg + i];
                o[i] = act ? silu(t) : t;
            }
        }
    }
}

/* One residual block: out = shortcut(x) + conv2(silu(norm2(conv1(silu(norm1(x)))))). out must not alias x. */
static void vres_fwd(const Vae *v, const VRes *r, const float *x, int H, int W, float *out, float *t1, float *t2){
    int HW = H * W;
    gnorm_fwd(t1, x, &r->n1, HW, r->cin, v->groups, v->eps, 1);
    conv_fwd(&r->c1, t1, H, W, t2);
    gnorm_fwd(t1, t2, &r->n2, HW, r->cout, v->groups, v->eps, 1);
    conv_fwd(&r->c2, t1, H, W, t2);
    if (r->has_sc) conv_fwd(&r->sc, x, H, W, t1);
    const float *s = r->has_sc ? t1 : x;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)HW * r->cout; i++) out[i] = s[i] + t2[i];
}

/* The mid block's attention: one head of the channel width over all pixels, with a residual connection. */
static void vattn_fwd(const Vae *v, const VAttn *a, float *x, int H, int W, float *t1, float *t2, float *t3, float *t4){
    int HW = H * W, C = v->ch[0];
    gnorm_fwd(t1, x, &a->gn, HW, C, v->groups, v->eps, 0);
    linear(t2, t1, HW, &a->q); linear(t3, t1, HW, &a->k); linear(t4, t1, HW, &a->v);
    /* queries in blocks: the score matrix is blocks x HW floats, not HW x HW */
    int blk = (int)((256u << 20) / ((size_t)HW * 4)); if (blk < 64) blk = 64; if (blk > HW) blk = HW;
    for (int q0 = 0; q0 < HW; q0 += blk) {
        int n = blk < HW - q0 ? blk : HW - q0;
        attention(t1 + (size_t)q0 * C, C, t2 + (size_t)q0 * C, C, n, t3, t4, C, HW, 1, 1, C, -1, NULL);
    }
    linear(t2, t1, HW, &a->o);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)HW * C; i++) x[i] += t2[i];
}

/* The encoder's moments mom[h][w][2 L] (the mean, then the log-variance, per pixel) -> the reference tokens tok[(h/2)(w/2)][4 L]:
 * the mean (the posterior's mode) split into 2x2 patches (channel = 4 c + 2 py + px, as flux2_unpatch undoes), then
 * batch-normalised with the VAE's running statistics. */
static void vae_tokens(const Vae *v, const float *mom, int h, int w, float *tok){
    const int L = v->latent_ch, gh = h / 2, gw = w / 2;
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < gh * gw; n++) {
        int r = n / gw, c = n % gw;
        for (int ch = 0; ch < 4 * L; ch++) {
            int c32 = ch / 4, py = (ch / 2) % 2, px = ch % 2;
            float z = mom[((size_t)(2 * r + py) * w + 2 * c + px) * 2 * L + c32];
            tok[(int64_t)n * 4 * L + ch] = (z - v->bn_mean[ch]) / v->bn_std[ch];
        }
    }
}

#ifdef COLI_VULKAN
#include "flux2_vae_vk.h"   /* the same decode on the device */
#endif

/* z[latent_ch][gh][gw] (the decoder's input, NCHW: unpacked, de-normalised and unpatchified) -> image. rgb_f, when not NULL, receives the pixels as [3][H][W] in
 * [-1, 1] before clamping (the reference's `decoded`); rgba, when not NULL, the bytes. H = 8 gh, W = 8 gw. */
static int vae_decode(const Vae *v, const float *z, int gh, int gw, uint8_t *rgba, float *rgb_f){
#ifdef COLI_VULKAN
    if (g_vk_ready && g_fc.planned && g_fc.on > 0 && getenv("FLUX2_VAE_CPU") == NULL &&
        fvv_decode((Vae *)v, z, gh, gw, rgba, rgb_f) == 0) return 0;
#endif
    int H = gh, W = gw;
    size_t big = 0;
    { int h = gh, w = gw; for (int b = 0; b < 4; b++) {
          int cm = v->ch[b] > (b ? v->ch[b - 1] : v->ch[0]) ? v->ch[b] : (b ? v->ch[b - 1] : v->ch[0]);
          size_t n = (size_t)h * w * cm; if (n > big) big = n; if (b < 3) { h *= 2; w *= 2; } } }
    size_t nin = (size_t)gh * gw * v->latent_ch; if (nin > big) big = nin;
    float *A = fmalloc(big), *Bf = fmalloc(big), *T1 = fmalloc(big), *T2 = fmalloc(big), *T3 = NULL, *T4 = NULL;
    size_t mid = (size_t)gh * gw * v->ch[0];
    T3 = fmalloc(mid); T4 = fmalloc(mid);
    /* NCHW -> NHWC with the pipeline's un-scaling: z / scaling + shift */
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < gh * gw; p++)
        for (int c = 0; c < v->latent_ch; c++) A[(size_t)p * v->latent_ch + c] = z[(size_t)c * gh * gw + p] / v->scaling + v->shift;
    if (v->has_pq) { conv_fwd(&v->pq, A, H, W, Bf); memcpy(A, Bf, (size_t)gh * gw * v->latent_ch * 4); }
    conv_fwd(&v->in, A, H, W, Bf);                       /* Bf: [H][W][ch0] */
    vres_fwd(v, &v->mid[0], Bf, H, W, A, T1, T2);
    vattn_fwd(v, &v->att, A, H, W, T1, T2, T3, T4);
    vres_fwd(v, &v->mid[1], A, H, W, Bf, T1, T2);
    float *cur = Bf, *oth = A;
    for (int b = 0; b < 4; b++) {
        for (int r = 0; r < 3; r++) {
            vres_fwd(v, &v->up[b][r], cur, H, W, oth, T1, T2);
            float *t = cur; cur = oth; oth = t;
        }
        if (b < 3) {                                      /* nearest-neighbour 2x, then a 3x3 convolution */
            int C = v->ch[b];
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < 2 * H; y++)
                for (int x = 0; x < 2 * W; x++)
                    memcpy(oth + ((size_t)y * 2 * W + x) * C, cur + ((size_t)(y / 2) * W + x / 2) * C, (size_t)C * 4);
            H *= 2; W *= 2;
            conv_fwd(&v->upc[b], oth, H, W, cur);
        }
    }
    gnorm_fwd(T1, cur, &v->nout, H * W, v->ch[3], v->groups, v->eps, 1);
    conv_fwd(&v->out, T1, H, W, oth);                    /* oth: [H][W][3] */
    if (rgb_f)
        for (int c = 0; c < 3; c++) for (int p = 0; p < H * W; p++) rgb_f[(size_t)c * H * W + p] = oth[(size_t)p * 3 + c];
    if (rgba)
        for (int p = 0; p < H * W; p++) {
            for (int c = 0; c < 3; c++) {
                float t = (oth[(size_t)p * 3 + c] + 1.f) * 127.5f;
                t = t < 0 ? 0 : t > 255 ? 255 : t;
                rgba[(size_t)p * 4 + c] = (uint8_t)(t + 0.5f);
            }
            rgba[(size_t)p * 4 + 3] = 255;
        }
    free(A); free(Bf); free(T1); free(T2); free(T3); free(T4);
    return 0;
}

/* ---- the VAE encoder and the reference pictures (editing) ---------------------------------------------- */

/* A 3x3 convolution with stride 2 and the diffusers encoder's padding (none on top and left, one zero row and column at the
 * bottom and right): y[H/2][W/2][cout] from x[H][W][cin], H and W even. Output (yy, xx) reads the input at (2 yy + ky,
 * 2 xx + kx), zero beyond the edge. Taps in the same (kx, ky, channel) order as conv_fwd's. */
static void conv_fwd_s2(const Conv *c, const float *x, int H, int W, float *y){
    int Ho = H / 2, Wo = W / 2, K = 9 * c->cin;
    QiMat m = { QI_F32, c->cout, K, c->w, NULL, 0 };
    int R = (int)((48u << 20) / ((size_t)Wo * K));
    if (R < 1) R = 1;
    if (R > Ho) R = Ho;
    float *col = fmalloc((size_t)R * Wo * K);
    for (int y0 = 0; y0 < Ho; y0 += R) {
        int rows = R < Ho - y0 ? R : Ho - y0;
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < rows * Wo; p++) {
            int yy = y0 + p / Wo, xx = p % Wo;
            float *o = col + (size_t)p * K;
            for (int kx = 0; kx < 3; kx++)
                for (int ky = 0; ky < 3; ky++) {
                    int sy = 2 * yy + ky, sx = 2 * xx + kx;
                    if (sy >= H || sx >= W) memset(o, 0, (size_t)c->cin * 4);
                    else memcpy(o, x + ((size_t)sy * W + sx) * c->cin, (size_t)c->cin * 4);
                    o += c->cin;
                }
        }
        qi_gemm(y + (size_t)y0 * Wo * c->cout, col, rows * Wo, &m, c->b);
    }
    free(col);
}

/* rgb[H][W][3] (NHWC, [-1, 1]; H and W multiples of 16) -> the reference tokens tok[(H/16)(W/16)][4 L]: the encoder's mean
 * (the posterior's mode), split into 2x2 patches (channel = 4 c + 2 py + px, as flux2_unpatch undoes), then batch-normalised
 * with the VAE's running statistics. 0, or -1 when the encoder is not loaded. */
static int vae_encode(const Vae *v, const float *rgb, int H, int W, float *tok){
    if (!v->eloaded || H % 16 || W % 16 || H < 16 || W < 16) return -1;
#ifdef COLI_VULKAN
    if (g_vk_ready && g_fc.planned && g_fc.on > 0 && getenv("FLUX2_VAE_CPU") == NULL && fve_encode((Vae *)v, rgb, H, W, tok) == 0) return 0;
#endif
    const int ce[4] = { v->ch[3], v->ch[2], v->ch[1], v->ch[0] };
    size_t big = 0;
    { int h = H, w = W; for (int b = 0; b < 4; b++) { size_t n = (size_t)h * w * ce[b]; if (n > big) big = n; h /= 2; w /= 2; } }
    { size_t n = (size_t)H * W * 3; if (n > big) big = n; }
    float *A = fmalloc(big), *Bf = fmalloc(big), *T1 = fmalloc(big), *T2 = fmalloc(big);
    size_t mid = (size_t)(H / 8) * (W / 8) * ce[3];
    float *T3 = fmalloc(mid), *T4 = fmalloc(mid);
    int h = H, w = W;
    conv_fwd(&v->ein, rgb, h, w, A);
    float *cur = A, *oth = Bf;
    for (int b = 0; b < 4; b++) {
        for (int r = 0; r < 2; r++) {
            vres_fwd(v, &v->edown[b][r], cur, h, w, oth, T1, T2);
            float *t = cur; cur = oth; oth = t;
        }
        if (b < 3) {
            conv_fwd_s2(&v->edc[b], cur, h, w, oth);
            h /= 2; w /= 2;
            float *t = cur; cur = oth; oth = t;
        }
    }
    vres_fwd(v, &v->emid[0], cur, h, w, oth, T1, T2);
    vattn_fwd(v, &v->eatt, oth, h, w, T1, T2, T3, T4);
    vres_fwd(v, &v->emid[1], oth, h, w, cur, T1, T2);
    gnorm_fwd(T1, cur, &v->enorm, h * w, ce[3], v->groups, v->eps, 1);
    conv_fwd(&v->eout, T1, h, w, oth);                         /* [h][w][2 L]: the mean, then the log-variance */
    const float *mom = oth;
    if (v->has_q) { conv_fwd(&v->equant, oth, h, w, cur); mom = cur; }
    vae_tokens(v, mom, h, w, tok);
    free(A); free(Bf); free(T1); free(T2); free(T3); free(T4);
    return 0;
}

/* Limits of a reference picture, as the pipeline's check_image_input has them. */
#define FLUX2_REF_MIN_SIDE 64
#define FLUX2_REF_MAX_ASPECT 8
#define FLUX2_REF_AREA 1048576        /* the pipeline's: a larger picture is shrunk to this many pixels */

/* The size a reference picture is worked at: shrunk (never enlarged) to at most `area` pixels with its sides truncated, then
 * each side cut down to a multiple of 16 around the centre. 0, or -1 with msg when the picture is not one the pipeline takes. */
static int ref_dims(int sw, int sh, double area, int *rw, int *rh, int *fw, int *fh, char *msg, size_t msgn){
    if (sw < FLUX2_REF_MIN_SIDE || sh < FLUX2_REF_MIN_SIDE) {
        snprintf(msg, msgn, "a reference picture is %dx%d: both sides must be at least %d pixels", sw, sh, FLUX2_REF_MIN_SIDE);
        return -1;
    }
    if ((double)(sw > sh ? sw : sh) / (sw > sh ? sh : sw) > FLUX2_REF_MAX_ASPECT) {
        snprintf(msg, msgn, "a reference picture is %dx%d: the longer side is more than %d times the shorter", sw, sh, FLUX2_REF_MAX_ASPECT);
        return -1;
    }
    int w = sw, h = sh;
    if ((double)sw * sh > area) { double s = sqrt(area / ((double)sw * sh)); w = (int)(sw * s); h = (int)(sh * s); }
    *rw = w; *rh = h; *fw = w / 16 * 16; *fh = h / 16 * 16;
    if (*fw < 16 || *fh < 16) { snprintf(msg, msgn, "a reference picture of %dx%d is too small once resized", sw, sh); return -1; }
    return 0;
}

/* One reference picture as the encoder takes it: rgba[sh][sw][4] -> rgb[fh][fw][3] in [-1, 1] (a transparent picture loses its
 * alpha as PIL's convert("RGB") does). The caller frees *rgb. 0, or -1 with msg. */
static int ref_prepare(const uint8_t *rgba, int sw, int sh, double area, float **rgb, int *fw, int *fh, char *msg, size_t msgn){
    int rw, rh;
    if (ref_dims(sw, sh, area, &rw, &rh, fw, fh, msg, msgn)) return -1;
    const uint8_t *px = rgba; uint8_t *small = NULL;
    if (rw != sw || rh != sh) {
        small = xmalloc((size_t)rw * rh * 4);
        if (qir_resize_rgba(rgba, sw, sh, small, rw, rh)) { free(small); snprintf(msg, msgn, "out of memory resizing a reference picture"); return -1; }
        px = small;
    }
    int left = (rw - *fw) / 2, top = (rh - *fh) / 2;
    float *o = fmalloc((size_t)*fw * *fh * 3);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < *fh; y++)
        for (int x = 0; x < *fw; x++) {
            const uint8_t *s = px + ((size_t)(y + top) * rw + x + left) * 4;
            float *d = o + ((size_t)y * *fw + x) * 3;
            for (int c = 0; c < 3; c++) d[c] = s[c] / 127.5f - 1.f;
        }
    free(small);
    *rgb = o;
    return 0;
}

/* ---- the latent layout, the schedule and the sampler ------------------------------------------------ */

/* The model's latent is (C = 4 x VAE channels) maps of (H/16 x W/16) cells, flattened row-major into one token per cell. */
static void flux2_img_ids(int gh, int gw, int64_t *ids, int t){
    for (int r = 0; r < gh; r++) for (int c = 0; c < gw; c++) {
        int64_t *p = ids + ((int64_t)r * gw + c) * 4;
        p[0] = t; p[1] = r; p[2] = c; p[3] = 0;
    }
}
/* tokens[Ni][C] (the sampler's x, after the loop) -> the VAE decoder's input z[C/4][2 gh][2 gw] (NCHW): undo the
 * batch-norm normalisation per channel (x * std + mean), then split each cell's C channels into (C/4) x 2 x 2. */
static void flux2_unpatch(const Vae *v, const float *tok, int gh, int gw, float *z){
    int C = 4 * v->latent_ch, W2 = 2 * gw, plane = 4 * gh * gw;
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < gh * gw; n++) {
        int r = n / gw, c = n % gw;
        for (int ch = 0; ch < C; ch++) {
            float val = tok[(int64_t)n * C + ch] * v->bn_std[ch] + v->bn_mean[ch];
            int c32 = ch / 4, py = (ch / 2) % 2, px = ch % 2;
            z[(int64_t)c32 * plane + (int64_t)(2 * r + py) * W2 + 2 * c + px] = val;
        }
    }
}

/* The schedule: FlowMatchEulerDiscreteScheduler with dynamic exponential shifting. sigma[steps + 1] ends in 0; the
 * transformer's timestep is sigma x 1000. mu comes from the image token count (the pipeline's empirical fit). */
typedef struct { int steps; double mu; float sigma[257]; } Sched;
static double flux2_mu(int image_seq_len, int num_steps){
    const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
    if (image_seq_len > 4300) return a2 * image_seq_len + b2;
    double m200 = a2 * image_seq_len + b2, m10 = a1 * image_seq_len + b1;
    double a = (m200 - m10) / 190.0, b = m200 - 200.0 * a;
    return a * num_steps + b;
}
static void sched_make(Sched *s, int image_seq_len, int steps){
    s->steps = steps; s->mu = flux2_mu(image_seq_len, steps);
    for (int i = 0; i < steps; i++) {
        double t = steps == 1 ? 1.0 : 1.0 - (1.0 - 1.0 / steps) * i / (steps - 1);     /* linspace(1, 1/steps, steps) */
        s->sigma[i] = (float)(exp(s->mu) / (exp(s->mu) + (1.0 / t - 1.0)));
    }
    s->sigma[steps] = 0.f;
}

/* the oracle's per-step check (a plain function: the engine is built with compilers that have no nested ones) */
typedef struct { shards *R; int rc; int Ni, C; double lim; const char *pre; } StepCk;   /* pre: the dump's name stem, NULL for "latent_step" */
static int step_check(int i, const float *xs, void *ud);

/* Euler sampling from the noise in x[Ni][C]: x += (sigma_next - sigma) * v. ref[Nr][C] and ref_ids[Nr][4] are the
 * reference pictures' tokens (Nr = 0 for text to picture); they ride along in every step and only the first Ni rows
 * of the prediction are used. txt_ids[Nt][4] and img_ids[Ni][4]. after(i, x) runs after step i and stops the loop by returning
 * non-zero (a cancelled request); it may be NULL. Returns 1 when it stopped the loop. */
static int flux2_denoise(Dit *d, const float *txt, int Nt, const int64_t *txt_ids, float *x, int Ni,
                          const int64_t *img_ids, const float *ref, int Nr, const int64_t *ref_ids, const Sched *s,
                          int (*after)(int step, const float *x, void *ud), void *ud){
    const int C = d->in_ch, N = Nt + Ni + Nr;
    int64_t *ids = xmalloc(sizeof(int64_t) * (size_t)N * 4);
    memcpy(ids, txt_ids, sizeof(int64_t) * (size_t)Nt * 4);
    memcpy(ids + (int64_t)Nt * 4, img_ids, sizeof(int64_t) * (size_t)Ni * 4);
    if (Nr) memcpy(ids + (int64_t)(Nt + Ni) * 4, ref_ids, sizeof(int64_t) * (size_t)Nr * 4);
    float *in = fmalloc((size_t)(Ni + Nr) * C), *pred = fmalloc((size_t)Ni * C);
    int stopped = 0;
    for (int i = 0; i < s->steps; i++) {
        memcpy(in, x, (size_t)Ni * C * 4);
        if (Nr) memcpy(in + (int64_t)Ni * C, ref, (size_t)Nr * C * 4);
        dit_forward_rows(d, txt, Nt, in, Ni + Nr, Ni, ids, s->sigma[i] * 1000.f, pred, NULL);
        float dt = s->sigma[i + 1] - s->sigma[i];
        #pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < (int64_t)Ni * C; j++) x[j] += dt * pred[j];
        if (after && after(i, x, ud)) { stopped = 1; break; }
    }
    free(ids); free(in); free(pred);
    return stopped;
}

/* Editing: up to this many reference pictures, and at most this many image tokens (the picture's own and the references')
 * in a request: every step runs all of them through attention with each other. */
#define FLUX2_MAX_PICS 4
#define FLUX2_MAX_ROWS 16384
typedef struct { const uint8_t *rgba; int w, h; } FxPic;

/* The reference pictures of an edit as the transformer takes them: tokens rtok[Nr][C] (C = 4 x the VAE's latent channels) and
 * their ids rids[Nr][4], (t, row, column, 0) with t = 10, 20, ... one per picture, as the pipeline numbers them. own_rows is the
 * number of tokens of the picture being made, which with the references must stay within FLUX2_MAX_ROWS. 0, or 1 with msg;
 * the caller frees *rtok and *rids. */
static int ref_build(Vae *vae, const char *model, const FxPic *pics, int npics, double ref_area, int C, int own_rows,
                     float **rtok, int64_t **rids, int *nr, char *msg, size_t msgn){
    *rtok = NULL; *rids = NULL; *nr = 0;
    vae_load(vae, model);
    if (4 * vae->latent_ch != C) {
        snprintf(msg, msgn, "the VAE's %d-channel latent does not fit the transformer's %d-channel tokens", 4 * vae->latent_ch, C);
        return 1;
    }
    int fw[FLUX2_MAX_PICS], fh[FLUX2_MAX_PICS], rw, rh, rows = 0;
    for (int k = 0; k < npics; k++) {
        char why[300];
        if (ref_dims(pics[k].w, pics[k].h, ref_area, &rw, &rh, &fw[k], &fh[k], why, sizeof why)) {
            snprintf(msg, msgn, "picture %d: %s", k + 1, why);
            return 1;
        }
        rows += (fw[k] / 16) * (fh[k] / 16);
    }
    if (own_rows + rows > FLUX2_MAX_ROWS) {
        snprintf(msg, msgn, "the picture and its references make %d image tokens, the limit is %d: send fewer pictures, a lower "
                 "ref_resolution or a smaller size", own_rows + rows, FLUX2_MAX_ROWS);
        return 1;
    }
    vae_enc_load(vae, model);
    float *tok = fmalloc((size_t)rows * C); int64_t *ids = xmalloc(sizeof(int64_t) * (size_t)rows * 4);
    for (int k = 0, off = 0; k < npics; k++) {
        float *rgb = NULL;
        msg[0] = 0;
        if (ref_prepare(pics[k].rgba, pics[k].w, pics[k].h, ref_area, &rgb, &rw, &rh, msg, msgn) ||
            vae_encode(vae, rgb, rh, rw, tok + (size_t)off * C)) {
            if (!msg[0]) snprintf(msg, msgn, "VAE encode failed for picture %d", k + 1);
            free(rgb); free(tok); free(ids);
            return 1;
        }
        free(rgb);
        fprintf(stderr, "[flux2] picture %d: %dx%d -> %dx%d, %d reference tokens\n", k + 1, pics[k].w, pics[k].h, rw, rh, (rw / 16) * (rh / 16));
        flux2_img_ids(rh / 16, rw / 16, ids + (int64_t)off * 4, 10 * (k + 1));
        off += (rw / 16) * (rh / 16);
    }
    *rtok = tok; *rids = ids; *nr = rows;
    return 0;
}

/* ---- RNG: splitmix64 + Box-Muller -------------------------------------------- */

static uint64_t g_rng;
static uint64_t rng_next(void){
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static void randn(float *x, size_t n, uint64_t seed){
    g_rng = seed * 0x2545F4914F6CDD1Dull + 1;
    for (size_t i = 0; i < n; i += 2) {
        double u1 = ((rng_next() >> 11) + 1.0) / 9007199254740993.0, u2 = (rng_next() >> 11) / 9007199254740992.0;
        double r = sqrt(-2.0 * log(u1)), a = 6.283185307179586 * u2;
        x[i] = (float)(r * cos(a));
        if (i + 1 < n) x[i + 1] = (float)(r * sin(a));
    }
}

/* ---- PNG (stored deflate blocks: valid, uncompressed, no zlib) ---------------- */

static uint32_t crc_tab[256];
static void crc_init(void){
    for (uint32_t n = 0; n < 256; n++) {
        uint32_t c = n;
        for (int k = 0; k < 8; k++) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
        crc_tab[n] = c;
    }
}
static uint32_t crc_upd(uint32_t c, const uint8_t *b, size_t n){
    for (size_t i = 0; i < n; i++) c = crc_tab[(c ^ b[i]) & 0xff] ^ (c >> 8);
    return c;
}
static void be32(uint8_t *p, uint32_t v){ p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }
static void png_chunk(FILE *f, const char *type, const uint8_t *data, uint32_t n){
    uint8_t h[8]; be32(h, n); memcpy(h + 4, type, 4);
    fwrite(h, 1, 8, f);
    if (n) fwrite(data, 1, n, f);
    uint32_t c = crc_upd(0xffffffffu, (const uint8_t *)type, 4);
    c = crc_upd(c, data, n) ^ 0xffffffffu;
    uint8_t t[4]; be32(t, c); fwrite(t, 1, 4, f);
}
static int write_png(const char *path, const uint8_t *rgba, int w, int h){
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    crc_init();
    static const uint8_t sig[8] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' };
    fwrite(sig, 1, 8, f);
    uint8_t ih[13]; be32(ih, w); be32(ih + 4, h); ih[8] = 8; ih[9] = 6; ih[10] = ih[11] = ih[12] = 0;
    png_chunk(f, "IHDR", ih, 13);
    size_t raw_n = (size_t)h * (1 + (size_t)w * 4);
    uint8_t *raw = xmalloc(raw_n);
    for (int y = 0; y < h; y++) { raw[(size_t)y * (1 + w * 4)] = 0; memcpy(raw + (size_t)y * (1 + w * 4) + 1, rgba + (size_t)y * w * 4, (size_t)w * 4); }
    size_t blocks = (raw_n + 65534) / 65535;
    size_t z_n = 2 + raw_n + blocks * 5 + 4;
    uint8_t *z = xmalloc(z_n), *o = z;
    *o++ = 0x78; *o++ = 0x01;
    uint32_t a = 1, b = 0;
    for (size_t off = 0; off < raw_n; off += 65535) {
        size_t n = raw_n - off < 65535 ? raw_n - off : 65535;
        *o++ = off + n == raw_n ? 1 : 0;
        *o++ = n & 0xff; *o++ = n >> 8; *o++ = ~n & 0xff; *o++ = (~n >> 8) & 0xff;
        memcpy(o, raw + off, n); o += n;
    }
    for (size_t i = 0; i < raw_n; i++) { a = (a + raw[i]) % 65521; b = (b + a) % 65521; }
    be32(o, (b << 16) | a); o += 4;
    png_chunk(f, "IDAT", z, (uint32_t)(o - z));
    png_chunk(f, "IEND", NULL, 0);
    free(raw); free(z);
    return fclose(f);
}


/* ---- the pipeline: prompt, noise, loop, decode ----------------------------------------------------- */

static void dit_free(Dit *d){
    if (!d->loaded) return;
    lin_free(&d->xe); lin_free(&d->ce); lin_free(&d->t1); lin_free(&d->t2); lin_free(&d->mi); lin_free(&d->mt);
    lin_free(&d->ms); lin_free(&d->no); lin_free(&d->po);
    for (int l = 0; l < d->nd; l++) {
        DBlock *B = &d->D[l];
        lin_free(&B->q); lin_free(&B->k); lin_free(&B->v); lin_free(&B->o); lin_free(&B->aq); lin_free(&B->ak);
        lin_free(&B->av); lin_free(&B->ao); lin_free(&B->fi); lin_free(&B->fo); lin_free(&B->cfi); lin_free(&B->cfo);
        lin_free(&B->fg); lin_free(&B->fu); lin_free(&B->cfg); lin_free(&B->cfu);
        free(B->nq); free(B->nk); free(B->naq); free(B->nak);
    }
    for (int l = 0; l < d->ns; l++) {
        SBlock *S = &d->Sg[l];
        lin_free(&S->q); lin_free(&S->k); lin_free(&S->v); lin_free(&S->g); lin_free(&S->u); lin_free(&S->oa); lin_free(&S->om);
    }
    for (int l = 0; l < d->ns; l++) { lin_free(&d->Sg[l].qkvm); lin_free(&d->Sg[l].out); free(d->Sg[l].nq); free(d->Sg[l].nk); }
    free(d->D); free(d->Sg);
    d->D = NULL; d->Sg = NULL; d->loaded = 0;
}

/* Sizes: each side a multiple of 16 (the VAE's 8 times the 2x2 latent patch), 256 to 2048. */
#define FLUX2_MIN_SIDE 256
#define FLUX2_MAX_SIDE 2048
static int check_size(int w, int h, int steps, char *msg, size_t n){
    if (w % 16 || h % 16 || w < FLUX2_MIN_SIDE || h < FLUX2_MIN_SIDE || w > FLUX2_MAX_SIDE || h > FLUX2_MAX_SIDE) {
        snprintf(msg, n, "size must be a multiple of 16, from %d to %d on each side (got %dx%d)", FLUX2_MIN_SIDE, FLUX2_MAX_SIDE, w, h);
        return 1;
    }
    if (steps < 1 || steps > 200) { snprintf(msg, n, "steps must be from 1 to 200 (got %d)", steps); return 1; }
    return 0;
}

static int g_te_resident;   /* COLI_IMG_TE=resident: the text encoder stays loaded (and on the card) between prompts */

/* ---- serve ------------------------------------------------------------------- */

/* Our own line reader on fd 0: stdio's buffer would hide a CANCEL that arrived
 * together with the GEN from coli_serve_stdin_ready(). */
/* The buffer grows up to QI_MAX_LINE: room for the pictures of an edit, base64 inside the GEN line
 * (QI_MAX_EDIT_SRC pictures of up to 2048x2048 RGBA, the gateway's own limit, is about 90 MB). A longer
 * line is read through to its newline and discarded, and read_line hands back
 * "TOOLONG <id>" with the id found at its start, so the client that sent it
 * gets an ERROR instead of waiting forever for an answer to a request the
 * engine never saw. */
#define QI_MAX_LINE ((size_t)96 << 20)
static char *g_in; static size_t g_in_n, g_in_cap;
static int g_skipping; static char g_skip_id[128];

static void note_line_id(const char *buf, size_t n){
    snprintf(g_skip_id, sizeof g_skip_id, "?");
    const char *k = NULL;                /* memmem is not in the Windows CRT */
    for (size_t i = 0; i + 6 <= (n < 4096 ? n : 4096); i++)
        if (!memcmp(buf + i, "\"id\":\"", 6)) { k = buf + i; break; }
    if (!k) return;
    k += 6;
    size_t i = 0;
    while (i + 1 < sizeof g_skip_id && k + i < buf + n && k[i] != '"' && k[i] != '\\' && (unsigned char)k[i] >= 0x20) {
        g_skip_id[i] = k[i]; i++;
    }
    g_skip_id[i] = 0;
}

static char *read_line(int block){
    for (;;) {
        char *nl = g_in_n ? memchr(g_in, '\n', g_in_n) : NULL;
        if (nl) {
            size_t len = (size_t)(nl - g_in);
            char *line;
            if (g_skipping) {                 /* the tail of an overlong line */
                g_skipping = 0;
                line = xmalloc(sizeof g_skip_id + 16);
                snprintf(line, sizeof g_skip_id + 16, "TOOLONG %s", g_skip_id);
            } else {
                line = xmalloc(len + 1);
                memcpy(line, g_in, len); line[len] = 0;
            }
            memmove(g_in, nl + 1, g_in_n - len - 1); g_in_n -= len + 1;
            return line;
        }
        if (g_in_n == QI_MAX_LINE) {
            if (!g_skipping) { note_line_id(g_in, g_in_n); g_skipping = 1; }
            g_in_n = 0;
        }
        if (!block && !coli_serve_stdin_ready()) return NULL;
        if (g_in_n == g_in_cap) {
            size_t cap = g_in_cap ? g_in_cap * 2 : (size_t)1 << 16;
            if (cap > QI_MAX_LINE) cap = QI_MAX_LINE;
            char *grown = realloc(g_in, cap);
            if (!grown) { fprintf(stderr, "[flux2] out of memory reading stdin\n"); exit(1); }
            g_in = grown; g_in_cap = cap;
        }
        ssize_t r = read(0, g_in + g_in_n, g_in_cap - g_in_n);
        if (r <= 0) return NULL;
        g_in_n += (size_t)r;
    }
}

static void send_error(const char *id, const char *m);
static int g_cancel_pending;
static char g_cancel_id[128];
/* Lines that arrive while an image is being made and are not a CANCEL for it
 * (a GEN from a client that gave up waiting, say) are kept for serve_loop,
 * never dropped: a dropped GEN is a client waiting forever for its answer. */
static char *g_later[64]; static int g_later_n;
static int serve_cancelled(const char *id){
    char *line;
    while ((line = read_line(0))) {
        if (strncmp(line, "CANCEL ", 7)) {
            if (g_later_n < (int)(sizeof g_later / sizeof g_later[0])) { g_later[g_later_n++] = line; continue; }
            if (!strncmp(line, "GEN ", 4)) {        /* the queue is full: answer rather than drop */
                char *arena = NULL; jval *j = json_parse(line + 4, &arena);
                jval *v = j ? json_get(j, "id") : NULL;
                send_error(v && v->t == J_STR ? v->str : "?", "engine busy");
                if (j) json_free(j);
                free(arena);
            }
            free(line);
            continue;
        }
        {
            char *arena = NULL; jval *j = json_parse(line + 7, &arena);
            jval *v = j ? json_get(j, "id") : NULL;
            if (v && v->t == J_STR) { snprintf(g_cancel_id, sizeof g_cancel_id, "%s", v->str); g_cancel_pending = 1; }
            if (j) json_free(j);
            free(arena);
        }
        free(line);
    }
    return g_cancel_pending && !strcmp(g_cancel_id, id);
}

static void json_escape_out(const char *s){
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
}
static void send_error(const char *id, const char *m){
    printf("ERROR {\"id\":\""); json_escape_out(id); printf("\",\"message\":\""); json_escape_out(m); printf("\"}\n");
    fflush(stdout);
}

static void send_image(const char *id, int w, int h, uint64_t seed, int steps, const double tm[3], const uint8_t *rgba){
    printf("IMAGE {\"id\":\""); json_escape_out(id);
    printf("\",\"width\":%d,\"height\":%d,\"channels\":4,\"bytes\":%lld,\"seed\":%llu,\"steps\":%d,"
           "\"timings\":{\"encode\":%.2f,\"denoise\":%.2f,\"decode\":%.2f}}\n",
           w, h, (long long)w * h * 4, (unsigned long long)seed, steps, tm[0], tm[1], tm[2]);
    fwrite(rgba, 1, (size_t)w * h * 4, stdout);
    putchar('\n');
    fflush(stdout);
}


typedef struct { const char *id; int (*cancelled)(const char *id); int preview; } Progress;

static void emit_progress(const Progress *pg, const char *stage, int step, int steps, double t0){
    if (!pg || !pg->id) return;
    printf("PROGRESS {\"id\":\""); json_escape_out(pg->id);
    printf("\",\"stage\":\"%s\",\"step\":%d,\"steps\":%d,\"elapsed\":%.2f}\n", stage, step, steps, now_s() - t0);
    fflush(stdout);
}

/* The last prompt's embeddings (512 x 3 x hidden floats), kept while the text encoder is resident: a new seed or size for the
 * same prompt skips the encoder. */
static struct { char *prompt; float *emb; } g_emb_cache;

typedef struct { const Progress *pg; int steps; double t0, tprev; } StepLog;
/* after each step: the log line, the PROGRESS frame, and a CANCEL that arrived meanwhile stops the loop (non-zero) */
static int step_log(int i, const float *x, void *ud){
    StepLog *s = (StepLog *)ud;
    (void)x;
    double now = now_s();
    fprintf(stderr, "[flux2] step %d/%d  %.2f s\n", i + 1, s->steps, now - s->tprev);
    s->tprev = now;
    emit_progress(s->pg, "denoise", i + 1, s->steps, s->t0);
    return s->pg && s->pg->cancelled && s->pg->cancelled(s->pg->id);
}

/* The loop of a request from the prompt's embeddings: the noise (from seed, or `noise`: C x Ni values in the pipeline's layout,
 * [channel][cell]), the image, text and reference position ids, the schedule for the picture's own token count, and the Euler
 * steps with the reference tokens riding along. *out receives the packed latent x[Ni][C] (the caller frees it). Returns 1 when a
 * CANCEL stopped it (nothing in *out), else 0. */
static int flux2_sample(Dit *dit, const float *emb, int gh, int gw, int steps, uint64_t seed, const float *noise,
                        const float *rtok, const int64_t *rids, int Nr, const Progress *pg, double t0, float **out){
    const int Ni = gh * gw, C = dit->in_ch, Nt = TE_SEQ;
    float *x = fmalloc((size_t)Ni * C);
    float *lat = (float *)noise, *own = NULL;
    if (!lat) { own = lat = fmalloc((size_t)Ni * C); randn(lat, (size_t)Ni * C, seed); }
    for (int n = 0; n < Ni; n++) for (int c = 0; c < C; c++) x[(int64_t)n * C + c] = lat[(int64_t)c * Ni + n];
    free(own);
    int64_t *tids = xmalloc(sizeof(int64_t) * (size_t)Nt * 4), *iids = xmalloc(sizeof(int64_t) * (size_t)Ni * 4);
    for (int i = 0; i < Nt; i++) { tids[i * 4] = tids[i * 4 + 1] = tids[i * 4 + 2] = 0; tids[i * 4 + 3] = i; }
    flux2_img_ids(gh, gw, iids, 0);
    Sched sc; sched_make(&sc, Ni, steps);
    StepLog sl = { pg, steps, t0, now_s() };
    emit_progress(pg, "denoise", 0, steps, t0);
    int stopped = flux2_denoise(dit, emb, Nt, tids, x, Ni, iids, rtok, Nr, rids, &sc, step_log, &sl);
    free(tids); free(iids);
    if (stopped) { free(x); return 1; }
    *out = x;
    return 0;
}

/* Text to picture, or with pictures (npics > 0) an edit: the prompt through the encoder (then freed unless it is resident, so
 * the transformer has the memory), the pictures through the VAE encoder into reference tokens that ride along in every step,
 * noise from the seed, the loop, the decode. rgba[width x height x 4]; tm = encode, denoise, decode seconds. 0, or 1 with msg
 * (a cancelled request says so). pics[npics] are RGBA at their own size, ref_area is the most pixels one is worked at.
 * pg: progress frames and cancellation, or NULL. */
static int flux2_generate(Te *te, Dit *dit, Vae *vae, const char *model, const char *prompt, int width, int height,
                          int steps, uint64_t seed, const FxPic *pics, int npics, double ref_area,
                          uint8_t *rgba, double tm[3], const Progress *pg, char *msg, size_t msgn){
    if (check_size(width, height, steps, msg, msgn)) return 1;
    if (npics < 0 || npics > FLUX2_MAX_PICS) { snprintf(msg, msgn, "1 to %d pictures (got %d)", FLUX2_MAX_PICS, npics); return 1; }
    double t0 = now_s();
    emit_progress(pg, "encode", 0, steps, t0);
    float *emb = NULL;
    int own_emb = 1;
    if (g_te_resident && g_emb_cache.prompt && g_emb_cache.emb && !strcmp(g_emb_cache.prompt, prompt)) {
        emb = g_emb_cache.emb; own_emb = 0;
    } else {
        int n_real; int *ids = te_encode_prompt(te, prompt, &n_real);
        te_load(te, model);
        emb = te_forward(te, ids, n_real);
        free(ids);
        if (!g_te_resident) te_unload(te);
        else {
            free(g_emb_cache.prompt); free(g_emb_cache.emb);
            g_emb_cache.prompt = strdup(prompt); g_emb_cache.emb = emb; own_emb = 0;
        }
    }
    tm[0] = now_s() - t0;

    double t1 = now_s();
    dit_load(dit, model);
    const int gh = height / 16, gw = width / 16, Ni = gh * gw, C = dit->in_ch;
    if (dit->joint != TE_TAPS * te->hidden) {
        snprintf(msg, msgn, "the transformer wants %d-wide text rows, the encoder makes %d", dit->joint, TE_TAPS * te->hidden);
        if (own_emb) free(emb);
        return 1;
    }
    /* the reference pictures: tokens and ids */
    float *rtok = NULL; int64_t *rids = NULL; int Nr = 0;
    double tr = now_s();
    msg[0] = 0;
    if (npics) {
#ifdef COLI_VULKAN
        if (g_vk_ready && !g_fc.planned) fc_plan(dit);     /* the encoder runs on the card when the chain does: decide that first */
#endif
        if (ref_build(vae, model, pics, npics, ref_area, C, Ni, &rtok, &rids, &Nr, msg, msgn)) {
            if (own_emb) free(emb);
            return 1;
        }
        double spent = now_s() - tr;
        tm[0] += spent; t1 += spent;       /* the pictures count as encoding, not as denoising */
    }
    float *x = NULL;
    int stopped = flux2_sample(dit, emb, gh, gw, steps, seed, NULL, rtok, rids, Nr, pg, t0, &x);
    if (own_emb) free(emb);
    free(rtok); free(rids);
    tm[1] = now_s() - t1;
    if (stopped) { snprintf(msg, msgn, "cancelled"); return 1; }

    double t2 = now_s();
    emit_progress(pg, "decode", steps, steps, t0);
    vae_load(vae, model);
    float *z = fmalloc((size_t)vae->latent_ch * 4 * Ni);
    flux2_unpatch(vae, x, gh, gw, z);
    int rc = vae_decode(vae, z, 2 * gh, 2 * gw, rgba, NULL);
    free(z); free(x);
    tm[2] = now_s() - t2;
    if (rc) { snprintf(msg, msgn, "VAE decode failed"); return 1; }
    return 0;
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

static int step_check(int i, const float *xs, void *ud){
    StepCk *k = (StepCk *)ud; char nm[48]; int64_t nn = 0;
    snprintf(nm, sizeof nm, "%s%d", k->pre ? k->pre : "latent_step", i);
    float *want = ref_tensor(k->R, nm, &nn);
    if (!want || nn != (int64_t)k->Ni * k->C) { fprintf(stderr, "[oracle] %s: missing or the wrong size\n", nm); k->rc = 1; free(want); return 0; }
    double r = cmp(nm, xs, want, (size_t)nn);
    if (!(r < k->lim)) { fprintf(stderr, "[oracle] %s: rel %.3e is over %.1e\n", nm, r, k->lim); k->rc = 1; }
    free(want);
    return 0;
}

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

    /* 4. the schedule, the loop from the reference's noise, and the VAE decode */
    static Vae vae;
    vae_config(&vae, model);
    {
        int64_t nl = 0, nti = 0, nii = 0, nsg = 0, nmu = 0;
        st_tensor *lt = st_find(&R, "init_latent");
        float *lat0 = ref_tensor(&R, "init_latent", &nl), *tid = ref_tensor(&R, "text_ids", &nti);
        float *iid = ref_tensor(&R, "img_ids", &nii), *sgr = ref_tensor(&R, "sigmas", &nsg), *mur = ref_tensor(&R, "mu", &nmu);
        if (!lat0 || !lt || lt->rank != 4 || !tid || !iid || !sgr || !mur || nsg < 2) { fprintf(stderr, "[oracle] bad dump for the loop\n"); return 1; }
        int C = (int)lt->shape[1], gh = (int)lt->shape[2], gw = (int)lt->shape[3], Nt = TE_SEQ, Ni = gh * gw;
        int steps = (int)nsg - 1;
        Sched sc; sched_make(&sc, Ni, steps);
        double smax = 0; for (int i = 0; i <= steps; i++) smax = fmax(smax, fabs((double)sc.sigma[i] - sgr[i]));
        fprintf(stderr, "[oracle] %-26s %d steps, max|sigma err| %.2e, mu %.7f vs %.7f\n", "schedule", steps, smax, sc.mu, (double)mur[0]);
        if (!(smax < 1e-6) || !(fabs(sc.mu - mur[0]) < 1e-6)) { fprintf(stderr, "[oracle] schedule: DIFFERENT\n"); rc = 1; }
        float *x = fmalloc((size_t)Ni * C);
        for (int n = 0; n < Ni; n++) for (int c = 0; c < C; c++) x[(int64_t)n * C + c] = lat0[(int64_t)c * Ni + n];
        int64_t *tids = xmalloc(sizeof(int64_t) * (size_t)Nt * 4), *iids = xmalloc(sizeof(int64_t) * (size_t)Ni * 4), *mine = xmalloc(sizeof(int64_t) * (size_t)Ni * 4);
        for (int i = 0; i < Nt * 4; i++) tids[i] = (int64_t)tid[i];
        for (int i = 0; i < Ni * 4; i++) iids[i] = (int64_t)iid[i];
        flux2_img_ids(gh, gw, mine, 0);
        int ids_same = 1; for (int i = 0; i < Ni * 4; i++) ids_same &= mine[i] == iids[i];
        fprintf(stderr, "[oracle] %-26s %s\n", "image position ids", ids_same ? "identical to the reference" : "DIFFERENT");
        if (!ids_same) rc = 1;
        StepCk ck = { &R, 0, Ni, C, oracle_limit(2e-5, 2e-5, 0.15) };
        t0 = now_s();
        flux2_denoise(&dit, emb_ref, Nt, tids, x, Ni, mine, NULL, 0, NULL, &sc, step_check, &ck);
        fprintf(stderr, "[oracle] loop of %d steps %.1f s\n", steps, now_s() - t0);
        if (ck.rc) rc = 1;
        /* the engine's own sampler, what a request runs (flux2_sample): same noise, ids and schedule, whole loop */
        {
            float *xs = NULL; char nm[48]; int64_t nn = 0;
            snprintf(nm, sizeof nm, "latent_step%d", steps - 1);
            float *fin = ref_tensor(&R, nm, &nn);
            if (flux2_sample(&dit, emb_ref, gh, gw, steps, 0, lat0, NULL, NULL, 0, NULL, 0, &xs) || !fin || nn != (int64_t)Ni * C) rc = 1;
            else {
                double r = cmp("engine sampler (text)", xs, fin, (size_t)nn), lim2 = oracle_limit(2e-5, 2e-5, 0.15);
                if (!(r < lim2)) { fprintf(stderr, "[oracle] engine sampler: rel %.3e is over %.1e\n", r, lim2); rc = 1; }
            }
            free(xs); free(fin);
        }

        /* the decoder: the reference's own input first (the VAE alone), then ours from the loop's result */
        vae_load(&vae, model);
        int gh2 = 2 * gh, gw2 = 2 * gw;
        int64_t nz = 0, nd = 0;
        float *zr = ref_tensor(&R, "decoder_in", &nz), *dr = ref_tensor(&R, "decoded", &nd);
        if (!zr || !dr || nz != (int64_t)vae.latent_ch * gh2 * gw2 || nd != 3LL * 8 * gh2 * 8 * gw2) { fprintf(stderr, "[oracle] bad decoder_in/decoded in the dump\n"); return 1; }
        float *img = fmalloc((size_t)3 * 8 * gh2 * 8 * gw2);
        t0 = now_s();
        vae_decode(&vae, zr, gh2, gw2, NULL, img);
        fprintf(stderr, "[oracle] VAE decode %.1f s\n", now_s() - t0);
        double vlim = oracle_limit(1e-4, 1e-4, 1e-2);
        double rv = cmp("vae decode (ref latent)", img, dr, (size_t)nd);
        if (!(rv < vlim)) { fprintf(stderr, "[oracle] vae decode: rel %.3e is over %.1e\n", rv, vlim); rc = 1; }
        float *z = fmalloc((size_t)vae.latent_ch * gh2 * gw2);
        flux2_unpatch(&vae, x, gh, gw, z);
        double rz = cmp("unpatch (our latent)", z, zr, (size_t)nz);
        double zlim = oracle_limit(2e-5, 2e-5, 0.15);
        if (!(rz < zlim)) { fprintf(stderr, "[oracle] unpatch: rel %.3e is over %.1e\n", rz, zlim); rc = 1; }
        /* the reference's final packed latent through OUR unpatch: the layout and the batch-norm, exactly */
        { char nm[48]; int64_t nn = 0; snprintf(nm, sizeof nm, "latent_step%d", steps - 1);
          float *fin = ref_tensor(&R, nm, &nn);
          if (fin && nn == (int64_t)Ni * C) {
              flux2_unpatch(&vae, fin, gh, gw, z);
              double r2 = cmp("unpatch (ref latent)", z, zr, (size_t)nz);
              if (!(r2 < 1e-5)) { fprintf(stderr, "[oracle] unpatch of the reference's latent: rel %.3e\n", r2); rc = 1; }
          } else rc = 1;
          free(fin); }
        free(zr); free(dr); free(img); free(z); free(x); free(tids); free(iids); free(mine);
        free(lat0); free(tid); free(iid); free(sgr); free(mur);
    }

    /* 5. editing: the reference pictures through the encoder into tokens and ids, the loop with the tokens riding along (from
     * the reference's own tokens, then from ours), and the decode of what it makes */
    if (st_find(&R, "ref_tokens")) {
        int64_t nl = 0, nti = 0, nii = 0, nsg = 0, nrt = 0, nri = 0;
        st_tensor *lt = st_find(&R, "init_latent");
        float *lat0 = ref_tensor(&R, "init_latent", &nl), *tid = ref_tensor(&R, "text_ids", &nti);
        float *iid = ref_tensor(&R, "img_ids", &nii), *sgr = ref_tensor(&R, "sigmas", &nsg);
        float *rt = ref_tensor(&R, "ref_tokens", &nrt), *ri = ref_tensor(&R, "ref_ids", &nri);
        if (!lat0 || !lt || lt->rank != 4 || !tid || !iid || !sgr || !rt || !ri || nsg < 2) { fprintf(stderr, "[oracle] bad dump for the editing stage\n"); return 1; }
        int C = (int)lt->shape[1], gh = (int)lt->shape[2], gw = (int)lt->shape[3], Nt = TE_SEQ, Ni = gh * gw, steps = (int)nsg - 1;
        int Nr = (int)(nrt / C);
        if (nrt != (int64_t)Nr * C || nri != (int64_t)Nr * 4) { fprintf(stderr, "[oracle] ref_tokens/ref_ids do not fit\n"); return 1; }
        vae_load(&vae, model);
        vae_enc_load(&vae, model);
        int64_t *rids = xmalloc(sizeof(int64_t) * (size_t)Nr * 4);
        for (int i = 0; i < Nr * 4; i++) rids[i] = (int64_t)ri[i];
        /* the pictures as the engine receives them (RGBA bytes: the dump's pixels are bytes / 127.5 - 1), through the engine's own
         * assembly (ref_prepare, vae_encode, the ids), not just the encoder */
        FxPic pics[FLUX2_MAX_PICS]; memset(pics, 0, sizeof pics);
        int np = 0;
        t0 = now_s();
        for (; np < FLUX2_MAX_PICS; np++) {
            char nm[40]; snprintf(nm, sizeof nm, "ref_pixels%d", np);
            st_tensor *pt = st_find(&R, nm);
            if (!pt) break;
            int H = (int)pt->shape[2], W = (int)pt->shape[3];
            int64_t nn = 0; float *chw = ref_tensor(&R, nm, &nn);
            uint8_t *px = xmalloc((size_t)H * W * 4);
            for (int y = 0; y < H; y++) for (int x2 = 0; x2 < W; x2++) {
                for (int c = 0; c < 3; c++) px[((size_t)y * W + x2) * 4 + c] = (uint8_t)((chw[((size_t)c * H + y) * W + x2] + 1.f) * 127.5f + 0.5f);
                px[((size_t)y * W + x2) * 4 + 3] = 255;
            }
            pics[np] = (FxPic){ px, W, H };
            free(chw);
        }
        float *mt = NULL; int64_t *mi = NULL; int nbuilt = 0; char why[300] = "";
        if (np && ref_build(&vae, model, pics, np, (double)FLUX2_REF_AREA, C, Ni, &mt, &mi, &nbuilt, why, sizeof why)) { fprintf(stderr, "[oracle] %s\n", why); return 1; }
        for (int k = 0; k < np; k++) free((void *)pics[k].rgba);
        int off = nbuilt;
        fprintf(stderr, "[oracle] %d reference pictures encoded, %.1f s\n", np, now_s() - t0);
        if (!np || off != Nr) { fprintf(stderr, "[oracle] the pictures make %d tokens, the dump has %d\n", off, Nr); rc = 1; }
        else {
            int ids_same = 1; for (int i = 0; i < Nr * 4; i++) ids_same &= mi[i] == rids[i];
            fprintf(stderr, "[oracle] %-26s %s\n", "reference position ids", ids_same ? "identical to the reference" : "DIFFERENT");
            if (!ids_same) rc = 1;
            double elim = oracle_limit(1e-4, 1e-4, 1e-2);
            double re = cmp("reference tokens", mt, rt, (size_t)nrt);
            if (!(re < elim)) { fprintf(stderr, "[oracle] reference tokens: rel %.3e is over %.1e\n", re, elim); rc = 1; }
        }
        Sched sc; sched_make(&sc, Ni, steps);
        int64_t *tids = xmalloc(sizeof(int64_t) * (size_t)Nt * 4), *iids = xmalloc(sizeof(int64_t) * (size_t)Ni * 4);
        for (int i = 0; i < Nt * 4; i++) tids[i] = (int64_t)tid[i];
        for (int i = 0; i < Ni * 4; i++) iids[i] = (int64_t)iid[i];
        float *x = fmalloc((size_t)Ni * C), *x2 = fmalloc((size_t)Ni * C);
        for (int n = 0; n < Ni; n++) for (int c = 0; c < C; c++) x[(int64_t)n * C + c] = x2[(int64_t)n * C + c] = lat0[(int64_t)c * Ni + n];
        StepCk ck = { &R, 0, Ni, C, oracle_limit(2e-5, 2e-5, 0.15), "edit_latent_step" };
        t0 = now_s();
        flux2_denoise(&dit, emb_ref, Nt, tids, x, Ni, iids, rt, Nr, rids, &sc, step_check, &ck);
        fprintf(stderr, "[oracle] editing loop of %d steps %.1f s (%d reference tokens)\n", steps, now_s() - t0, Nr);
        if (ck.rc) rc = 1;
        /* the whole path: our tokens in place of the reference's */
        StepCk ck2 = { &R, 0, Ni, C, oracle_limit(5e-4, 5e-4, 0.2), "edit_latent_step" };
        flux2_denoise(&dit, emb_ref, Nt, tids, x2, Ni, iids, mt, Nr, mi, &sc, step_check, &ck2);
        if (ck2.rc) rc = 1;
        /* the engine's own sampler, with the pictures it assembled (flux2_sample), whole loop */
        {
            float *xs = NULL; char nm[48]; int64_t nn = 0;
            snprintf(nm, sizeof nm, "edit_latent_step%d", steps - 1);
            float *fin = ref_tensor(&R, nm, &nn);
            if (flux2_sample(&dit, emb_ref, gh, gw, steps, 0, lat0, mt, mi, Nr, NULL, 0, &xs) || !fin || nn != (int64_t)Ni * C) rc = 1;
            else {
                double r = cmp("engine sampler (edit)", xs, fin, (size_t)nn), lim2 = oracle_limit(5e-4, 5e-4, 0.2);
                if (!(r < lim2)) { fprintf(stderr, "[oracle] engine sampler (edit): rel %.3e is over %.1e\n", r, lim2); rc = 1; }
            }
            free(xs); free(fin);
        }
        int gh2 = 2 * gh, gw2 = 2 * gw;
        int64_t nz = 0, nd = 0;
        float *zr = ref_tensor(&R, "edit_decoder_in", &nz), *dr = ref_tensor(&R, "edit_decoded", &nd);
        if (!zr || !dr || nz != (int64_t)vae.latent_ch * gh2 * gw2 || nd != 3LL * 8 * gh2 * 8 * gw2) { fprintf(stderr, "[oracle] bad edit_decoder_in/edit_decoded\n"); return 1; }
        float *z = fmalloc((size_t)vae.latent_ch * gh2 * gw2);
        flux2_unpatch(&vae, x, gh, gw, z);
        double zlim = oracle_limit(2e-5, 2e-5, 0.15);
        double rz = cmp("unpatch (edited latent)", z, zr, (size_t)nz);
        if (!(rz < zlim)) { fprintf(stderr, "[oracle] edited unpatch: rel %.3e is over %.1e\n", rz, zlim); rc = 1; }
        float *img = fmalloc((size_t)nd);
        vae_decode(&vae, zr, gh2, gw2, NULL, img);
        double rv = cmp("vae decode (edited)", img, dr, (size_t)nd);
        if (!(rv < oracle_limit(1e-4, 1e-4, 1e-2))) { fprintf(stderr, "[oracle] edited decode: rel %.3e\n", rv); rc = 1; }
        free(zr); free(dr); free(z); free(img); free(x); free(x2); free(tids); free(iids); free(mt); free(mi); free(rids);
        free(lat0); free(tid); free(iid); free(sgr); free(rt); free(ri);
    }

    /* 6. pictures of any size into the encoder's input: shrunk to the area, cut to multiples of 16 around the centre, in [-1, 1].
     * The resize is Pillow's Lanczos; a byte may differ by a level where a release rounds a premultiply differently (2/255 here). */
    for (int j = 0;; j++) {
        char nm[40]; snprintf(nm, sizeof nm, "prep_src%d", j);
        st_tensor *st = st_find(&R, nm);
        if (!st || st->rank != 3) break;
        int sh = (int)st->shape[0], sw = (int)st->shape[1];
        int64_t ns = 0, no = 0;
        float *srcf = ref_tensor(&R, nm, &ns);
        snprintf(nm, sizeof nm, "prep_out%d", j);
        st_tensor *ot = st_find(&R, nm);
        float *want = ref_tensor(&R, nm, &no);
        if (!srcf || !ot || !want || ot->rank != 4) { fprintf(stderr, "[oracle] %s: missing in the dump\n", nm); rc = 1; break; }
        uint8_t *rgba = xmalloc((size_t)ns);
        for (int64_t i = 0; i < ns; i++) rgba[i] = (uint8_t)(srcf[i] + 0.5f);
        float *rgb = NULL; int fw = 0, fh = 0; char why[300] = "";
        if (ref_prepare(rgba, sw, sh, (double)FLUX2_REF_AREA, &rgb, &fw, &fh, why, sizeof why)) { fprintf(stderr, "[oracle] picture %d: %s\n", j, why); rc = 1; }
        else if (fh != (int)ot->shape[2] || fw != (int)ot->shape[3]) {
            fprintf(stderr, "[oracle] preparation %d: %dx%d -> %dx%d, the pipeline makes %dx%d: DIFFERENT\n", j, sw, sh, fw, fh, (int)ot->shape[3], (int)ot->shape[2]);
            rc = 1;
        } else {
            float *chw = fmalloc((size_t)no); double emax = 0;
            for (int y = 0; y < fh; y++) for (int x = 0; x < fw; x++) for (int c = 0; c < 3; c++) chw[((size_t)c * fh + y) * fw + x] = rgb[((size_t)y * fw + x) * 3 + c];
            for (int64_t i = 0; i < no; i++) emax = fmax(emax, fabs((double)chw[i] - want[i]));
            char what[48]; snprintf(what, sizeof what, "preparation %d (%dx%d -> %dx%d)", j, sw, sh, fw, fh);
            double r = cmp(what, chw, want, (size_t)no);
            if (!(emax <= 2.0 / 127.5 + 1e-6)) { fprintf(stderr, "[oracle] preparation %d: max|err| %.3e is over two levels\n", j, emax); rc = 1; }
            (void)r;
            free(chw);
        }
        free(rgb); free(rgba); free(srcf); free(want);
    }
    free(emb_ref);
    fprintf(stderr, "[oracle] %s\n", rc ? "FAILED" : "all stages so far agree with the reference");
    return rc;
}

/* ---- serve ------------------------------------------------------------------------------------ */

/* The line protocol of the image engines (image_engine.py): READY {json} once the weights are loaded, then per request
 * GEN {json} in; PROGRESS {json} frames, and IMAGE {json} + the RGBA bytes or ERROR {json} out. CANCEL {"id"} stops a request. */

/* Standard base64 with padding, nothing else allowed (the gateway writes exactly this). The decoded size, or -1 when the text is
 * malformed or does not decode to at most cap bytes. */
static int64_t b64_decode(const char *s, uint8_t *out, size_t cap){
    static int8_t tab[256]; static int ready;
    if (!ready) {
        memset(tab, -1, sizeof tab);
        const char *a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) tab[(unsigned char)a[i]] = (int8_t)i;
        ready = 1;
    }
    size_t n = strlen(s), o = 0;
    if (n % 4) return -1;
    for (size_t i = 0; i < n; i += 4) {
        int v[4], pad = 0;
        for (int k = 0; k < 4; k++) {
            unsigned char c = (unsigned char)s[i + k];
            if (c == '=') {
                if (i + 4 != n || k < 2) return -1;
                pad++; v[k] = 0;
            } else if (pad || tab[c] < 0) return -1;
            else v[k] = tab[c];
        }
        size_t take = 3 - (size_t)pad;
        if (o + take > cap) return -1;
        uint32_t w = ((uint32_t)v[0] << 18) | ((uint32_t)v[1] << 12) | ((uint32_t)v[2] << 6) | (uint32_t)v[3];
        out[o++] = (uint8_t)(w >> 16);
        if (take > 1) out[o++] = (uint8_t)(w >> 8);
        if (take > 2) out[o++] = (uint8_t)w;
    }
    return (int64_t)o;
}

/* The reference pictures are worked at up to ref_resolution x ref_resolution pixels. The pipeline's own cap is 1024 x 1024, and the
 * result at 1024 is exactly its; 768 is the default because every reference token goes through attention with all the others in each
 * step, and the attention is what a step costs (docs/flux2.md has the timings). */
#define FLUX2_EDIT_SRC_SIDE 4096
#define FLUX2_REF_RES 768
#define FLUX2_REF_RES_MIN 256
#define FLUX2_REF_RES_MAX 1024

/* GEN with "images": [{"width", "height", "data": base64 of RGBA bytes}, ...] (1 to FLUX2_MAX_PICS), optional "ref_resolution"
 * and "width"/"height" (default: the first picture's, as the pipeline takes it). Always answers. */
static void serve_edit(Te *te, Dit *dit, Vae *vae, const char *model, jval *j, const char *id, const char *prompt, int dsteps){
    char msg[512] = "";
    jval *imgs = json_get(j, "images");
    int n = imgs && imgs->t == J_ARR ? imgs->len : -1, made = 0;
    FxPic src[FLUX2_MAX_PICS]; memset(src, 0, sizeof src);
    uint8_t *rgba = NULL;
    if (n < 1 || n > FLUX2_MAX_PICS) { snprintf(msg, sizeof msg, "`images` must hold 1 to %d pictures", FLUX2_MAX_PICS); send_error(id, msg); return; }
    for (; made < n; made++) {
        jval *im = imgs->kids[made], *d = im && im->t == J_OBJ ? json_get(im, "data") : NULL;
        int w = (int)jnum(im, "width", 0), h = (int)jnum(im, "height", 0);
        if (w < 1 || h < 1 || w > FLUX2_EDIT_SRC_SIDE || h > FLUX2_EDIT_SRC_SIDE || !d || d->t != J_STR) {
            snprintf(msg, sizeof msg, "picture %d needs width and height (1 to %d) and data (base64 RGBA)", made + 1, FLUX2_EDIT_SRC_SIDE);
            goto done;
        }
        size_t want = (size_t)w * h * 4;
        uint8_t *buf = xmalloc(want);
        int64_t got = b64_decode(d->str, buf, want);
        if (got != (int64_t)want) {
            snprintf(msg, sizeof msg, "picture %d: data does not decode to %dx%d RGBA (%zu bytes)", made + 1, w, h, want);
            free(buf); goto done;
        }
        src[made] = (FxPic){ buf, w, h };
    }
    {
        int ref_res = (int)jnum(j, "ref_resolution", FLUX2_REF_RES), steps = (int)jnum(j, "steps", dsteps);
        int w = (int)jnum(j, "width", 0), h = (int)jnum(j, "height", 0);
        uint64_t seed = (uint64_t)jnum(j, "seed", (double)(time(NULL) & 0x7fffffff));
        if (ref_res < FLUX2_REF_RES_MIN || ref_res > FLUX2_REF_RES_MAX) {
            snprintf(msg, sizeof msg, "ref_resolution must be between %d and %d (got %d)", FLUX2_REF_RES_MIN, FLUX2_REF_RES_MAX, ref_res);
            goto done; }
        double area = (double)ref_res * ref_res;
        if (w == 0 || h == 0) {            /* the pipeline's default: the first picture's size, as the references are cut */
            int rw, rh;
            char why[300];
            if (ref_dims(src[0].w, src[0].h, area, &rw, &rh, &w, &h, why, sizeof why)) { snprintf(msg, sizeof msg, "picture 1: %s", why); goto done; }
        }
        if (check_size(w, h, steps, msg, sizeof msg)) goto done;
        g_cancel_pending = 0;
        rgba = xmalloc((size_t)w * h * 4);
        double tm[3];
        Progress pg = { id, serve_cancelled, 0 };
        if (flux2_generate(te, dit, vae, model, prompt, w, h, steps, seed, src, n, area, rgba, tm, &pg, msg, sizeof msg)) goto done;
        send_image(id, w, h, seed, steps, tm, rgba);
        msg[0] = 0;
    }
done:
    if (msg[0]) send_error(id, msg);
    for (int i = 0; i < made; i++) free((void *)src[i].rgba);
    free(rgba);
}

static int serve_loop(Te *te, Dit *dit, Vae *vae, const char *model, int dw, int dh, int dsteps){
    /* a checkpoint edits when its VAE has the encoder's weights */
    int can_edit = 0;
    {
        char dir[2100]; snprintf(dir, sizeof dir, "%s/vae", model);
        shards S; memset(&S, 0, sizeof S);
        st_init(&S, dir);
        can_edit = st_find(&S, "encoder.conv_in.weight") != NULL;
        st_destroy(&S);
    }
    printf("READY {\"model\":\"flux2-klein\",\"default_width\":%d,\"default_height\":%d,\"default_steps\":%d,"
           "\"min_side\":%d,\"max_side\":%d,\"multiple\":16", dw, dh, dsteps, FLUX2_MIN_SIDE, FLUX2_MAX_SIDE);
    if (can_edit)
        printf(",\"edit\":true,\"max_edit_images\":%d,\"max_source_side\":%d,"
               "\"ref_resolution\":{\"default\":%d,\"min\":%d,\"max\":%d}",
               FLUX2_MAX_PICS, FLUX2_EDIT_SRC_SIDE, FLUX2_REF_RES, FLUX2_REF_RES_MIN, FLUX2_REF_RES_MAX);
    printf("}\n");
    fflush(stdout);
    char *line;
    for (;;) {
        if (g_later_n) {                              /* what came in during the last image */
            line = g_later[0];
            memmove(g_later, g_later + 1, sizeof g_later[0] * (size_t)--g_later_n);
        } else if (!(line = read_line(1))) break;
        if (!strncmp(line, "TOOLONG ", 8)) { send_error(line + 8, "request line too long"); free(line); continue; }
        if (strncmp(line, "GEN ", 4)) { free(line); continue; }       /* CANCEL with nothing running, noise */
        char *arena = NULL;
        jval *j = json_parse(line + 4, &arena);
        char id[128] = "?", msg[512] = "";
        jval *v;
        if (j && (v = json_get(j, "id")) && v->t == J_STR) snprintf(id, sizeof id, "%s", v->str);
        const char *prompt = j && (v = json_get(j, "prompt")) && v->t == J_STR ? v->str : NULL;
        int w = (int)jnum(j, "width", dw), h = (int)jnum(j, "height", dh), steps = (int)jnum(j, "steps", dsteps);
        uint64_t seed = (uint64_t)jnum(j, "seed", (double)(time(NULL) & 0x7fffffff));
        if (!j) send_error(id, "bad GEN line (not JSON)");
        else if (!prompt || !*prompt) send_error(id, "empty prompt");
        else if (json_get(j, "images") && !can_edit) send_error(id, "this checkpoint cannot edit pictures (its VAE has no encoder)");
        else if (json_get(j, "images")) serve_edit(te, dit, vae, model, j, id, prompt, dsteps);
        else if (check_size(w, h, steps, msg, sizeof msg)) send_error(id, msg);
        else {
            g_cancel_pending = 0;
            uint8_t *rgba = xmalloc((size_t)w * h * 4);
            double tm[3];
            Progress pg = { id, serve_cancelled, 0 };
            if (flux2_generate(te, dit, vae, model, prompt, w, h, steps, seed, NULL, 0, 0, rgba, tm, &pg, msg, sizeof msg)) send_error(id, msg);
            else send_image(id, w, h, seed, steps, tm, rgba);
            free(rgba);
        }
        if (j) json_free(j);
        free(arena); free(line);
    }
    return 0;
}

static void flux2_vk_init(void){
#ifdef COLI_VULKAN
    if (!g_vk_tried) { g_vk_tried = 1; g_vk_ready = coli_vk_init_env("flux2"); }
#endif
}
static void flux2_vk_report(void){
#ifdef COLI_VULKAN
    if (g_vk_ready) fprintf(stderr, "[VK] flux2: %llu matmuls on the GPU\n", coli_vk_matmul_calls());
    fc_report();
    if (g_fvv.decodes || g_fvv.encodes)
        fprintf(stderr, "[VK] flux2 vae: %llu decodes, %llu encodes on the device\n", g_fvv.decodes, g_fvv.encodes);
#endif
}

static void usage(void){
    fprintf(stderr,
        "usage: flux2 --model DIR --prompt TEXT [--width 1024] [--height 1024] [--steps 4] [--seed N] --out FILE.png\n"
        "       flux2 --model DIR --serve        line protocol: READY, then GEN {json} in, PROGRESS/IMAGE/ERROR out\n"
        "       flux2 --model DIR --ref REFDIR   compare every stage with a reference dump (tools/flux2_ref.py)\n"
        "       editing: a GEN line with \"images\" in --serve (see image_engine.py); a picture is shrunk to ref_resolution^2 pixels\n"
        "env:   COLI_IMG_BITS=8|16|32 weight storage (default 8: int8 rows)\n"
        "       COLI_IMG_ACT8=0  f32 activations in the DiT (default where VNNI exists: int8)\n"
        "       COLI_IMG_TE=resident|stage  keep the text encoder loaded between prompts (serve default: resident)\n"
        "       COLI_IMG_LOAD_THREADS=n  layers loaded at once (default 4)\n"
        "       FLUX2_ATTN=coop  the attention on the matrix units (COLI_VULKAN builds)\n");
}

int main(int argc, char **argv){
    coli_serve_binary_mode();
    const char *model = NULL, *ref = NULL, *prompt = NULL, *out = NULL;
    int width = 1024, height = 1024, steps = 4;
    uint64_t seed = 42; int seed_set = 0, repeat = 1, serve = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--model") && v) { model = v; i++; }
        else if (!strcmp(a, "--ref") && v) { ref = v; i++; }
        else if (!strcmp(a, "--prompt") && v) { prompt = v; i++; }
        else if (!strcmp(a, "--out") && v) { out = v; i++; }
        else if (!strcmp(a, "--width") && v) { width = atoi(v); i++; }
        else if (!strcmp(a, "--height") && v) { height = atoi(v); i++; }
        else if (!strcmp(a, "--steps") && v) { steps = atoi(v); i++; }
        else if (!strcmp(a, "--seed") && v) { seed = strtoull(v, NULL, 10); seed_set = 1; i++; }
        else if (!strcmp(a, "--repeat") && v) { repeat = atoi(v); i++; }
        else if (!strcmp(a, "--serve")) serve = 1;
        else if (!strcmp(a, "--threads") && v) {
#ifdef _OPENMP
            omp_set_num_threads(atoi(v));
#endif
            i++;
        }
        else { usage(); return 2; }
    }
    if (!model || (!ref && !serve && (!prompt || !out))) { usage(); return 2; }
    const char *b = getenv("COLI_IMG_BITS");
    if (b && *b) { g_bits = atoi(b); if (g_bits != 8 && g_bits != 16 && g_bits != 32) { usage(); return 2; } }
    const char *a8 = getenv("COLI_IMG_ACT8");
    g_act8 = !(a8 && *a8 == '0');
#ifndef QI_HAVE_VNNI
    g_act8 = 0;
#endif
    g_prof = getenv("FLUX2_PROF") != NULL;
    flux2_vk_init();
    if (ref) { int rc = run_oracle(model, ref); flux2_vk_report(); return rc; }
    if (!seed_set) seed = (uint64_t)time(NULL);
    static Te te; static Dit dit; static Vae vae;
    te_config(&te, model); te_tokenizer(&te, model); dit_config(&dit, model); vae_config(&vae, model);
    if (dit.joint != TE_TAPS * te.hidden) { fprintf(stderr, "[flux2] the transformer wants %d-wide text rows, the encoder makes %d\n", dit.joint, TE_TAPS * te.hidden); return 1; }
    if (vae.latent_ch * 4 != dit.in_ch) { fprintf(stderr, "[flux2] the VAE has %d latent channels (x4 = %d), the transformer %d\n", vae.latent_ch, vae.latent_ch * 4, dit.in_ch); return 1; }
    if (serve) {
        const char *te_env = getenv("COLI_IMG_TE");
        g_te_resident = !(te_env && !strcmp(te_env, "stage"));
        if (g_te_resident) te_load(&te, model);
        dit_load(&dit, model);
        vae_load(&vae, model);
        int rc = serve_loop(&te, &dit, &vae, model, width, height, steps);
        flux2_vk_report();
        return rc;
    }
    char msg[512];
    if (check_size(width, height, steps, msg, sizeof msg)) { fprintf(stderr, "%s\n", msg); return 2; }
    uint8_t *rgba = xmalloc((size_t)width * height * 4);
    double tm[3];
    const char *te_env = getenv("COLI_IMG_TE");
    g_te_resident = repeat > 1 || (te_env && !strcmp(te_env, "resident"));
    for (int r = 0; r < repeat; r++) {     /* --repeat N: the same picture again, to time a warm engine */
        if (flux2_generate(&te, &dit, &vae, model, prompt, width, height, steps, seed + (uint64_t)r, NULL, 0, 0, rgba, tm, NULL, msg, sizeof msg)) {
            fprintf(stderr, "[flux2] %s\n", msg); return 1;
        }
        if (write_png(out, rgba, width, height)) { fprintf(stderr, "[flux2] cannot write %s\n", out); return 1; }
        fprintf(stderr, "[flux2] %s  %dx%d  %d steps  seed %llu  encode %.1f s  denoise %.1f s  decode %.1f s\n",
                out, width, height, steps, (unsigned long long)(seed + (uint64_t)r), tm[0], tm[1], tm[2]);
    }
    flux2_vk_report();
    return 0;
}
