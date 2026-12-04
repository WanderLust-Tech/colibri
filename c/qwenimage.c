/* qwenimage.c -- Qwen-Image-2.1 text-to-image in pure C.
 *
 * The checkpoint is a diffusers directory with three networks that are never
 * needed at the same time:
 *
 *   text_encoder  Qwen3-VL's language model (36 layers, 8B). Only a prefill: the
 *                 last layer's hidden states, before the final norm, are the
 *                 prompt's embedding. lm_head is not read; the vision tower is,
 *                 only for the reference pictures of an edit (qwenimage_vit.h).
 *   transformer   the DiT: 32 single-stream blocks over [prompt ; image tokens].
 *                 Prompt tokens are modulated as if t = 0 and attend causally, so
 *                 their keys and values do not depend on the step: they are
 *                 computed ONCE per prompt (the "prefix pass") and every step only
 *                 runs the image tokens against that cache.
 *   vae           decodes the final latent to RGBA (qwenimage_vae.h).
 *
 * Weights are read straight from the checkpoint's safetensors (bf16) and kept in
 * int8 with one scale per row by default (COLI_IMG_BITS=16 keeps bf16, 32 f32).
 * Activations stay f32. Every matrix product runs through qi_gemm.h.
 *
 * Usage:
 *   qwenimage --model DIR --prompt "..." [--width W] [--height H] [--steps N]
 *             (sides: multiples of 32, as the pipeline snaps them; default 768x512)
 *             [--seed S] --out image.png
 *   qwenimage --model DIR --serve        line protocol, see serve_loop()
 *   qwenimage --model DIR --ref REFDIR   compare every stage with a reference
 *                                         dump (tools/make_qwenimage_tiny.py)
 *   qwenimage --model DIR --edit-ref REFDIR   the DiT with reference images
 *                                         (tools/make_qwenimage_edit_ref.py)
 *   qwenimage --model DIR --vl-ref REFDIR     the vision tower and the text encoder
 *                                         with pictures (tools/make_qwenimage_vl_ref.py)
 *   qwenimage --model DIR --edit-e2e-ref REFDIR   a whole edit, pictures to RGBA
 *                                         (tools/make_qwenimage_edit_e2e_ref.py) */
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
#if defined(__has_include)
#if __has_include("qwenimage_vae.h")
#include "qwenimage_vae.h"
#define QI_HAVE_VAE 1
#include "qwenimage_vae_enc.h"   /* the encoder an edit's reference pictures go through */
#endif
#endif
#include "qwenimage_resize.h"
#ifdef COLI_VULKAN
/* VK=1 and COLI_VULKAN=1: the DiT's matrices run on the GPU, all the image
 * tokens of a product in one call. One command buffer: main thread only. */
#include "backend_vulkan.h"
static int g_vk_ready, g_vk_tried;
#endif

static double now_s(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void *xmalloc(size_t n){
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "[qwenimage] out of memory (%zu bytes)\n", n); exit(1); }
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
    if (!text) { fprintf(stderr, "[qwenimage] cannot read %s\n", path); exit(1); }
    jval *v = json_parse(text, arena);
    free(text);
    if (!v) { fprintf(stderr, "[qwenimage] bad JSON in %s\n", path); exit(1); }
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
    int gpu;        /* may run on the GPU (COLI_VULKAN): the DiT's matrices */
    void *vk;       /* its device copy, made on first use */
    int vk_off;     /* the upload failed: this one stays on the CPU */
} Lin;

static st_tensor *need_tensor(shards *S, const char *name, int64_t n0, int64_t n1){
    st_tensor *t = st_find(S, name);
    if (!t) { fprintf(stderr, "[qwenimage] missing tensor %s\n", name); exit(1); }
    int64_t numel = 1; for (int i = 0; i < t->rank; i++) numel *= t->shape[i];
    if (numel != n0 * n1) {
        fprintf(stderr, "[qwenimage] %s has %lld values, expected %lld x %lld\n",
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
    free(l->own); free(l->own_sc); memset(l, 0, sizeof *l);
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
/* Y[M][N] = X . W^T on the GPU, for every row of X in one call. Each storage
 * format is one of the shader's as it is stored: QI_I8 is fmt 1 (int8 [N][K],
 * one f32 scale per row), QI_BF16 fmt 11, QI_F32 fmt 10. The activations stay
 * f32, so the result is the CPU's f32-activation product up to summation
 * order. COLI_IMG_ACT8 is a CPU kernel: a matrix the GPU takes does not
 * quantize its activations. 0 when the product stays on the CPU. */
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
                       M, l->m.K, l->m.N, 0)) return 1;
    if (!dev->vk) dev->vk_off = 1;
#endif
    (void)y; (void)x; (void)M; (void)l;
    return 0;
}

/* QWENIMAGE_PROF=1: where a step's time goes (linears, attention, the rest) */
static int g_prof; static double g_t_lin, g_t_att;
static inline void linear(float *y, const float *x, int M, const Lin *l){
    double t0 = g_prof ? now_s() : 0;
    if (!qi_vk_linear(y, x, M, l)) {
        if (g_act8 && l->act8 && l->m.fmt == QI_I8) qi_gemm_act8(y, l->m.N, x, l->m.K, M, &l->m, NULL);
        else qi_gemm(y, x, M, &l->m, NULL);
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

#include "qwenimage_vit.h"       /* Qwen3-VL's vision tower: the reference images of an edit */

/* ---- text encoder (Qwen3-VL language model, prefill only) ------------------ */

typedef struct { Lin q, k, v, o, gate, up, down; float *ln1, *ln2, *qn, *kn; } TeLayer;
typedef struct {
    int hidden, layers, heads, kv, hd, inter, vocab;
    float eps, theta;
    int mrope[3], mrope_ok;     /* interleaved M-RoPE sections (t, h, w); ok when the config states them */
    shards S; int open;
    st_tensor *embed;
    TeLayer *L; int loaded;
    Tok tok; int tok_loaded;
    int im_start, im_end, image_pad;
} Te;

static void te_config(Te *te, const char *model){
    char dir[2048]; snprintf(dir, sizeof dir, "%s/text_encoder", model);
    char *arena = NULL;
    jval *root = read_json(dir, "config.json", &arena);
    jval *c = json_get(root, "text_config"); if (!c) c = root;
    te->hidden = (int)jnum(c, "hidden_size", 0);
    te->layers = (int)jnum(c, "num_hidden_layers", 0);
    te->heads = (int)jnum(c, "num_attention_heads", 0);
    te->kv = (int)jnum(c, "num_key_value_heads", te->heads);
    te->hd = (int)jnum(c, "head_dim", te->heads ? te->hidden / te->heads : 0);
    te->inter = (int)jnum(c, "intermediate_size", 0);
    te->vocab = (int)jnum(c, "vocab_size", 0);
    te->eps = (float)jnum(c, "rms_norm_eps", 1e-6);
    te->theta = (float)jnum(c, "rope_theta", 0);
    if (te->theta == 0) {
        jval *rp = json_get(c, "rope_parameters");
        te->theta = (float)jnum(rp, "rope_theta", 5000000.0);
    }
    /* the M-RoPE layout, which text alone never reads (three equal positions make it the plain rotary) but
     * an image does: how many of the hd/2 frequencies follow the frame, row and column positions */
    {
        jval *rs = json_get(c, "rope_scaling"); if (!rs) rs = json_get(c, "rope_parameters");
        jval *sec = rs ? json_get(rs, "mrope_section") : NULL;
        te->mrope_ok = sec && sec->t == J_ARR && sec->len == 3 && jbool(rs, "mrope_interleaved", 0);
        for (int i = 0; te->mrope_ok && i < 3; i++) {
            te->mrope_ok = sec->kids[i]->t == J_NUM && sec->kids[i]->num >= 0 && sec->kids[i]->num <= 4096;
            te->mrope[i] = te->mrope_ok ? (int)sec->kids[i]->num : 0;
        }
        if (te->mrope_ok && te->mrope[0] + te->mrope[1] + te->mrope[2] != te->hd / 2) te->mrope_ok = 0;
    }
    json_free(root); free(arena);
    /* Model files come from mirrors nobody vouches for: every dimension that
     * sizes a buffer is bounded, and products are formed in 64 bits, so a config
     * cannot wrap an int into a small allocation that a loop then overruns. */
    if (te->hidden <= 0 || te->hidden > 65536 || te->layers <= 0 || te->layers > 1024 ||
        te->heads <= 0 || te->heads > 1024 || te->kv <= 0 || te->hd <= 0 || te->hd > 1024 ||
        te->heads % te->kv || te->inter <= 0 || te->inter > (1 << 18) || te->vocab <= 0 ||
        te->vocab > (1 << 22) || te->hd % 2 || (int64_t)te->heads * te->hd > 65536) {
        fprintf(stderr, "[qwenimage] text_encoder/config.json: unsupported shape\n"); exit(1);
    }
}

static void te_open(Te *te, const char *model){
    if (te->open) return;
    char dir[2048]; snprintf(dir, sizeof dir, "%s/text_encoder", model);
    memset(&te->S, 0, sizeof te->S);
    st_init(&te->S, dir);
    te->open = 1;
    te->embed = need_tensor(&te->S, "model.language_model.embed_tokens.weight", te->vocab, te->hidden);
    if (te->embed->dtype != 0 && te->embed->dtype != 2) {
        fprintf(stderr, "[qwenimage] embed_tokens must be bf16 or f32\n"); exit(1);
    }
}

static void te_load(Te *te, const char *model){
    if (te->loaded) return;
    te_open(te, model);
    double t0 = now_s();
    te->L = calloc(te->layers, sizeof(TeLayer));
    int H = te->hidden, qd = te->heads * te->hd, kd = te->kv * te->hd;
    size_t bytes = 0;
    /* a few layers at once: each reads and quantizes its own matrices (COLI_IMG_LOAD_THREADS) */
    #pragma omp parallel for schedule(dynamic, 1) num_threads(qi_load_threads()) reduction(+:bytes)
    for (int l = 0; l < te->layers; l++) {
        TeLayer *L = &te->L[l];
        char n[256];
#define TN(s) (snprintf(n, sizeof n, "model.language_model.layers.%d.%s", l, s), n)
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
    fprintf(stderr, "[qwenimage] text encoder: %d layers, %.2f GB resident (%s), %.1f s\n",
            te->layers, bytes / 1e9, g_bits == 8 ? "int8" : g_bits == 16 ? "bf16" : "f32", now_s() - t0);
}

static void te_unload(Te *te){
    if (!te->loaded) return;
    for (int l = 0; l < te->layers; l++) {
        TeLayer *L = &te->L[l];
        lin_free(&L->q); lin_free(&L->k); lin_free(&L->v); lin_free(&L->o);
        lin_free(&L->gate); lin_free(&L->up); lin_free(&L->down);
        free(L->ln1); free(L->ln2); free(L->qn); free(L->kn);
    }
    free(te->L); te->L = NULL; te->loaded = 0;
}

static void te_tokenizer(Te *te, const char *model){
    if (te->tok_loaded) return;
    char path[2048]; snprintf(path, sizeof path, "%s/processor/tokenizer.json", model);
    FILE *f = fopen(path, "rb");
    if (!f) snprintf(path, sizeof path, "%s/tokenizer/tokenizer.json", model);
    else fclose(f);
    memset(&te->tok, 0, sizeof te->tok);
    tok_load(&te->tok, path);
    te->tok_loaded = 1;
    te->im_start = tok_id_of(&te->tok, "<|im_start|>");
    te->im_end = tok_id_of(&te->tok, "<|im_end|>");
    te->image_pad = tok_id_of(&te->tok, "<|image_pad|>");
    if (te->im_start < 0 || te->im_end < 0) {
        fprintf(stderr, "[qwenimage] tokenizer has no <|im_start|>/<|im_end|>\n"); exit(1);
    }
}

/* The pipeline's template, tokenized as one string (not through
 * apply_chat_template: the checkpoint was trained on this one). */
static const char *QI_SYS = "Comprehend and analyze the provided prompt.";

static int *te_encode_prompt(Te *te, const char *prompt, int *n_out, int *drop_out){
    char *norm = NULL; size_t norm_len = 0;
    const char *p = prompt && *prompt ? prompt : " ";   /* the pipeline's rule: no empty prompt */
    if (q38_nfc_normalize(p, strlen(p), &norm, &norm_len) != 0) { norm = strdup(p); norm_len = strlen(p); }
    size_t cap = norm_len + 512;
    char *text = xmalloc(cap);
    snprintf(text, cap, "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%.*s<|im_end|>\n<|im_start|>assistant\n",
             QI_SYS, (int)norm_len, norm);
    int max = (int)strlen(text) + 16;
    int *ids = xmalloc(sizeof(int) * max);
    int n = tok_encode(&te->tok, text, (int)strlen(text), ids, max);
    /* drop_idx: the tokens of the system turn, "<|im_start|>system\n...<|im_end|>\n" */
    char sys[512]; snprintf(sys, sizeof sys, "<|im_start|>system\n%s<|im_end|>\n", QI_SYS);
    int tmp[256];
    int drop = tok_encode(&te->tok, sys, (int)strlen(sys), tmp, 256);
    free(text); free(norm);
    *n_out = n; *drop_out = drop;
    return ids;
}

/* rotate-half RoPE over the full head. Qwen3-VL's M-RoPE gives each token three positions (frame, row,
 * column) and hands each of the hd/2 frequencies to one of them: interleaved, frequency i follows the
 * row when i % 3 == 1 (below 3 * sec[1]), the column when i % 3 == 2 (below 3 * sec[2]), the frame
 * otherwise. With pos3 NULL a token's three positions are its index, which makes it the plain 1-D
 * rotary (text alone). pos3 is [T][3]: frame, row, column. */
static void te_rope(float *x, int T, int nh, int hd, int ld, float theta, const int *pos3, const int *sec){
    int half = hd / 2;
    float *inv = fmalloc(half); int *axis = xmalloc(sizeof(int) * half);
    for (int i = 0; i < half; i++) {
        inv[i] = 1.f / powf(theta, (float)(2 * i) / (float)hd);
        axis[i] = !pos3 || !sec ? 0 : (i % 3 == 1 && i < 3 * sec[1]) ? 1 : (i % 3 == 2 && i < 3 * sec[2]) ? 2 : 0;
    }
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int h = 0; h < nh; h++) {
            float *r = x + (int64_t)t * ld + (int64_t)h * hd;
            for (int i = 0; i < half; i++) {
                float a = (float)(pos3 ? pos3[3 * t + axis[i]] : t) * inv[i], c = cosf(a), s = sinf(a);
                float x0 = r[i], x1 = r[i + half];
                r[i] = x0 * c - x1 * s;
                r[i + half] = x1 * c + x0 * s;
            }
        }
    free(inv); free(axis);
}

/* ids[T] -> hidden[T][hidden]: the last layer's output before the final norm.
 *
 * With pictures (an edit): vmask[t] marks the <|image_pad|> rows, whose input embedding is the next row of
 * vis[nvis][hidden] (the vision tower's merged tokens, in order) instead of the table's; pos3[T][3] are the
 * M-RoPE positions (te_positions); and after each of the first nds layers the matching deepstack feature
 * ds[l][nvis][hidden] is ADDED to the same rows. NULL for all of them is the text-only encoder. */
#ifdef COLI_VULKAN
static float *qte_run(Te *te, const float *x, int T, const int *pos3, const uint8_t *vmask, int nds, const float *ds);   /* qwenimage_chain.h */
#endif
/* the layers on the CPU: x[T][hidden] (the embedding rows, consumed) -> the last layer's output */
static float *te_layers_cpu(Te *te, float *x, int T, const int *pos3, const uint8_t *vmask, int nds, const float *ds){
    int H = te->hidden, qd = te->heads * te->hd, kd = te->kv * te->hd, I = te->inter, nvis = 0;
    float *h = fmalloc((size_t)T * H);
    float *q = fmalloc((size_t)T * qd), *k = fmalloc((size_t)T * kd), *v = fmalloc((size_t)T * kd);
    float *a = fmalloc((size_t)T * qd), *g = fmalloc((size_t)T * I), *u = fmalloc((size_t)T * I);
    if (vmask) for (int t = 0; t < T; t++) nvis += vmask[t] != 0;
    for (int l = 0; l < te->layers; l++) {
        TeLayer *L = &te->L[l];
        rmsnorm_rows(h, x, L->ln1, T, H, te->eps, 0);
        linear(q, h, T, &L->q); linear(k, h, T, &L->k); linear(v, h, T, &L->v);
        rmsnorm_rows(q, q, L->qn, T * te->heads, te->hd, te->eps, 0);
        rmsnorm_rows(k, k, L->kn, T * te->kv, te->hd, te->eps, 0);
        te_rope(q, T, te->heads, te->hd, qd, te->theta, pos3, te->mrope);
        te_rope(k, T, te->kv, te->hd, kd, te->theta, pos3, te->mrope);
        attention(a, qd, q, qd, T, k, v, kd, T, te->heads, te->kv, te->hd, 0, NULL);
        linear(h, a, T, &L->o);
        for (int64_t i = 0; i < (int64_t)T * H; i++) x[i] += h[i];
        rmsnorm_rows(h, x, L->ln2, T, H, te->eps, 0);
        linear(g, h, T, &L->gate); linear(u, h, T, &L->up);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)T * I; i++) g[i] = silu(g[i]) * u[i];
        linear(h, g, T, &L->down);
        for (int64_t i = 0; i < (int64_t)T * H; i++) x[i] += h[i];
        if (vmask && l < nds) {          /* deepstack: a visual feature into the picture rows after the layer */
            const float *f = ds + (int64_t)l * nvis * H;
            for (int t = 0, j = 0; t < T; t++)
                if (vmask[t]) { float *dst = x + (int64_t)t * H; const float *s = f + (int64_t)j++ * H;
                                for (int i = 0; i < H; i++) dst[i] += s[i]; }
        }
    }
    free(h); free(q); free(k); free(v); free(a); free(g); free(u);
    return x;
}
static float *te_forward_mm(Te *te, const int *ids, int T, const int *pos3, const uint8_t *vmask,
                            const float *vis, int nds, const float *ds){
    int H = te->hidden;
    float *x = fmalloc((size_t)T * H);
    int esz = te->embed->dtype == 0 ? 2 : 4;
    void *row = xmalloc((size_t)H * esz);
    int nvis = 0;
    for (int t = 0; t < T; t++) {
        float *dst = x + (int64_t)t * H;
        if (vmask && vmask[t]) { memcpy(dst, vis + (int64_t)nvis++ * H, (size_t)H * 4); continue; }
        if (ids[t] < 0 || ids[t] >= te->vocab) { fprintf(stderr, "[qwenimage] token id %d out of range\n", ids[t]); exit(1); }
        st_pread_full(te->embed->fd, row, (int64_t)H * esz, te->embed->off + (int64_t)ids[t] * H * esz, "embed row");
        if (esz == 2) for (int i = 0; i < H; i++) dst[i] = qi_bf16(((uint16_t *)row)[i]);
        else memcpy(dst, row, (size_t)H * 4);
    }
    free(row);
#ifdef COLI_VULKAN
    /* the layers on the device when the chain takes them (qwenimage_chain.h); COLI_VK_QI_TE_CHECK=1 also runs the CPU's and prints how far apart they are */
    {
        float *r = qte_run(te, x, T, pos3, vmask, nds, ds);
        if (r) {
            if (getenv("COLI_VK_QI_TE_CHECK")) {
                float *c = te_layers_cpu(te, x, T, pos3, vmask, nds, ds);
                double en = 0, wn = 0, mx = 0;
                for (size_t i = 0; i < (size_t)T * H; i++) { double d = (double)r[i] - c[i]; en += d * d; wn += (double)c[i] * c[i]; if (fabs(d) > mx) mx = fabs(d); }
                fprintf(stderr, "[qwenimage] text encoder check: the device against the CPU, rel %.3e, max|err| %.3e over %d rows\n", sqrt(en / (wn > 0 ? wn : 1)), mx, T);
                free(c);
            } else free(x);
            return r;
        }
    }
#endif
    return te_layers_cpu(te, x, T, pos3, vmask, nds, ds);
}
static float *te_forward(Te *te, const int *ids, int T){
    return te_forward_mm(te, ids, T, NULL, NULL, NULL, 0, NULL);
}

/* ---- the text encoder with pictures (an edit) ------------------------------- */

typedef struct { char *s; size_t n, cap; } QiStr;
static void qistr_add(QiStr *b, const char *t, size_t len){
    if (b->n + len + 1 > b->cap) { b->cap = (b->n + len + 1) * 2; b->s = realloc(b->s, b->cap); if (!b->s) { fprintf(stderr, "[qwenimage] out of memory\n"); exit(1); } }
    memcpy(b->s + b->n, t, len); b->n += len; b->s[b->n] = 0;
}

/* The pipeline's image-conditioned template, tokenized as one string. Each picture is
 * "<imageK><|vision_start|>" + one <|image_pad|> per vision token + "<|vision_end|>", the pictures
 * separated by a space and followed by the prompt (the processor expands the template's single
 * placeholder into ntok[i] of them). ntok[i] = merged tokens of picture i. */
static int *te_encode_edit_ids(Te *te, const char *prompt, int nimg, const int *ntok, int *n_out, int *drop_out){
    char *norm = NULL; size_t norm_len = 0;
    const char *p = prompt && *prompt ? prompt : " ";
    if (q38_nfc_normalize(p, strlen(p), &norm, &norm_len) != 0) { norm = strdup(p); norm_len = strlen(p); }
    QiStr b = {0};
    char tmp[256];
    snprintf(tmp, sizeof tmp, "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n", QI_SYS);
    qistr_add(&b, tmp, strlen(tmp));
    for (int i = 0; i < nimg; i++) {
        snprintf(tmp, sizeof tmp, "%s<image%d><|vision_start|>", i ? " " : "", i + 1);
        qistr_add(&b, tmp, strlen(tmp));
        for (int k = 0; k < ntok[i]; k++) qistr_add(&b, "<|image_pad|>", 13);
        qistr_add(&b, "<|vision_end|>", 14);
    }
    qistr_add(&b, norm, norm_len);
    qistr_add(&b, "<|im_end|>\n<|im_start|>assistant\n", 33);
    int max = (int)b.n + 16;
    int *ids = xmalloc(sizeof(int) * max);
    int n = tok_encode(&te->tok, b.s, (int)b.n, ids, max);
    char sys[512]; snprintf(sys, sizeof sys, "<|im_start|>system\n%s<|im_end|>\n", QI_SYS);
    int t2[256];
    *drop_out = tok_encode(&te->tok, sys, (int)strlen(sys), t2, 256);
    *n_out = n;
    free(b.s); free(norm);
    return ids;
}

/* M-RoPE positions (get_rope_index): text advances one position per token; a run of <|image_pad|> is a
 * picture whose merged grid[i] = (rows, cols) takes the frame position `cur`, row cur + r, column cur + c,
 * and moves `cur` on by max(rows, cols). pos3 is [T][3]. -1 when the runs do not match the grids. */
static int te_positions(const Te *te, const int *ids, int T, int nimg, const int (*grid)[2], int *pos3,
                        char *msg, size_t msgn){
    int cur = 0, img = 0;
    for (int t = 0; t < T; ) {
        if (ids[t] != te->image_pad) { pos3[3 * t] = pos3[3 * t + 1] = pos3[3 * t + 2] = cur++; t++; continue; }
        int e = t; while (e < T && ids[e] == te->image_pad) e++;
        if (img >= nimg || e - t != grid[img][0] * grid[img][1]) {
            snprintf(msg, msgn, "the prompt has <|image_pad|> tokens of its own (a run of %d where the pictures "
                     "have %d)", e - t, img < nimg ? grid[img][0] * grid[img][1] : 0);
            return -1;
        }
        int gw = grid[img][1];
        for (int i = 0; i < e - t; i++) {
            pos3[3 * (t + i)] = cur; pos3[3 * (t + i) + 1] = cur + i / gw; pos3[3 * (t + i) + 2] = cur + i % gw;
        }
        cur += grid[img][0] > gw ? grid[img][0] : gw; img++; t = e;
    }
    if (img != nimg) { snprintf(msg, msgn, "%d picture(s) but %d run(s) of image tokens", nimg, img); return -1; }
    return 0;
}

typedef struct { const uint8_t *rgba; int w, h; } EditPic;
#define QI_MAX_EDIT_PICS 16

/* The prompt and its pictures -> what the DiT reads: emb[Lv][hidden] (the system turn dropped) and
 * mask[Lv] (1 at the picture slots). Needs te_load and qivt_config/qivt_load. Each picture is RGBA at its
 * final size: multiples of 32, inside the processor's pixel bounds, i.e. already resized the way the
 * pipeline does before it encodes anything. NULL with msg set when something is off. */
static float *te_encode_edit(Te *te, const QiVit *vit, const char *prompt, const EditPic *pic, int nimg,
                             int *Lv_out, uint8_t **mask_out, char *msg, size_t msgn){
    int H = te->hidden;
    if (!te->mrope_ok) { snprintf(msg, msgn, "text_encoder/config.json has no interleaved mrope_section"); return NULL; }
    if (te->image_pad < 0) { snprintf(msg, msgn, "the tokenizer has no <|image_pad|>"); return NULL; }
    if (vit->out_hidden != H) { snprintf(msg, msgn, "the vision tower's width %d is not the text encoder's %d", vit->out_hidden, H); return NULL; }
    if (nimg < 1 || nimg > QI_MAX_EDIT_PICS) { snprintf(msg, msgn, "%d pictures (1..%d)", nimg, QI_MAX_EDIT_PICS); return NULL; }
    int u = vit->merge * vit->merge, unit = vit->patch * vit->merge, total = 0;
    int ntok[QI_MAX_EDIT_PICS], (*grid)[2] = xmalloc(sizeof(int[2]) * nimg);
    for (int i = 0; i < nimg; i++) {
        int w = pic[i].w, h = pic[i].h;
        int64_t px = (int64_t)w * h;
        if (w <= 0 || h <= 0 || w % unit || h % unit || px < vit->min_px || px > vit->max_px ||
            (w > h ? w : h) > 200 * (w > h ? h : w)) {
            snprintf(msg, msgn, "picture %d is %dx%d: the vision encoder reads multiples of %d with %lld..%lld pixels "
                     "(resize it first)", i + 1, w, h, unit, (long long)vit->min_px, (long long)vit->max_px);
            free(grid); return NULL;
        }
        grid[i][0] = h / unit; grid[i][1] = w / unit;
        ntok[i] = grid[i][0] * grid[i][1];
        total += ntok[i];
    }
    /* the pictures through the tower, their tokens back to back */
    double t_vit = now_s();
    float *vis = fmalloc((size_t)total * H), *ds = fmalloc((size_t)(vit->nds ? vit->nds : 1) * total * H);
    for (int i = 0, off = 0; i < nimg; i++) {
        int gh = pic[i].h / vit->patch, gw = pic[i].w / vit->patch, n = gh * gw;
        float *pt = fmalloc((size_t)n * vit->in_ch * vit->patch * vit->patch);
        float *dsi = fmalloc((size_t)(vit->nds ? vit->nds : 1) * ntok[i] * H);
        qivt_patchify(vit, pic[i].rgba, pic[i].h, pic[i].w, pt, NULL);
        if (qivt_forward(vit, pt, gh, gw, vis + (size_t)off * H, dsi) != n / u) { snprintf(msg, msgn, "vision tower failed"); free(pt); free(dsi); free(vis); free(ds); free(grid); return NULL; }
        for (int j = 0; j < vit->nds; j++)
            memcpy(ds + ((size_t)j * total + off) * H, dsi + (size_t)j * ntok[i] * H, (size_t)ntok[i] * H * 4);
        off += ntok[i];
        free(pt); free(dsi);
    }
    t_vit = now_s() - t_vit;
    int T, drop;
    int *ids = te_encode_edit_ids(te, prompt, nimg, ntok, &T, &drop);
    int *pos3 = xmalloc(sizeof(int) * 3 * (size_t)T);
    float *emb = NULL;
    if (te_positions(te, ids, T, nimg, (const int (*)[2])grid, pos3, msg, msgn) == 0) {
        uint8_t *vmask = xmalloc((size_t)T);
        for (int t = 0; t < T; t++) vmask[t] = ids[t] == te->image_pad;
        double t_te = now_s();
        float *hid = te_forward_mm(te, ids, T, pos3, vmask, vis, vit->nds, ds);
        fprintf(stderr, "[qwenimage] edit encode: vision tower %.2f s (%d tokens), text encoder %.2f s (%d tokens)\n", t_vit, total, now_s() - t_te, T);
        int Lv = T - drop;
        emb = fmalloc((size_t)Lv * H);
        memcpy(emb, hid + (size_t)drop * H, (size_t)Lv * H * 4);
        uint8_t *mk = xmalloc((size_t)Lv);
        memcpy(mk, vmask + drop, (size_t)Lv);
        *Lv_out = Lv; *mask_out = mk;
        free(hid); free(vmask);
    }
    free(ids); free(pos3); free(vis); free(ds); free(grid);
    return emb;
}

/* ---- DiT ------------------------------------------------------------------- */

typedef struct { Lin q, k, v, o, gate, proj, out; float *nq, *nk; } DitBlock;
typedef struct {
    int layers, heads, hd, dim, mlp, in_ch, ctx, axes[3];
    float eps;
    int causal_condition;
    Lin img_in, t1, t2, mod, norm_out, proj_out, txt1, txt2;
    float *txt_norm;
    DitBlock *B;
    int loaded;
} Dit;

static void dit_config(Dit *d, const char *model){
    char dir[2048]; snprintf(dir, sizeof dir, "%s/transformer", model);
    char *arena = NULL;
    jval *c = read_json(dir, "config.json", &arena);
    d->layers = (int)jnum(c, "num_layers", 0);
    d->heads = (int)jnum(c, "num_attention_heads", 0);
    d->hd = (int)jnum(c, "attention_head_dim", 0);
    int mlp_ratio = (int)jnum(c, "mlp_ratio", 3);
    int64_t dim64 = (int64_t)d->heads * d->hd;
    d->dim = dim64 > 0 && dim64 <= 65536 ? (int)dim64 : 0;
    d->mlp = mlp_ratio >= 1 && mlp_ratio <= 16 ? d->dim * mlp_ratio : 0;
    d->in_ch = (int)jnum(c, "in_channels", 64);
    d->ctx = (int)jnum(c, "context_in_dim", 0);
    d->eps = (float)jnum(c, "eps", 1e-6);
    d->causal_condition = jbool(c, "causal_condition", 1);
    int patch = (int)jnum(c, "patch_size", 1), outc = (int)jnum(c, "out_channels", d->in_ch);
    jval *ax = json_get(c, "axes_dims_rope");
    int ok = ax && ax->t == J_ARR && ax->len == 3;
    for (int i = 0; ok && i < 3; i++) {
        d->axes[i] = ax->kids[i]->t == J_NUM ? (int)ax->kids[i]->num : -1;
        ok = d->axes[i] > 0 && d->axes[i] % 2 == 0;   /* each axis fills whole complex pairs */
    }
    json_free(c); free(arena);
    if (!ok || d->axes[0] + d->axes[1] + d->axes[2] != d->hd || d->layers <= 0 || d->layers > 1024 ||
        d->heads <= 0 || d->heads > 1024 || d->hd <= 0 || d->hd > 1024 || d->hd % 2 || d->dim <= 0 ||
        d->mlp <= 0 || d->in_ch <= 0 || d->in_ch > 1024 || patch != 1 || outc != d->in_ch ||
        d->ctx <= 0 || d->ctx > 65536 || !d->causal_condition) {
        fprintf(stderr, "[qwenimage] transformer/config.json: unsupported shape "
                        "(needs patch_size 1, causal_condition, axes summing to the head dim)\n");
        exit(1);
    }
}

#ifdef COLI_VULKAN
static void qic_plan(Dit *d);   /* qwenimage_chain.h: the blocks the device keeps */
#endif
static void dit_load(Dit *d, const char *model){
    if (d->loaded) return;
    char dir[2048]; snprintf(dir, sizeof dir, "%s/transformer", model);
    shards S; memset(&S, 0, sizeof S);
    st_init(&S, dir);
    double t0 = now_s();
    int D = d->dim;
    lin_load(&S, "img_in.weight", D, d->in_ch, 32, &d->img_in);
    lin_load(&S, "time_text_embed.timestep_embedder.linear_1.weight", D, 256, 32, &d->t1);
    lin_load(&S, "time_text_embed.timestep_embedder.linear_2.weight", D, D, 32, &d->t2);
    lin_load(&S, "modulation.1.weight", 4 * D, D, g_bits, &d->mod);
    lin_load(&S, "norm_out.linear.weight", D, D, 32, &d->norm_out);
    lin_load(&S, "proj_out.weight", d->in_ch, D, 32, &d->proj_out);
    lin_load(&S, "txt_in.in_layer.weight", D, d->ctx, g_bits, &d->txt1);
    lin_load(&S, "txt_in.out_layer.weight", D, D, g_bits, &d->txt2);
    d->txt_norm = vec_load(&S, "txt_in.text_norm.weight", d->ctx);
    d->B = calloc(d->layers, sizeof(DitBlock));
    size_t bytes = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(qi_load_threads()) reduction(+:bytes)
    for (int l = 0; l < d->layers; l++) {
        DitBlock *B = &d->B[l];
        char n[256];
#define BN(s) (snprintf(n, sizeof n, "transformer_blocks.%d.%s", l, s), n)
        lin_load(&S, BN("attn.to_q.weight"), D, D, g_bits, &B->q);
        lin_load(&S, BN("attn.to_k.weight"), D, D, g_bits, &B->k);
        lin_load(&S, BN("attn.to_v.weight"), D, D, g_bits, &B->v);
        lin_load(&S, BN("attn.to_out.0.weight"), D, D, g_bits, &B->o);
        lin_load(&S, BN("img_mlp.gate_layer.weight"), d->mlp, D, g_bits, &B->gate);
        lin_load(&S, BN("img_mlp.proj.weight"), d->mlp, D, g_bits, &B->proj);
        lin_load(&S, BN("img_mlp.out.weight"), D, d->mlp, g_bits, &B->out);
        B->q.act8 = B->k.act8 = B->v.act8 = B->o.act8 = B->gate.act8 = B->proj.act8 = B->out.act8 = 1;
        B->q.gpu = B->k.gpu = B->v.gpu = B->o.gpu = B->gate.gpu = B->proj.gpu = B->out.gpu = 1;
        B->nq = vec_load(&S, BN("attn.norm_q.weight"), d->hd);
        B->nk = vec_load(&S, BN("attn.norm_k.weight"), d->hd);
#undef BN
        bytes += lin_bytes(&B->q) + lin_bytes(&B->k) + lin_bytes(&B->v) + lin_bytes(&B->o) +
                 lin_bytes(&B->gate) + lin_bytes(&B->proj) + lin_bytes(&B->out);
    }
    st_destroy(&S);
    d->img_in.gpu = d->t1.gpu = d->t2.gpu = d->mod.gpu = d->norm_out.gpu = d->proj_out.gpu = 1;
    d->txt1.gpu = d->txt2.gpu = 1;
    d->loaded = 1;
    fprintf(stderr, "[qwenimage] transformer: %d blocks, %.2f GB resident, %.1f s\n",
            d->layers, (bytes + lin_bytes(&d->mod) + lin_bytes(&d->txt1) + lin_bytes(&d->txt2)) / 1e9,
            now_s() - t0);
#ifdef COLI_VULKAN
    /* after the DiT's weights, once: a missing device costs one line */
    if (!g_vk_tried) {
        g_vk_tried = 1; g_vk_ready = coli_vk_init_env("qwenimage");
        if (g_vk_ready) qic_plan(d);   /* before the prompt's prefix uploads anything */
    }
#endif
}

/* The sinusoidal embedding of the timestep, then the two linears. `t` is the
 * scheduler's timestep (sigma * 1000); the pipeline divides it by 1000 and the
 * embedding multiplies it back, so do the same float round trip. */
static void dit_temb(Dit *d, float t, float *temb){
    float tt = (t / 1000.f) * 1000.f;
    float e[256];
    const int half = 128;
    for (int i = 0; i < half; i++) {
        float f = expf((float)(-9.210340371976184) * (float)i / (float)half);  /* -ln(10000) */
        float a = tt * f;
        e[i] = cosf(a); e[half + i] = sinf(a);
    }
    float *h = fmalloc(d->dim);
    if (!qi_vk_linear(h, e, 1, &d->t1)) qi_gemm(h, e, 1, &d->t1.m, NULL);
    for (int i = 0; i < d->dim; i++) h[i] = silu(h[i]);
    if (!qi_vk_linear(temb, h, 1, &d->t2)) qi_gemm(temb, h, 1, &d->t2.m, NULL);
    free(h);
}
/* mod[4*dim] = [scale1 | gate1 | scale2 | gate2], outs[dim] = the final norm's scale */
static void dit_modulation(Dit *d, float t, float *mod, float *outs){
    float *temb = fmalloc(d->dim), *s = fmalloc(d->dim);
    dit_temb(d, t, temb);
    for (int i = 0; i < d->dim; i++) s[i] = silu(temb[i]);
    if (!qi_vk_linear(mod, s, 1, &d->mod)) qi_gemm(mod, s, 1, &d->mod.m, NULL);
    if (!qi_vk_linear(outs, s, 1, &d->norm_out)) qi_gemm(outs, s, 1, &d->norm_out.m, NULL);
    free(temb); free(s);
}

/* cos/sin for the three-axis RoPE: tokens x hd/2 complex frequencies. */
static void dit_rope_table(const Dit *d, const int *pos3, int T, float *cs, float *sn){
    int half = d->hd / 2;
    float *freq = fmalloc(half); int *axis = xmalloc(sizeof(int) * half);
    int j = 0;
    for (int a = 0; a < 3; a++)
        for (int i = 0; i < d->axes[a] / 2; i++, j++) {
            freq[j] = 1.f / powf(10000.f, (float)(2 * i) / (float)d->axes[a]);
            axis[j] = a;
        }
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int i = 0; i < half; i++) {
            float ang = (float)pos3[t * 3 + axis[i]] * freq[i];
            cs[(int64_t)t * half + i] = cosf(ang);
            sn[(int64_t)t * half + i] = sinf(ang);
        }
    free(freq); free(axis);
}
/* interleaved pairs (2i, 2i+1) rotated as complex numbers */
static void dit_rope_apply(float *x, int T, int heads, int hd, const float *cs, const float *sn){
    int half = hd / 2, D = heads * hd;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int h = 0; h < heads; h++) {
            float *r = x + (int64_t)t * D + (int64_t)h * hd;
            const float *c = cs + (int64_t)t * half, *s = sn + (int64_t)t * half;
            for (int i = 0; i < half; i++) {
                float a = r[2 * i], b = r[2 * i + 1];
                r[2 * i] = a * c[i] - b * s[i];
                r[2 * i + 1] = a * s[i] + b * c[i];
            }
        }
}

/* The prompt side of the DiT, computed once per prompt: per block, the keys and
 * values of the text tokens (after norm and RoPE). L is the number of rows;
 * pos is the position the RoPE has reached after them, which the target image's
 * frame axis starts from. They are equal for text alone; an image block of
 * h x w tokens advances pos by max(h, w), not by h * w (dit_prefix_edit). */
typedef struct { int L, pos; float **K, **V; unsigned gen; } Prefix;
static unsigned g_qi_gen;   /* every prefix and step layout a number of its own (the device chain's uploads) */
#ifdef COLI_VULKAN
static int qic_prefix_run(Dit *d, const float *x, int L, const int *qlim, const float *cs, const float *sn, Prefix *p);   /* qwenimage_chain.h */
#endif

static void prefix_free(Prefix *p, int layers){
    if (p->K) for (int l = 0; l < layers; l++) { free(p->K[l]); free(p->V[l]); }
    free(p->K); free(p->V); memset(p, 0, sizeof *p);
}

/* One block over T tokens. q/k/v are written into kbuf/vbuf at row koff (the
 * caller lays the prefix before the image tokens); attention runs over the
 * first ktotal rows. causal: -1 full, >=0 as in attention(); qlim, when not NULL,
 * is attention()'s per-query key count and replaces it. */
typedef struct { float *h, *q, *a, *g, *u; } DitScratch;

static void dit_block(Dit *d, DitBlock *B, float *x, int T, const float *mod,
                      float *kbuf, float *vbuf, int koff, int ktotal, int causal, const int *qlim,
                      const float *cs, const float *sn, DitScratch *w, int need_out){
    int D = d->dim;
    const float *scale1 = mod, *gate1 = mod + D, *scale2 = mod + 2 * D, *gate2 = mod + 3 * D;
    layernorm_mod(w->h, x, scale1, T, D, d->eps);
    float *k = kbuf + (int64_t)koff * D, *v = vbuf + (int64_t)koff * D;
    linear(w->q, w->h, T, &B->q); linear(k, w->h, T, &B->k); linear(v, w->h, T, &B->v);
    rmsnorm_rows(w->q, w->q, B->nq, T * d->heads, d->hd, d->eps, 0);
    rmsnorm_rows(k, k, B->nk, T * d->heads, d->hd, d->eps, 0);
    dit_rope_apply(w->q, T, d->heads, d->hd, cs, sn);
    dit_rope_apply(k, T, d->heads, d->hd, cs, sn);
    if (!need_out) return;
    attention(w->a, D, w->q, D, T, kbuf, vbuf, D, ktotal, d->heads, d->heads, d->hd, causal, qlim);
    linear(w->h, w->a, T, &B->o);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int i = 0; i < D; i++) x[(int64_t)t * D + i] += tanhf(gate1[i]) * w->h[(int64_t)t * D + i];
    layernorm_mod(w->h, x, scale2, T, D, d->eps);
    linear(w->g, w->h, T, &B->gate); linear(w->u, w->h, T, &B->proj);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)T * d->mlp; i++) w->g[i] = silu(w->g[i]) * w->u[i];
    linear(w->h, w->g, T, &B->out);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int i = 0; i < D; i++) x[(int64_t)t * D + i] += tanhf(gate2[i]) * w->h[(int64_t)t * D + i];
}

static void scratch_alloc(DitScratch *w, const Dit *d, int T){
    w->h = fmalloc((size_t)T * d->dim); w->q = fmalloc((size_t)T * d->dim); w->a = fmalloc((size_t)T * d->dim);
    w->g = fmalloc((size_t)T * d->mlp); w->u = fmalloc((size_t)T * d->mlp);
}
static void scratch_free(DitScratch *w){ free(w->h); free(w->q); free(w->a); free(w->g); free(w->u); }

/* txt_in: emb[L][ctx] -> [L][dim], the text embedder (RMS norm, linear, GELU, linear) */
static float *dit_txt_in(Dit *d, const float *emb, int L){
    int D = d->dim;
    float *n = fmalloc((size_t)L * d->ctx), *x = fmalloc((size_t)L * D);
    rmsnorm_rows(n, emb, d->txt_norm, L, d->ctx, d->eps, 1);
    linear(x, n, L, &d->txt1);
    for (int64_t i = 0; i < (int64_t)L * D; i++) x[i] = gelu_tanh(x[i]);
    free(n);
    float *y = fmalloc((size_t)L * D);
    linear(y, x, L, &d->txt2);
    free(x);
    return y;
}

/* The blocks over an embedded prefix x[L][dim] (consumed), modulated from t = 0 as the
 * pipeline does for every token that is not the target's: pos3 gives each row its
 * (frame, height, width) position, qlim (NULL = causal) each row's count of visible
 * keys, pos_after the position the RoPE has reached. cs_out/sn_out, when not NULL,
 * receive the RoPE table [L][hd/2]. */
static void dit_prefix_run(Dit *d, float *x, int L, const int *pos3, const int *qlim, int pos_after,
                           Prefix *p, float *cs_out, float *sn_out){
    int D = d->dim;
    float *mod = fmalloc(4 * (size_t)D), *outs = fmalloc(D);
    dit_modulation(d, 0.f, mod, outs);
    float *cs = fmalloc((size_t)L * d->hd / 2), *sn = fmalloc((size_t)L * d->hd / 2);
    dit_rope_table(d, pos3, L, cs, sn);
    if (cs_out) memcpy(cs_out, cs, (size_t)L * d->hd / 2 * 4);
    if (sn_out) memcpy(sn_out, sn, (size_t)L * d->hd / 2 * 4);
    p->L = L; p->pos = pos_after; p->gen = ++g_qi_gen;
    p->K = calloc(d->layers, sizeof(float *)); p->V = calloc(d->layers, sizeof(float *));
#ifdef COLI_VULKAN
    /* the blocks on the device when the chain takes them (qwenimage_chain.h): the same keys and values, to rounding */
    if (qic_prefix_run(d, x, L, qlim, cs, sn, p)) { free(x); free(mod); free(outs); free(cs); free(sn); return; }
#endif
    DitScratch w; scratch_alloc(&w, d, L);
    for (int l = 0; l < d->layers; l++) {
        p->K[l] = fmalloc((size_t)L * D); p->V[l] = fmalloc((size_t)L * D);
        /* the last block's output is never read: only its keys and values are */
        dit_block(d, &d->B[l], x, L, mod, p->K[l], p->V[l], 0, L, 0, qlim, cs, sn, &w, l + 1 < d->layers);
    }
    scratch_free(&w);
    free(x); free(mod); free(outs); free(cs); free(sn);
}

/* emb[L][ctx] (the text encoder's output after drop_idx) -> per-block K/V of the prefix. */
static void dit_prefix(Dit *d, const float *emb, int L, Prefix *p, float *txt_out /* optional [L][dim] */){
    float *x = dit_txt_in(d, emb, L);
    if (txt_out) memcpy(txt_out, x, (size_t)L * d->dim * 4);
    int *pos = xmalloc(sizeof(int) * 3 * L);
    for (int t = 0; t < L; t++) pos[3 * t] = pos[3 * t + 1] = pos[3 * t + 2] = t;
    dit_prefix_run(d, x, L, pos, NULL, L, p, NULL, NULL);
    free(pos);
}

/* The prefix of an edit: the vision-language sequence with the reference images in it.
 *   emb[Lv][ctx]   the VLM's hidden states after drop_idx
 *   img_mask[Lv]   nonzero at the <|image_pad|> slots; each stands for 2x2 latent tokens
 *   sh[i] = {h, w} the i-th reference's latent grid in tokens; ref_lat holds every
 *                  reference's tokens (raster order, [h*w][in_ch]) back to back
 * The sequence is the VLM's with every slot expanded to four rows; the reference latents
 * (through img_in) fill the image rows in order and txt_in of the hidden states fills the
 * rest. Rows attend causally, except that each image block, counted from the shapes (two
 * adjacent images stay two blocks), sees all of itself. RoPE: text advances one position
 * shared by the three axes; an image block freezes the frame axis at the position reached
 * and centres its height/width grid on zero, then advances by max(h, w).
 * Returns 0, or -1 with msg if the mask and the shapes disagree. */
static int dit_prefix_edit(Dit *d, const float *emb, int Lv, const unsigned char *img_mask,
                           int nref, const int (*sh)[2], const float *ref_lat, Prefix *p,
                           float *cs_out, float *sn_out, char *msg, size_t msgn){
    int D = d->dim, S = 0, nimg = 0;
    for (int v = 0; v < Lv; v++) S += img_mask[v] != 0;
    for (int i = 0; i < nref; i++) {
        if (sh[i][0] <= 0 || sh[i][1] <= 0) { snprintf(msg, msgn, "reference %d has an empty grid", i); return -1; }
        nimg += sh[i][0] * sh[i][1];
    }
    if (4 * S != nimg) {
        snprintf(msg, msgn, "%d image slots stand for %d latent tokens, the references have %d", S, 4 * S, nimg);
        return -1;
    }
    const int Lp = Lv + 3 * S, nt = Lv - S;
    unsigned char *isimg = xmalloc(Lp);
    float *gather = fmalloc((size_t)(nt ? nt : 1) * d->ctx);
    for (int v = 0, t = 0, r = 0; v < Lv; v++) {
        if (img_mask[v]) { memset(isimg + t, 1, 4); t += 4; }
        else { isimg[t++] = 0; memcpy(gather + (size_t)r++ * d->ctx, emb + (size_t)v * d->ctx, (size_t)d->ctx * 4); }
    }
    float *xt = nt ? dit_txt_in(d, gather, nt) : NULL, *xi = fmalloc((size_t)(nimg ? nimg : 1) * D);
    free(gather);
    if (nimg) linear(xi, ref_lat, nimg, &d->img_in);

    int *pos3 = xmalloc(sizeof(int) * 3 * (size_t)Lp), *qlim = xmalloc(sizeof(int) * (size_t)Lp);
    int cursor = 0, position = 0, rc = 0;
    for (int b = 0; b < nref && !rc; b++) {
        const int h = sh[b][0], w = sh[b][1];
        int start = cursor;
        while (start < Lp && !isimg[start]) start++;
        if (start + h * w > Lp) { snprintf(msg, msgn, "reference %d does not fit the image slots", b); rc = -1; break; }
        for (int t = start; t < start + h * w; t++)
            if (!isimg[t]) { snprintf(msg, msgn, "reference %d is split by text", b); rc = -1; break; }
        if (rc) break;
        for (int t = cursor; t < start; t++, position++) {
            pos3[3 * t] = pos3[3 * t + 1] = pos3[3 * t + 2] = position;
            qlim[t] = t + 1;
        }
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const int t = start + y * w + x;
                pos3[3 * t] = position;
                pos3[3 * t + 1] = y - (h - h / 2);
                pos3[3 * t + 2] = x - (w - w / 2);
                qlim[t] = start + h * w;
            }
        position += h > w ? h : w;
        cursor = start + h * w;
    }
    for (int t = cursor; t < Lp && !rc; t++, position++) {
        pos3[3 * t] = pos3[3 * t + 1] = pos3[3 * t + 2] = position;
        qlim[t] = t + 1;
    }
    if (!rc) {
        float *x = fmalloc((size_t)Lp * D);
        for (int t = 0, r = 0, k = 0; t < Lp; t++)
            memcpy(x + (size_t)t * D, isimg[t] ? xi + (size_t)k++ * D : xt + (size_t)r++ * D, (size_t)D * 4);
        dit_prefix_run(d, x, Lp, pos3, qlim, position, p, cs_out, sn_out);
    }
    free(isimg); free(xt); free(xi); free(pos3); free(qlim);
    return rc;
}

/* noise_pred[N][in_ch] for the image tokens at timestep t. */
typedef struct { float *kbuf, *vbuf, *cs, *sn, *x; DitScratch w; int N; unsigned gen; } DitStep;

static void dit_step_init(DitStep *s, Dit *d, const Prefix *p, int gh, int gw){
    int N = gh * gw, T = p->L + N;
    s->N = N; s->gen = ++g_qi_gen;
    s->kbuf = fmalloc((size_t)T * d->dim); s->vbuf = fmalloc((size_t)T * d->dim);
    s->cs = fmalloc((size_t)N * d->hd / 2); s->sn = fmalloc((size_t)N * d->hd / 2);
    s->x = fmalloc((size_t)N * d->dim);
    scratch_alloc(&s->w, d, N);
    /* image tokens: frame = the position after the text, height and width centred on zero */
    int *pos = xmalloc(sizeof(int) * 3 * N);
    for (int y = 0; y < gh; y++)
        for (int xx = 0; xx < gw; xx++) {
            int t = y * gw + xx;
            pos[3 * t] = p->pos;
            pos[3 * t + 1] = y - (gh - gh / 2);
            pos[3 * t + 2] = xx - (gw - gw / 2);
        }
    dit_rope_table(d, pos, N, s->cs, s->sn);
    free(pos);
}
static void dit_step_free(DitStep *s){
    free(s->kbuf); free(s->vbuf); free(s->cs); free(s->sn); free(s->x); scratch_free(&s->w);
}

#ifdef COLI_VULKAN
#include "qwenimage_chain.h"   /* COLI_VK_CHAIN: every block of a step on the device */
#ifdef QI_HAVE_VAE
#include "qwenimage_vae_vk.h"  /* and the VAE decoder after it */
#endif
#endif
#ifdef QI_HAVE_VAE
/* The VAE decode: on the device when the transformer's chain runs, else (or when the
 * device's decode fails) the CPU's. */
static int qi_vae_decode(QiVae *v, const float *z, int h, int w, uint8_t *rgba, float *out_f){
#ifdef COLI_VULKAN
    if (g_qic_on > 0 && !g_qic.failed && !g_qic.streamed && qvv_decode(v, z, h, w, rgba, out_f) == 0) return 0;
#endif
    return qiv_decode(v, z, h, w, rgba, out_f);
}
#endif
static void dit_forward(Dit *d, const Prefix *p, DitStep *s, const float *lat, float t, float *out){
#ifdef COLI_VULKAN
    if (qic_forward(d, p, s, lat, t, out)) return;
#endif
    int D = d->dim, N = s->N, L = p->L;
    float *mod = fmalloc(4 * (size_t)D), *outs = fmalloc(D);
    dit_modulation(d, t, mod, outs);
    linear(s->x, lat, N, &d->img_in);
    for (int l = 0; l < d->layers; l++) {
        memcpy(s->kbuf, p->K[l], (size_t)L * D * 4);
        memcpy(s->vbuf, p->V[l], (size_t)L * D * 4);
        dit_block(d, &d->B[l], s->x, N, mod, s->kbuf, s->vbuf, L, L + N, -1, NULL, s->cs, s->sn, &s->w, 1);
    }
    layernorm_mod(s->w.h, s->x, outs, N, D, d->eps);
    linear(out, s->w.h, N, &d->proj_out);
    free(mod); free(outs);
}

/* ---- scheduler ------------------------------------------------------------- */

typedef struct { double base_seq, max_seq, base_shift, max_shift, shift_terminal; int dynamic, exponential; } Sched;

static void sched_config(Sched *s, const char *model){
    char dir[2048]; snprintf(dir, sizeof dir, "%s/scheduler", model);
    char *arena = NULL;
    jval *c = read_json(dir, "scheduler_config.json", &arena);
    s->base_seq = jnum(c, "base_image_seq_len", 256);
    s->max_seq = jnum(c, "max_image_seq_len", 4096);
    s->base_shift = jnum(c, "base_shift", 0.5);
    s->max_shift = jnum(c, "max_shift", 1.15);
    jval *st = json_get(c, "shift_terminal");
    s->shift_terminal = st && st->t == J_NUM ? st->num : 0;
    s->dynamic = jbool(c, "use_dynamic_shifting", 1);
    jval *ty = json_get(c, "time_shift_type");
    s->exponential = !(ty && ty->t == J_STR && !strcmp(ty->str, "linear"));
    int shift_one = jnum(c, "shift", 1.0) == 1.0;
    int odd = jbool(c, "use_karras_sigmas", 0) || jbool(c, "use_exponential_sigmas", 0) ||
              jbool(c, "use_beta_sigmas", 0) || jbool(c, "invert_sigmas", 0) || jbool(c, "stochastic_sampling", 0);
    json_free(c); free(arena);
    if (!s->dynamic || odd || !shift_one) {
        fprintf(stderr, "[qwenimage] scheduler_config.json: only the dynamic-shift Euler schedule is implemented\n");
        exit(1);
    }
}

/* sig[steps+1] (last = 0) and ts[steps] = sig * 1000, float math like numpy's
 * float32 arrays in the pipeline. */
static void sched_sigmas(const Sched *s, int steps, int seq_len, float *sig, float *ts, double *mu_out){
    double m = (s->max_shift - s->base_shift) / (s->max_seq - s->base_seq);
    double mu = seq_len * m + (s->base_shift - m * s->base_seq);
    float e = (float)exp(mu);
    for (int i = 0; i < steps; i++) {
        double lin = steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * i / (steps - 1);
        float t = (float)lin;
        sig[i] = s->exponential ? e / (e + (1.f / t - 1.f)) : (float)mu / ((float)mu + (1.f / t - 1.f));
    }
    if (s->shift_terminal > 0) {
        float scale = (1.f - sig[steps - 1]) / (float)(1.0 - s->shift_terminal);
        for (int i = 0; i < steps; i++) sig[i] = 1.f - (1.f - sig[i]) / scale;
    }
    sig[steps] = 0.f;
    for (int i = 0; i < steps; i++) ts[i] = sig[i] * 1000.f;
    if (mu_out) *mu_out = mu;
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

/* ---- the pipeline ------------------------------------------------------------ */

typedef struct {
    char model[2048];
    Te te; Dit dit; Sched sch;
#ifdef QI_HAVE_VAE
    QiVae *vae;
#endif
    QiVit vit;      /* the vision tower of an edit; configured and loaded when one comes */
#ifdef QI_HAVE_VAE
    QiVaeEnc *vae_enc;
#endif
    int te_resident;
    /* the last prompt's prefix: a new seed for the same prompt skips the text
     * encoder and the prefix pass entirely */
    char *last_prompt; Prefix prefix;
} Engine;

typedef struct { const char *id; int (*cancelled)(const char *id); int preview; } Progress;

#include "qwenimage_preview.h"   /* QI_PREVIEW_RGB: the fitted latent -> RGB map */

/* The picture as it stands after a step: the flow-matching estimate of the clean
 * latent (x0 = x_t - sigma * v) through a linear latent -> RGB map, one pixel per
 * latent pixel. 64x3 multiply-adds per token: free next to a DiT step. */
static void json_escape_out(const char *s);
static void send_error(const char *id, const char *m);

static void emit_preview(const Progress *pg, int step, const float *lat, const float *v, float sigma,
                         int gh, int gw, int C){
    if (!pg || !pg->id || !pg->preview || C != 64) return;
    size_t n = (size_t)gh * gw * 3;
    uint8_t *rgb = xmalloc(n);
    for (int t = 0; t < gh * gw; t++) {
        const float *x = lat + (int64_t)t * C, *u = v + (int64_t)t * C;
        for (int c = 0; c < 3; c++) {
            float a = QI_PREVIEW_RGB[64][c];
            for (int k = 0; k < 64; k++) a += (x[k] - sigma * u[k]) * QI_PREVIEW_RGB[k][c];
            a = a * 255.f + 0.5f;
            rgb[t * 3 + c] = a < 0 ? 0 : a > 255 ? 255 : (uint8_t)a;
        }
    }
    printf("PREVIEW {\"id\":\""); json_escape_out(pg->id);
    printf("\",\"step\":%d,\"width\":%d,\"height\":%d,\"channels\":3,\"bytes\":%zu}\n", step, gw, gh, n);
    fwrite(rgb, 1, n, stdout);
    putchar('\n');
    fflush(stdout);
    free(rgb);
}

static void emit_progress(const Progress *pg, const char *stage, int step, int steps, double t0){
    if (!pg || !pg->id) return;
    printf("PROGRESS {\"id\":\""); json_escape_out(pg->id);
    printf("\",\"stage\":\"%s\",\"step\":%d,\"steps\":%d,\"elapsed\":%.2f}\n", stage, step, steps, now_s() - t0);
    fflush(stdout);
}

static void engine_init(Engine *e, const char *model){
    memset(e, 0, sizeof *e);
    snprintf(e->model, sizeof e->model, "%s", model);
    te_config(&e->te, model);
    dit_config(&e->dit, model);
    sched_config(&e->sch, model);
    te_tokenizer(&e->te, model);
    if (e->te.hidden != e->dit.ctx) {
        fprintf(stderr, "[qwenimage] text encoder hidden %d != transformer context %d\n", e->te.hidden, e->dit.ctx);
        exit(1);
    }
    /* The VAE is loaded only when the first image is decoded; its geometry is
     * checked now, so a VAE that does not fit the DiT (latent channels, 16x
     * upsampling, which the image buffers are sized from) fails at start-up
     * and not after a whole denoise. */
    char dir[2100]; snprintf(dir, sizeof dir, "%s/vae", model);
    char *arena = NULL;
    jval *v = read_json(dir, "config.json", &arena);
    jval *dm = json_get(v, "dim_mult");
    int zdim = (int)jnum(v, "z_dim", 0), ok = dm && dm->t == J_ARR && dm->len >= 1 && dm->len <= 8;
    for (int i = 0; ok && i < dm->len; i++) ok = dm->kids[i]->t == J_NUM && dm->kids[i]->num >= 1;
    int scale = ok ? 1 << (dm->len - 1) : 0;
    json_free(v); free(arena);
    if (!ok || scale != 16 || zdim != e->dit.in_ch) {
        fprintf(stderr, "[qwenimage] vae/config.json: z_dim %d and a %dx upsampling do not fit the transformer "
                        "(%d latent channels, 16x)\n", zdim, scale, e->dit.in_ch);
        exit(1);
    }
}

#ifdef QI_HAVE_VAE
/* qiv_load plus the same geometry check, against the weights actually loaded. */
static QiVae *engine_vae(Engine *e, char *msg, size_t msgn){
    char dir[2100]; snprintf(dir, sizeof dir, "%s/vae", e->model);
    QiVae *v = qiv_load(dir);
    if (!v) { snprintf(msg, msgn, "cannot load the VAE"); return NULL; }
    if (v->scale != 16 || v->z_dim != e->dit.in_ch) {
        snprintf(msg, msgn, "the VAE (z_dim %d, %dx) does not fit the transformer (%d channels, 16x)",
                 v->z_dim, v->scale, e->dit.in_ch);
        qiv_free(v);
        return NULL;
    }
    return v;
}
#endif

/* The prompt's prefix, cached for the next request with the same prompt. */
/* Prompt tokens, template included. Attention over the prompt keeps a full
 * score matrix, so an unbounded prompt is an unbounded allocation (40000 digits,
 * one token each, took 6.4 GB on the tiny model); the pipeline's own prompts
 * are a few dozen tokens. */
#define QI_MAX_PROMPT_TOKENS 1024

static int engine_prefix(Engine *e, const char *prompt, float **emb_out, int *L_out, char *msg, size_t msgn){
    if (e->last_prompt && !strcmp(e->last_prompt, prompt) && e->prefix.K && !emb_out) {
        *L_out = e->prefix.L; return 1;
    }
    prefix_free(&e->prefix, e->dit.layers);
    free(e->last_prompt); e->last_prompt = NULL;
    int n, drop;
    int *ids = te_encode_prompt(&e->te, prompt, &n, &drop);
    if (n <= drop) { snprintf(msg, msgn, "empty prompt"); free(ids); return -1; }
    if (n > QI_MAX_PROMPT_TOKENS) {
        snprintf(msg, msgn, "prompt too long: %d tokens, the limit is %d", n, QI_MAX_PROMPT_TOKENS);
        free(ids); return -1;
    }
    te_load(&e->te, e->model);
    float *h = te_forward(&e->te, ids, n);
    free(ids);
    if (!e->te_resident) te_unload(&e->te);
    int L = n - drop;
    float *emb = fmalloc((size_t)L * e->te.hidden);
    memcpy(emb, h + (int64_t)drop * e->te.hidden, (size_t)L * e->te.hidden * 4);
    free(h);
    dit_load(&e->dit, e->model);
    dit_prefix(&e->dit, emb, L, &e->prefix, NULL);
    if (emb_out) *emb_out = emb; else free(emb);
    e->last_prompt = strdup(prompt);
    *L_out = L;
    return 0;
}

static int check_size(int w, int h, int steps, char *msg, size_t n);

/* Everything after the prefix, shared by a plain prompt and an edit: noise (or lat_init, the oracle's own),
 * the denoising loop against e->prefix, and the decode. rgba is [height][width][4]. lat_out, when not
 * NULL, receives the final latents [gh*gw][C]. t0/t1: when the request started / the prefix was done. */
static int engine_sample(Engine *e, int width, int height, int steps, uint64_t seed, const float *lat_init,
                         uint8_t *rgba, double timings[3], const Progress *pg, double t0, double t1,
                         float *lat_out, char *msg, size_t msgn){
    int gh = height / 16, gw = width / 16, N = gh * gw, C = e->dit.in_ch;
    float *lat = fmalloc((size_t)N * C), *np = fmalloc((size_t)N * C);
    if (lat_init) memcpy(lat, lat_init, (size_t)N * C * 4); else randn(lat, (size_t)N * C, seed);
    float *sig = fmalloc(steps + 1), *ts = fmalloc(steps);
    sched_sigmas(&e->sch, steps, N, sig, ts, NULL);
    DitStep s; dit_step_init(&s, &e->dit, &e->prefix, gh, gw);
    int rc = 0;
    for (int i = 0; i < steps; i++) {
        emit_progress(pg, "denoise", i, steps, t0);
        if (pg && pg->cancelled && pg->cancelled(pg->id)) { snprintf(msg, msgn, "cancelled"); rc = -1; break; }
        double ts0 = now_s();
        g_t_lin = g_t_att = 0;
        dit_forward(&e->dit, &e->prefix, &s, lat, ts[i], np);
        emit_preview(pg, i + 1, lat, np, sig[i], gh, gw, C);
        float dt = sig[i + 1] - sig[i];
        for (int64_t k = 0; k < (int64_t)N * C; k++) lat[k] += dt * np[k];
        double tstep = now_s() - ts0;
        fprintf(stderr, "[qwenimage] step %d/%d  t=%.1f  %.2f s", i + 1, steps, ts[i], tstep);
        if (g_prof) fprintf(stderr, "  (linears %.2f, attention %.2f, rest %.2f)", g_t_lin, g_t_att, tstep - g_t_lin - g_t_att);
        fputc('\n', stderr);
    }
    dit_step_free(&s);
    double t2 = now_s();
    if (rc == 0) {
        emit_progress(pg, "decode", steps, steps, t0);
#ifdef QI_HAVE_VAE
        if (!e->vae && !(e->vae = engine_vae(e, msg, msgn))) rc = -1;
        if (rc == 0 && qi_vae_decode(e->vae, lat, gh, gw, rgba, NULL) != 0) { snprintf(msg, msgn, "VAE decode failed"); rc = -1; }
#else
        /* no VAE compiled in: show the first three latent channels, stretched */
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                const float *z = lat + ((int64_t)(y / 16) * gw + x / 16) * C;
                uint8_t *o = rgba + ((int64_t)y * width + x) * 4;
                for (int c = 0; c < 3; c++) { float v = 128.f + 40.f * z[c]; o[c] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }
                o[3] = 255;
            }
#endif
    }
    double t3 = now_s();
    if (timings) { timings[0] = t1 - t0; timings[1] = t2 - t1; timings[2] = t3 - t2; }
    if (lat_out && rc == 0) memcpy(lat_out, lat, (size_t)N * C * 4);
    free(lat); free(np); free(sig); free(ts);
    return rc;
}

/* Generates one image. rgba is [height][width][4]. Returns 0, or -1 with msg. */
static int engine_generate(Engine *e, const char *prompt, int width, int height, int steps, uint64_t seed,
                           uint8_t *rgba, double timings[3], const Progress *pg, char *msg, size_t msgn){
    double t0 = now_s();
    emit_progress(pg, "encode", 0, steps, t0);
    int L;
    if (engine_prefix(e, prompt, NULL, &L, msg, msgn) < 0) return -1;
    return engine_sample(e, width, height, steps, seed, NULL, rgba, timings, pg, t0, now_s(), NULL, msg, msgn);
}

#ifdef QI_HAVE_VAE
/* ---- editing: reference pictures -------------------------------------------- */

#define QI_MAX_EDIT_SRC 4            /* pictures per request */
#define QI_MAX_SRC_SIDE 4096         /* a source's side, before it is resized */
#define QI_EDIT_REF_RES 768          /* default reference resolution (the pipeline's output_resolution is 1024) */
#define QI_EDIT_REF_RES_MIN 384
#define QI_EDIT_REF_RES_MAX 1024
/* Every prefix row keeps a key and a value per block (1 MiB a row on the real model), so the rows are bounded:
 * the prompt plus the reference pictures' latent tokens. */
#define QI_MAX_EDIT_ROWS 8192

/* Whether this checkpoint can edit: a vision tower the engine reads, the M-RoPE layout, the image token, and
 * the VAE's encoder weights. What the READY frame reports and the gateway checks. */
static int engine_can_edit(Engine *e){
    QiVit probe;
    if (qivt_config(&probe, e->model, 0) != 0 || !e->te.mrope_ok || e->te.image_pad < 0) return 0;
    if (probe.out_hidden != e->te.hidden) return 0;
    char dir[2100]; snprintf(dir, sizeof dir, "%s/vae", e->model);
    shards S; memset(&S, 0, sizeof S);
    st_init(&S, dir);
    int ok = st_find(&S, "encoder.conv_in.weight") != NULL;
    st_destroy(&S);
    return ok;
}

/* The prefix of an edit, built into e->prefix: the pictures resized as the pipeline does, through the
 * vision tower and the text encoder together, through the VAE encoder, and into the DiT. src[i] is RGBA at
 * its own size. Returns 0, or -1 with msg. */
static int engine_edit_prefix(Engine *e, const char *prompt, const EditPic *src, int nsrc, int ref_res,
                              char *msg, size_t msgn){
    if (nsrc < 1 || nsrc > QI_MAX_EDIT_SRC) { snprintf(msg, msgn, "1 to %d pictures (got %d)", QI_MAX_EDIT_SRC, nsrc); return -1; }
    if (ref_res < QI_EDIT_REF_RES_MIN || ref_res > QI_EDIT_REF_RES_MAX) {
        snprintf(msg, msgn, "ref_resolution must be between %d and %d (got %d)", QI_EDIT_REF_RES_MIN, QI_EDIT_REF_RES_MAX, ref_res);
        return -1;
    }
    prefix_free(&e->prefix, e->dit.layers);
    free(e->last_prompt); e->last_prompt = NULL;      /* the cached prompt prefix is gone: this one is not a plain prompt's */
    EditPic pic[QI_MAX_EDIT_SRC]; uint8_t *buf[QI_MAX_EDIT_SRC] = {0};
    int (*sh)[2] = xmalloc(sizeof(int[2]) * nsrc), rc = -1, rows = 0, Lv = 0;
    float *ref = NULL, *emb = NULL; uint8_t *mask = NULL;
    for (int i = 0; i < nsrc; i++) {
        int w, h;
        if (src[i].w < 1 || src[i].h < 1 || src[i].w > QI_MAX_SRC_SIDE || src[i].h > QI_MAX_SRC_SIDE ||
            qir_calc_dims((double)ref_res * ref_res, src[i].w, src[i].h, &w, &h) != 0) {
            snprintf(msg, msgn, "picture %d is %dx%d: each side must be 1 to %d pixels, and the picture not so long and thin "
                     "that a side rounds to nothing at this ref_resolution", i + 1, src[i].w, src[i].h, QI_MAX_SRC_SIDE);
            goto out;
        }
        buf[i] = xmalloc((size_t)w * h * 4);
        if (qir_resize_rgba(src[i].rgba, src[i].w, src[i].h, buf[i], w, h)) { snprintf(msg, msgn, "out of memory resizing picture %d", i + 1); goto out; }
        pic[i] = (EditPic){ buf[i], w, h };
        sh[i][0] = h / 16; sh[i][1] = w / 16;
        rows += sh[i][0] * sh[i][1];
        fprintf(stderr, "[qwenimage] picture %d: %dx%d -> %dx%d\n", i + 1, src[i].w, src[i].h, w, h);
    }
    if (rows > QI_MAX_EDIT_ROWS - QI_MAX_PROMPT_TOKENS) {
        snprintf(msg, msgn, "the pictures make %d reference tokens, the limit is %d: lower ref_resolution or send fewer pictures",
                 rows, QI_MAX_EDIT_ROWS - QI_MAX_PROMPT_TOKENS);
        goto out;
    }
    /* the language model and the vision tower, together */
    if (!e->vit.loaded && qivt_config(&e->vit, e->model, 0) != 0) { snprintf(msg, msgn, "this checkpoint's vision tower is not one the engine reads"); goto out; }
    qivt_load(&e->vit, e->model);
    te_load(&e->te, e->model);
    emb = te_encode_edit(&e->te, &e->vit, prompt, pic, nsrc, &Lv, &mask, msg, msgn);
    if (!e->te_resident) qivt_free(&e->vit);      /* a server keeps it (1.1 GB, and its copy on the device): a load from disk is 0.5 s an edit */
    if (!e->te_resident) te_unload(&e->te);
    if (!emb) goto out;
    {
        int slots = 0; for (int v = 0; v < Lv; v++) slots += mask[v] != 0;
        if (Lv - slots > QI_MAX_PROMPT_TOKENS) { snprintf(msg, msgn, "prompt too long: %d tokens, the limit is %d", Lv - slots, QI_MAX_PROMPT_TOKENS); goto out; }
    }
    /* the pictures through the VAE encoder: their latents are the DiT's reference tokens */
    double t_ve = now_s();
    if (!e->vae_enc) {
        char dir[2100]; snprintf(dir, sizeof dir, "%s/vae", e->model);
        e->vae_enc = qive_load(dir);
        if (!e->vae_enc) { snprintf(msg, msgn, "cannot load the VAE encoder"); goto out; }
        if (e->vae_enc->scale != 16 || e->vae_enc->z_dim != e->dit.in_ch) {
            snprintf(msg, msgn, "the VAE encoder (z_dim %d, %dx) does not fit the transformer", e->vae_enc->z_dim, e->vae_enc->scale);
            qive_free(e->vae_enc); e->vae_enc = NULL; goto out;
        }
    }
    ref = fmalloc((size_t)rows * e->dit.in_ch);
    for (int i = 0, off = 0; i < nsrc; i++) {
        if (qive_encode(e->vae_enc, pic[i].rgba, pic[i].h, pic[i].w, ref + (size_t)off * e->dit.in_ch) != 0) {
            snprintf(msg, msgn, "VAE encode failed for picture %d", i + 1); goto out; }
        off += sh[i][0] * sh[i][1];
    }
    double t_dp = now_s();
    fprintf(stderr, "[qwenimage] edit encode: VAE encoder %.2f s\n", t_dp - t_ve);
    dit_load(&e->dit, e->model);
    if (dit_prefix_edit(&e->dit, emb, Lv, mask, nsrc, (const int (*)[2])sh, ref, &e->prefix, NULL, NULL, msg, msgn) != 0) goto out;
    fprintf(stderr, "[qwenimage] edit encode: reference prefix through the DiT %.2f s (%d rows)\n", now_s() - t_dp, rows);
    rc = 0;
out:
    for (int i = 0; i < nsrc; i++) free(buf[i]);
    free(sh); free(ref); free(emb); free(mask);
    return rc;
}

/* Edits: the prompt as an instruction about the pictures. width/height 0: the pipeline's default, the last
 * picture's aspect at ref_res^2 pixels; the size used comes back through *width and *height. rgba holds
 * cap bytes. */
static int engine_edit(Engine *e, const char *prompt, const EditPic *src, int nsrc, int ref_res, int *width, int *height,
                       int steps, uint64_t seed, const float *lat_init, uint8_t *rgba, size_t cap,
                       double timings[3], const Progress *pg, float *lat_out, char *msg, size_t msgn){
    double t0 = now_s();
    if (*width == 0 || *height == 0) {
        if (nsrc < 1 || qir_calc_dims((double)ref_res * ref_res, src[nsrc - 1].w, src[nsrc - 1].h, width, height) != 0) {
            snprintf(msg, msgn, "cannot derive an output size from the last picture"); return -1; }
    }
    if (check_size(*width, *height, steps, msg, msgn)) return -1;
    if ((size_t)*width * *height * 4 > cap) { snprintf(msg, msgn, "output buffer too small"); return -1; }
    emit_progress(pg, "encode", 0, steps, t0);
    if (engine_edit_prefix(e, prompt, src, nsrc, ref_res, msg, msgn) != 0) return -1;
    int rc = engine_sample(e, *width, *height, steps, seed, lat_init, rgba, timings, pg, t0, now_s(), lat_out, msg, msgn);
    prefix_free(&e->prefix, e->dit.layers);      /* gigabytes of keys and values that no later request can reuse */
    return rc;
}
#endif

static int check_size(int w, int h, int steps, char *msg, size_t n){
    if (w < 256 || h < 256 || w > 2048 || h > 2048 || w % 32 || h % 32) {
        snprintf(msg, n, "width and height must be multiples of 32 between 256 and 2048 (got %dx%d)", w, h);
        return -1;
    }
    /* One step is refused, as the reference would give NaN: with shift_terminal
     * the schedule's last sigma is also its first, and the stretch divides by
     * 1 - sigma = 0 (diffusers' stretch_shift_to_terminal does the same). */
    if (steps < 2 || steps > 200) { snprintf(msg, n, "steps must be between 2 and 200 (got %d)", steps); return -1; }
    return 0;
}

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
            if (!grown) { fprintf(stderr, "[qwenimage] out of memory reading stdin\n"); exit(1); }
            g_in = grown; g_in_cap = cap;
        }
        ssize_t r = read(0, g_in + g_in_n, g_in_cap - g_in_n);
        if (r <= 0) return NULL;
        g_in_n += (size_t)r;
    }
}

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

/* Standard base64 with padding, nothing else allowed (no whitespace, no URL alphabet): the pictures come from
 * the gateway, which writes exactly this. Returns the decoded size, or -1 when the text is malformed or does
 * not decode to at most cap bytes. */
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

static void send_image(const char *id, int w, int h, uint64_t seed, int steps, const double tm[3], const uint8_t *rgba){
    printf("IMAGE {\"id\":\""); json_escape_out(id);
    printf("\",\"width\":%d,\"height\":%d,\"channels\":4,\"bytes\":%lld,\"seed\":%llu,\"steps\":%d,"
           "\"timings\":{\"encode\":%.2f,\"denoise\":%.2f,\"decode\":%.2f}}\n",
           w, h, (long long)w * h * 4, (unsigned long long)seed, steps, tm[0], tm[1], tm[2]);
    fwrite(rgba, 1, (size_t)w * h * 4, stdout);
    putchar('\n');
    fflush(stdout);
}

#ifdef QI_HAVE_VAE
/* GEN with "images": [{"width", "height", "data": base64 of RGBA bytes}, ...] (1 to QI_MAX_EDIT_SRC),
 * optional "ref_resolution", "width"/"height" (default: derived from the last picture). Always answers. */
static void serve_edit(Engine *e, jval *j, const char *id, const char *prompt, int dsteps, int can_edit){
    char msg[512] = "";
    jval *imgs = json_get(j, "images");
    int n = imgs && imgs->t == J_ARR ? imgs->len : -1, made = 0;
    EditPic src[QI_MAX_EDIT_SRC]; memset(src, 0, sizeof src);
    uint8_t *rgba = NULL;
    if (!can_edit) { send_error(id, "this checkpoint cannot edit pictures (no vision tower or VAE encoder the engine reads)"); return; }
    if (n < 1 || n > QI_MAX_EDIT_SRC) { snprintf(msg, sizeof msg, "`images` must hold 1 to %d pictures", QI_MAX_EDIT_SRC); send_error(id, msg); return; }
    for (; made < n; made++) {
        jval *im = imgs->kids[made], *d = im && im->t == J_OBJ ? json_get(im, "data") : NULL;
        int w = (int)jnum(im, "width", 0), h = (int)jnum(im, "height", 0);
        if (w < 1 || h < 1 || w > QI_MAX_SRC_SIDE || h > QI_MAX_SRC_SIDE || !d || d->t != J_STR) {
            snprintf(msg, sizeof msg, "picture %d needs width and height (1 to %d) and data (base64 RGBA)", made + 1, QI_MAX_SRC_SIDE);
            goto done;
        }
        size_t want = (size_t)w * h * 4;
        uint8_t *buf = xmalloc(want);
        int64_t got = b64_decode(d->str, buf, want);
        if (got != (int64_t)want) {
            snprintf(msg, sizeof msg, "picture %d: data does not decode to %dx%d RGBA (%zu bytes)", made + 1, w, h, want);
            free(buf); goto done;
        }
        src[made] = (EditPic){ buf, w, h };
    }
    {
        int ref_res = (int)jnum(j, "ref_resolution", QI_EDIT_REF_RES), steps = (int)jnum(j, "steps", dsteps);
        int w = (int)jnum(j, "width", 0), h = (int)jnum(j, "height", 0);
        uint64_t seed = (uint64_t)jnum(j, "seed", (double)(time(NULL) & 0x7fffffff));
        if (ref_res < QI_EDIT_REF_RES_MIN || ref_res > QI_EDIT_REF_RES_MAX) {
            snprintf(msg, sizeof msg, "ref_resolution must be between %d and %d (got %d)", QI_EDIT_REF_RES_MIN, QI_EDIT_REF_RES_MAX, ref_res);
            goto done; }
        if ((w == 0 || h == 0) && qir_calc_dims((double)ref_res * ref_res, src[n - 1].w, src[n - 1].h, &w, &h) != 0) {
            snprintf(msg, sizeof msg, "cannot derive an output size from the last picture"); goto done; }
        if (check_size(w, h, steps, msg, sizeof msg)) goto done;
        g_cancel_pending = 0;
        rgba = xmalloc((size_t)w * h * 4);
        double tm[3];
        Progress pg = { id, serve_cancelled, (int)jnum(j, "preview", 0) };
        if (engine_edit(e, prompt, src, n, ref_res, &w, &h, steps, seed, NULL, rgba, (size_t)w * h * 4, tm, &pg, NULL, msg, sizeof msg)) goto done;
        send_image(id, w, h, seed, steps, tm, rgba);
        msg[0] = 0;
    }
done:
    if (msg[0]) send_error(id, msg);
    for (int i = 0; i < made; i++) free((void *)src[i].rgba);
    free(rgba);
}
#endif

static int serve_loop(Engine *e, int dw, int dh, int dsteps){
    int can_edit = 0;
#ifdef QI_HAVE_VAE
    can_edit = engine_can_edit(e);
#endif
    printf("READY {\"model\":\"qwen-image-2.1\",\"default_width\":%d,\"default_height\":%d,\"default_steps\":%d,"
           "\"min_side\":256,\"max_side\":2048,\"multiple\":32", dw, dh, dsteps);
#ifdef QI_HAVE_VAE
    if (can_edit)
        printf(",\"edit\":true,\"max_edit_images\":%d,\"max_source_side\":%d,"
               "\"ref_resolution\":{\"default\":%d,\"min\":%d,\"max\":%d}",
               QI_MAX_EDIT_SRC, QI_MAX_SRC_SIDE, QI_EDIT_REF_RES, QI_EDIT_REF_RES_MIN, QI_EDIT_REF_RES_MAX);
#endif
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
#ifdef QI_HAVE_VAE
        else if (json_get(j, "images")) serve_edit(e, j, id, prompt, dsteps, can_edit);
#else
        else if (json_get(j, "images")) send_error(id, "this build has no VAE: it cannot edit pictures");
#endif
        else if (check_size(w, h, steps, msg, sizeof msg)) send_error(id, msg);
        else {
            g_cancel_pending = 0;
            uint8_t *rgba = xmalloc((size_t)w * h * 4);
            double tm[3];
            Progress pg = { id, serve_cancelled, (int)jnum(j, "preview", 0) };
            if (engine_generate(e, prompt, w, h, steps, seed, rgba, tm, &pg, msg, sizeof msg)) send_error(id, msg);
            else send_image(id, w, h, seed, steps, tm, rgba);
            free(rgba);
        }
        if (j) json_free(j);
        free(arena); free(line);
    }
    return 0;
}

/* ---- oracle ------------------------------------------------------------------ */

/* Compare a computed tensor with the reference: max abs error and the ratio of
 * norms of the error and the reference. */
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

static float *ref_named(shards *S, const char *fmt, int i){
    char name[64]; snprintf(name, sizeof name, fmt, i);
    return ref_tensor(S, name, NULL);
}

/* Every stage against a reference dump (tools/make_qwenimage_tiny.py for the tiny
 * pipeline, tools/qwenimage_ref.py for the real one). Each stage starts from the
 * REFERENCE input of that stage, so an error is reported where it is made and not
 * carried into the next one; the chained run from our own outputs comes last.
 * With COLI_IMG_BITS=16 the weights are the checkpoint's bf16 values exactly, so
 * what remains is summation order. */
static int run_oracle(Engine *e, const char *refdir){
    char *arena = NULL;
    jval *meta = read_json(refdir, "ref.json", &arena);
    jval *pv = json_get(meta, "prompt");
    const char *prompt = pv && pv->t == J_STR ? pv->str : NULL;
    int width = (int)jnum(meta, "width", 0), height = (int)jnum(meta, "height", 0);
    int steps = (int)jnum(meta, "steps", 0), drop_ref = (int)jnum(meta, "drop_idx", -1);
    jval *idv = json_get(meta, "input_ids");
    if (!prompt || !width || !height || !steps || !idv || idv->t != J_ARR) {
        fprintf(stderr, "[oracle] ref.json needs prompt, width, height, steps, input_ids\n"); return 2;
    }
    shards R; memset(&R, 0, sizeof R); st_init(&R, refdir);
    int fails = 0;
    const double TIGHT = 2e-4, LOOSE = 2e-3;
    /* 1. tokens */
    int n, drop;
    int *ids = te_encode_prompt(&e->te, prompt, &n, &drop);
    int nref = idv->len, tok_ok = nref == n && drop == drop_ref;
    for (int i = 0; tok_ok && i < n; i++) tok_ok = (int)idv->kids[i]->num == ids[i];
    fprintf(stderr, "[oracle] tokens: %d (ref %d), drop_idx %d (ref %d): %s\n", n, nref, drop, drop_ref,
            tok_ok ? "IDENTICAL" : "DIFFERENT");
    fails += !tok_ok;
    int *use = xmalloc(sizeof(int) * nref);
    for (int i = 0; i < nref; i++) use[i] = (int)idv->kids[i]->num;
    /* 2. text encoder, on the reference ids */
    te_load(&e->te, e->model);
    float *h = te_forward(&e->te, use, nref);
    te_unload(&e->te);
    float *last = ref_named(&R, "te_hidden_%02d", e->te.layers);
    if (last) fails += cmp("text encoder last layer", h, last, (size_t)nref * e->te.hidden) > TIGHT;
    free(last);
    int L = nref - drop_ref;
    float *emb_ref = ref_tensor(&R, "prompt_embeds", NULL);
    if (emb_ref) fails += cmp("prompt_embeds", h + (int64_t)drop_ref * e->te.hidden, emb_ref, (size_t)L * e->te.hidden) > TIGHT;
    /* 3. DiT: the prefix from the REFERENCE embeddings */
    dit_load(&e->dit, e->model);
    const float *emb = emb_ref ? emb_ref : h + (int64_t)drop_ref * e->te.hidden;
    int D = e->dit.dim;
    float *txt = fmalloc((size_t)L * D);
    Prefix P; memset(&P, 0, sizeof P);
    dit_prefix(&e->dit, emb, L, &P, txt);
    float *txt_ref = ref_tensor(&R, "step0_txt_in", NULL);
    if (txt_ref) fails += cmp("txt_in", txt, txt_ref, (size_t)L * D) > TIGHT;
    int gh = height / 16, gw = width / 16, N = gh * gw, C = e->dit.in_ch;
    float *sig = fmalloc(steps + 1), *ts = fmalloc(steps);
    double mu;
    sched_sigmas(&e->sch, steps, N, sig, ts, &mu);
    float *sig_ref = ref_tensor(&R, "sigmas", NULL);
    if (sig_ref) fails += cmp("sigmas", sig, sig_ref, steps + 1) > 1e-6;
    float *temb_ref = ref_tensor(&R, "step0_temb", NULL), *mod_ref = ref_tensor(&R, "step0_modulation", NULL);
    if (temb_ref && mod_ref) {
        float *temb = fmalloc(D), *mod = fmalloc(4 * (size_t)D), *outs = fmalloc(D);
        dit_temb(&e->dit, ts[0], temb);
        fails += cmp("temb (t of step 0)", temb, temb_ref, D) > TIGHT;
        dit_temb(&e->dit, 0.f, temb);
        fails += cmp("temb (t = 0, prompt)", temb, temb_ref + D, D) > TIGHT;
        dit_modulation(&e->dit, ts[0], mod, outs);
        fails += cmp("modulation (step 0)", mod, mod_ref, 4 * (size_t)D) > TIGHT;
        free(temb); free(mod); free(outs);
    }
    DitStep s; dit_step_init(&s, &e->dit, &P, gh, gw);
    float *np = fmalloc((size_t)N * C), *lat0 = ref_tensor(&R, "latents_init", NULL), *mine = fmalloc((size_t)N * C);
    if (!lat0) { fprintf(stderr, "[oracle] ref has no latents_init\n"); return 2; }
    memcpy(mine, lat0, (size_t)N * C * 4);
    double worst = 0;
    for (int i = 0; i < steps; i++) {
        float *in = i == 0 ? lat0 : ref_named(&R, "latents_%03d", i - 1);
        if (!in) { fprintf(stderr, "[oracle] ref has no latents_%03d\n", i - 1); return 2; }
        dit_forward(&e->dit, &P, &s, in, ts[i], np);
        float *want = ref_named(&R, "noise_pred_%03d", i);
        if (want) {
            char w[64]; snprintf(w, sizeof w, "noise_pred step %d", i);
            double r = cmp(w, np, want, (size_t)N * C); if (r > worst) worst = r;
            fails += r > LOOSE; free(want);
        }
        if (in != lat0) free(in);
        /* the chained trajectory, from our own predictions only */
        dit_forward(&e->dit, &P, &s, mine, ts[i], np);
        float dt = sig[i + 1] - sig[i];
        for (int64_t k = 0; k < (int64_t)N * C; k++) mine[k] += dt * np[k];
    }
    float *fin = ref_tensor(&R, "latents_final", NULL);
    if (fin) fails += cmp("final latents, chained", mine, fin, (size_t)N * C) > 2e-2;
    dit_step_free(&s);
#ifdef QI_HAVE_VAE
    {
        char vmsg[256];
        QiVae *vae = engine_vae(e, vmsg, sizeof vmsg);
        if (!vae) { fprintf(stderr, "[oracle] %s\n", vmsg); fails++; }
        if (vae && fin) {
            uint8_t *rgba = xmalloc((size_t)width * height * 4);
            float *of = fmalloc((size_t)4 * width * height);
            qi_vae_decode(vae, fin, gh, gw, rgba, of);
            float *img_ref = ref_tensor(&R, "vae_out", NULL);
            if (img_ref) fails += cmp("VAE output (ref latents)", of, img_ref, (size_t)4 * width * height) > LOOSE;
            st_tensor *rt = st_find(&R, "rgba");
            if (rt && rt->nbytes == (int64_t)width * height * 4) {
                uint8_t *want = xmalloc((size_t)rt->nbytes);
                st_pread_full(rt->fd, want, rt->nbytes, rt->off, "rgba");
                int64_t diff = 0, big = 0;
                for (int64_t k = 0; k < rt->nbytes; k++) { int d = abs((int)rgba[k] - (int)want[k]); diff += d > 0; big += d > 1; }
                fprintf(stderr, "[oracle] RGBA from ref latents: %lld of %lld bytes differ, %lld by more than 1\n",
                        (long long)diff, (long long)rt->nbytes, (long long)big);
                fails += big > rt->nbytes / 1000;
                free(want);
            }
            const char *tag = getenv("QWENIMAGE_ORACLE_TAG");
            char out[2200]; snprintf(out, sizeof out, "%s/oracle_c%s%s.png", refdir, tag ? "_" : "", tag ? tag : "");
            qi_vae_decode(vae, mine, gh, gw, rgba, NULL);
            if (!write_png(out, rgba, width, height)) fprintf(stderr, "[oracle] our own chained image: %s\n", out);
            /* PSNR of the RGB of our chained image against the reference's: the
             * number that says what int8 weights or activations cost in pixels */
            if (rt && rt->nbytes == (int64_t)width * height * 4) {
                uint8_t *want = xmalloc((size_t)rt->nbytes);
                st_pread_full(rt->fd, want, rt->nbytes, rt->off, "rgba");
                double se = 0; int64_t np3 = 0;
                for (int64_t k = 0; k < rt->nbytes; k++) if ((k & 3) != 3) { double d = (double)rgba[k] - want[k]; se += d * d; np3++; }
                double mse = se / np3;
                fprintf(stderr, "[oracle] chained image vs reference: PSNR %.2f dB (MSE %.3f)\n",
                        mse > 0 ? 10.0 * log10(255.0 * 255.0 / mse) : 99.0, mse);
                free(want);
            }
            free(img_ref); free(rgba); free(of);
            qiv_free(vae);
        }
    }
#endif
    fprintf(stderr, "[oracle] worst noise_pred rel %.3e -> %s\n", worst, fails ? "MISMATCH" : "all stages within tolerance");
    return fails ? 1 : 0;
}

/* ---- main -------------------------------------------------------------------- */

/* Once, at the end: how many products the GPU actually took, so a run that
 * asked for Vulkan and quietly stayed on the CPU says so. */
static void qi_vk_report(void){
#ifdef COLI_VULKAN
    if (g_vk_ready) fprintf(stderr, "[VK] qwenimage: %llu matmuls on the GPU\n", coli_vk_matmul_calls());
    qic_report();
#ifdef QI_HAVE_VAE
    if (g_qvv.decodes) fprintf(stderr, "[VK] qwenimage vae: %llu decodes on the device\n", g_qvv.decodes);
#endif
#endif
}

/* The reference-image path of the DiT against diffusers' transformer (tools/make_qwenimage_edit_ref.py).
 * Each case is the transformer's own input: VLM hidden states with image-pad slots, the
 * reference latents that fill them, the target's latents and a timestep. Held to the RoPE
 * table of the whole joint sequence and to the noise prediction for the target's tokens. */
static int run_edit_oracle(Engine *e, const char *refdir){
    char *arena = NULL;
    jval *meta = read_json(refdir, "ref.json", &arena);
    jval *cases = meta ? json_get(meta, "cases") : NULL;
    if (!cases || cases->t != J_ARR || !cases->len) { fprintf(stderr, "[edit-oracle] ref.json has no cases\n"); return 2; }
    shards R; memset(&R, 0, sizeof R); st_init(&R, refdir);
    dit_load(&e->dit, e->model);
    Dit *d = &e->dit;
    const double TIGHT = 2e-4;
    int fails = 0, C = d->in_ch, half = d->hd / 2;
    for (int k = 0; k < cases->len; k++) {
        jval *c = cases->kids[k], *rs = json_get(c, "refs"), *tg = json_get(c, "target");
        jval *nm = json_get(c, "name");
        int Lv = (int)jnum(c, "lv", 0), nref = rs && rs->t == J_ARR ? rs->len : 0;
        if (!Lv || !nref || !tg || tg->t != J_ARR || tg->len != 2) { fprintf(stderr, "[edit-oracle] case %d is malformed\n", k); return 2; }
        int (*sh)[2] = xmalloc(sizeof(int[2]) * nref);
        for (int i = 0; i < nref; i++) { sh[i][0] = (int)rs->kids[i]->kids[0]->num; sh[i][1] = (int)rs->kids[i]->kids[1]->num; }
        int gh = (int)tg->kids[0]->num, gw = (int)tg->kids[1]->num, N = gh * gw;
        float t = (float)jnum(c, "t", 0) * 1000.f;      /* the transformer takes t/1000, the engine the scheduler's t */
        char key[64], msg[256];
        snprintf(key, sizeof key, "c%d.emb", k);      float *emb = ref_tensor(&R, key, NULL);
        snprintf(key, sizeof key, "c%d.ref", k);      float *ref = ref_tensor(&R, key, NULL);
        snprintf(key, sizeof key, "c%d.tgt", k);      float *tgt = ref_tensor(&R, key, NULL);
        snprintf(key, sizeof key, "c%d.cos", k);      float *cos_ref = ref_tensor(&R, key, NULL);
        snprintf(key, sizeof key, "c%d.sin", k);      float *sin_ref = ref_tensor(&R, key, NULL);
        snprintf(key, sizeof key, "c%d.pred", k);     float *pred_ref = ref_tensor(&R, key, NULL);
        snprintf(key, sizeof key, "c%d.img_mask", k); st_tensor *mt = st_find(&R, key);
        if (!emb || !ref || !tgt || !cos_ref || !sin_ref || !pred_ref || !mt || mt->nbytes != Lv) {
            fprintf(stderr, "[edit-oracle] case %d: a tensor is missing\n", k); return 2; }
        unsigned char *mask = xmalloc((size_t)Lv);
        st_pread_full(mt->fd, mask, Lv, mt->off, "img_mask");
        int S = 0; for (int v = 0; v < Lv; v++) S += mask[v] != 0;
        int Lp = Lv + 3 * S;
        fprintf(stderr, "[edit-oracle] case %d %s: %d VLM tokens, %d slots, %d reference(s), prefix %d rows, target %dx%d\n",
                k, nm && nm->t == J_STR ? nm->str : "", Lv, S, nref, Lp, gh, gw);
        float *cs = fmalloc((size_t)Lp * half), *sn = fmalloc((size_t)Lp * half);
        Prefix P; memset(&P, 0, sizeof P);
        if (dit_prefix_edit(d, emb, Lv, mask, nref, (const int (*)[2])sh, ref, &P, cs, sn, msg, sizeof msg)) {
            fprintf(stderr, "[edit-oracle] %s\n", msg); fails++; continue; }
        DitStep s; dit_step_init(&s, d, &P, gh, gw);
        /* the reference's table covers prefix then target; ours is the prefix's then the step's */
        fails += cmp("rope cos, prefix", cs, cos_ref, (size_t)Lp * half) > 1e-6;
        fails += cmp("rope sin, prefix", sn, sin_ref, (size_t)Lp * half) > 1e-6;
        fails += cmp("rope cos, target", s.cs, cos_ref + (size_t)Lp * half, (size_t)N * half) > 1e-6;
        fails += cmp("rope sin, target", s.sn, sin_ref + (size_t)Lp * half, (size_t)N * half) > 1e-6;
        float *np = fmalloc((size_t)N * C);
        dit_forward(d, &P, &s, tgt, t, np);
        fails += cmp("noise_pred (target)", np, pred_ref, (size_t)N * C) > TIGHT;
        dit_step_free(&s); prefix_free(&P, d->layers);
        free(cs); free(sn); free(np); free(sh); free(mask);
        free(emb); free(ref); free(tgt); free(cos_ref); free(sin_ref); free(pred_ref);
    }
    fprintf(stderr, fails ? "[edit-oracle] FAILED\n" : "[edit-oracle] all cases within tolerance\n");
    return fails ? 1 : 0;
}

static uint8_t *ref_u8(shards *S, const char *fmt, int k, int j, int64_t *n){
    char name[64]; snprintf(name, sizeof name, fmt, k, j);
    st_tensor *t = st_find(S, name);
    if (!t || t->dtype == 0 || t->dtype == 2) return NULL;
    uint8_t *b = xmalloc((size_t)t->nbytes);
    st_pread_full(t->fd, b, t->nbytes, t->off, "ref u8");
    if (n) *n = t->nbytes;
    return b;
}
static float *ref_f(shards *S, const char *fmt, int k, int j, int64_t *n){
    char name[64]; snprintf(name, sizeof name, fmt, k, j);
    return ref_tensor(S, name, n);
}

/* The image side of the text encoder against transformers (tools/make_qwenimage_vl_ref.py): the vision
 * tower alone (flattening, patches, merged tokens, deepstack taps), then the ids and M-RoPE positions of the
 * edit template, then the language model on the reference's own tower outputs, and last the whole chain
 * from the RGBA bytes. */
static int run_vl_oracle(Engine *e, const char *refdir){
    char *arena = NULL;
    jval *meta = read_json(refdir, "ref.json", &arena);
    jval *cases = meta ? json_get(meta, "cases") : NULL;
    if (!cases || cases->t != J_ARR || !cases->len) { fprintf(stderr, "[vl-oracle] ref.json has no cases\n"); return 2; }
    shards R; memset(&R, 0, sizeof R); st_init(&R, refdir);
    qivt_config(&e->vit, e->model, 1); qivt_load(&e->vit, e->model);
    int need_te = 0;       /* a tower-only reference (the real checkpoint's) never reaches the language model */
    for (int k = 0; k < cases->len; k++) need_te |= !jbool(cases->kids[k], "tower_only", 0);
    if (need_te) te_load(&e->te, e->model);
    QiVit *vit = &e->vit; Te *te = &e->te;
    int H = te->hidden, fails = 0, u = vit->merge * vit->merge;
    const double TIGHT = 2e-4, LOOSE = 2e-3;
    for (int k = 0; k < cases->len; k++) {
        jval *c = cases->kids[k], *im = json_get(c, "images"), *nm = json_get(c, "name"), *pm = json_get(c, "prompt");
        int nimg = im && im->t == J_ARR ? im->len : 0, drop_ref = (int)jnum(c, "drop_idx", -1);
        int nds = (int)jnum(c, "nds", -1), Tref = (int)jnum(c, "t", 0), Lvref = (int)jnum(c, "lv", 0);
        int tower = jbool(c, "tower_only", 0);
        if (!nimg || nimg > QI_MAX_EDIT_PICS || nds != vit->nds || (!tower && (!pm || pm->t != J_STR || !Tref))) {
            fprintf(stderr, "[vl-oracle] case %d is malformed (or has %d deepstack taps, the tower %d)\n", k, nds, vit->nds);
            return 2; }
        fprintf(stderr, "[vl-oracle] case %d %s: %d picture(s)%s\n", k, nm && nm->t == J_STR ? nm->str : "", nimg,
                tower ? ", the vision tower only" : "");
        EditPic pic[QI_MAX_EDIT_PICS]; int ntok[QI_MAX_EDIT_PICS], (*grid)[2] = xmalloc(sizeof(int[2]) * nimg), total = 0;
        float **vis_j = xmalloc(sizeof(float *) * nimg), **ds_j = xmalloc(sizeof(float *) * nimg * (nds ? nds : 1));
        for (int j = 0; j < nimg; j++) {
            jval *ij = im->kids[j], *g = json_get(ij, "grid");
            int h = (int)jnum(ij, "h", 0), w = (int)jnum(ij, "w", 0);
            int gh = (int)g->kids[0]->num, gw = (int)g->kids[1]->num, n = gh * gw;
            int64_t nb = 0;
            uint8_t *rgba = ref_u8(&R, "c%d.i%d.rgba", k, j, &nb), *rgb_ref = ref_u8(&R, "c%d.i%d.rgb", k, j, NULL);
            float *pix = ref_f(&R, "c%d.i%d.pix", k, j, NULL); vis_j[j] = ref_f(&R, "c%d.i%d.vis", k, j, NULL);
            if (!rgba || nb != (int64_t)h * w * 4 || !rgb_ref || !pix || !vis_j[j] || gh != h / vit->patch || gw != w / vit->patch) {
                fprintf(stderr, "[vl-oracle] case %d picture %d: a tensor is missing or mis-sized\n", k, j); return 2; }
            pic[j] = (EditPic){ rgba, w, h }; grid[j][0] = gh / vit->merge; grid[j][1] = gw / vit->merge;
            ntok[j] = grid[j][0] * grid[j][1]; total += ntok[j];
            /* 1. flatten + patchify, from the RGBA bytes */
            int per = vit->in_ch * vit->patch * vit->patch;
            float *pt = fmalloc((size_t)n * per); uint8_t *rgb = xmalloc((size_t)h * w * 3);
            qivt_patchify(vit, rgba, h, w, pt, rgb);
            size_t bad = 0; for (size_t i = 0; i < (size_t)h * w * 3; i++) bad += rgb[i] != rgb_ref[i];
            fprintf(stderr, "[vl-oracle]   picture %d (%dx%d) flattened over white: %zu of %zu bytes differ\n", j, w, h, bad, (size_t)h * w * 3);
            fails += bad != 0;
            char what[64];
            snprintf(what, sizeof what, "  patches %d", j);
            fails += cmp(what, pt, pix, (size_t)n * per) > 1e-6;
            /* 2. the tower, from the reference's patches */
            float *vo = fmalloc((size_t)ntok[j] * H), *dso = fmalloc((size_t)(nds ? nds : 1) * ntok[j] * H);
            if (qivt_forward(vit, pix, gh, gw, vo, dso) != ntok[j]) { fprintf(stderr, "[vl-oracle] tower failed\n"); return 2; }
            snprintf(what, sizeof what, "  vision tokens %d", j);
            fails += cmp(what, vo, vis_j[j], (size_t)ntok[j] * H) > TIGHT;
            for (int m = 0; m < nds; m++) {
                char name[64]; snprintf(name, sizeof name, "c%%d.i%%d.ds%d", m);
                ds_j[j * nds + m] = ref_f(&R, name, k, j, NULL);
                snprintf(what, sizeof what, "  deepstack %d.%d", j, m);
                fails += cmp(what, dso + (size_t)m * ntok[j] * H, ds_j[j * nds + m], (size_t)ntok[j] * H) > TIGHT;
            }
            free(pt); free(rgb); free(vo); free(dso); free(rgb_ref); free(pix);
        }
        if (tower) {
            for (int j = 0; j < nimg; j++) { free((void *)pic[j].rgba); free(vis_j[j]); for (int m = 0; m < nds; m++) free(ds_j[j * nds + m]); }
            free(vis_j); free(ds_j); free(grid);
            continue;
        }
        /* 3. the ids and positions of the template */
        int T, drop;
        int *ids = te_encode_edit_ids(te, pm->str, nimg, ntok, &T, &drop);
        float *ids_ref = ref_named(&R, "c%d.ids", k), *pos_ref = ref_named(&R, "c%d.pos", k);
        int id_ok = T == Tref && drop == drop_ref && ids_ref;
        for (int t = 0; id_ok && t < T; t++) id_ok = (int)ids_ref[t] == ids[t];
        fprintf(stderr, "[vl-oracle]   tokens: %d (ref %d), drop_idx %d (ref %d): %s\n", T, Tref, drop, drop_ref, id_ok ? "IDENTICAL" : "DIFFERENT");
        fails += !id_ok;
        int *use = xmalloc(sizeof(int) * Tref), *pos3 = xmalloc(sizeof(int) * 3 * (size_t)Tref); char msg[256] = "";
        for (int t = 0; t < Tref; t++) use[t] = (int)ids_ref[t];
        int pos_ok = !te_positions(te, use, Tref, nimg, (const int (*)[2])grid, pos3, msg, sizeof msg);
        for (int t = 0; pos_ok && t < Tref; t++)
            for (int a = 0; a < 3; a++) pos_ok = pos_ok && pos3[3 * t + a] == (int)pos_ref[(size_t)a * Tref + t];
        fprintf(stderr, "[vl-oracle]   M-RoPE positions: %s%s\n", pos_ok ? "IDENTICAL" : "DIFFERENT ", msg);
        fails += !pos_ok;
        /* 4. the language model, on the reference's ids and the reference tower's outputs */
        float *vis = fmalloc((size_t)total * H), *ds = fmalloc((size_t)(nds ? nds : 1) * total * H);
        uint8_t *vmask = xmalloc((size_t)Tref);
        for (int t = 0; t < Tref; t++) vmask[t] = use[t] == te->image_pad;
        for (int j = 0, off = 0; j < nimg; j++) {
            memcpy(vis + (size_t)off * H, vis_j[j], (size_t)ntok[j] * H * 4);
            for (int m = 0; m < nds; m++) memcpy(ds + ((size_t)m * total + off) * H, ds_j[j * nds + m], (size_t)ntok[j] * H * 4);
            off += ntok[j];
        }
        float *hid = te_forward_mm(te, use, Tref, pos3, vmask, vis, nds, ds);
        float *emb_ref = ref_named(&R, "c%d.emb", k);
        uint8_t *mk_ref = ref_u8(&R, "c%d.img_mask", k, 0, NULL);
        fails += cmp("  language model, ref tower", hid + (size_t)drop_ref * H, emb_ref, (size_t)Lvref * H) > TIGHT;
        int mask_ok = mk_ref != NULL;
        for (int t = 0; mask_ok && t < Lvref; t++) mask_ok = (vmask[t + drop_ref] != 0) == (mk_ref[t] != 0);
        fprintf(stderr, "[vl-oracle]   picture-slot mask: %s\n", mask_ok ? "IDENTICAL" : "DIFFERENT");
        fails += !mask_ok;
        /* 5. everything from the RGBA bytes */
        int Lv = 0; uint8_t *mk = NULL;
        float *emb = te_encode_edit(te, vit, pm->str, pic, nimg, &Lv, &mk, msg, sizeof msg);
        if (!emb || Lv != Lvref) { fprintf(stderr, "[vl-oracle] chained encode failed: %s\n", msg); fails++; }
        else fails += cmp("  chained from RGBA", emb, emb_ref, (size_t)Lvref * H) > LOOSE;
        (void)u;
        free(emb); free(mk); free(hid); free(vis); free(ds); free(vmask); free(use); free(pos3); free(ids);
        free(ids_ref); free(pos_ref); free(emb_ref); free(mk_ref); free(grid);
        for (int j = 0; j < nimg; j++) { free((void *)pic[j].rgba); free(vis_j[j]); for (int m = 0; m < nds; m++) free(ds_j[j * nds + m]); }
        free(vis_j); free(ds_j);
    }
    qivt_free(vit);
    fprintf(stderr, fails ? "[vl-oracle] FAILED\n" : "[vl-oracle] all cases within tolerance\n");
    return fails ? 1 : 0;
}

#ifdef QI_HAVE_VAE
/* A whole edit against the pipeline (tools/make_qwenimage_edit_e2e_ref.py): source pictures of any size, a
 * prompt and the pipeline's own initial noise in; the final latents and the decoded RGBA out. Everything
 * between is the engine's own: the resize, the vision tower and language model, the VAE encoder, the
 * DiT's prefix, the steps, the decode. */
static int run_edit_e2e_oracle(Engine *e, const char *refdir){
    char *arena = NULL;
    jval *meta = read_json(refdir, "ref.json", &arena);
    jval *cases = meta ? json_get(meta, "cases") : NULL;
    if (!cases || cases->t != J_ARR || !cases->len) { fprintf(stderr, "[e2e-oracle] ref.json has no cases\n"); return 2; }
    shards R; memset(&R, 0, sizeof R); st_init(&R, refdir);
    e->te_resident = 1;
    int fails = 0, C = e->dit.in_ch;
    const double LOOSE = 2e-3;
    for (int k = 0; k < cases->len; k++) {
        jval *c = cases->kids[k], *srcs = json_get(c, "sources"), *pm = json_get(c, "prompt"), *nm = json_get(c, "name");
        int n = srcs && srcs->t == J_ARR ? srcs->len : 0, w = (int)jnum(c, "width", 0), h = (int)jnum(c, "height", 0);
        int steps = (int)jnum(c, "steps", 0), res = (int)jnum(c, "ref_resolution", 0);
        if (!n || n > QI_MAX_EDIT_SRC || !pm || pm->t != J_STR || !w || !h || !steps || !res) { fprintf(stderr, "[e2e-oracle] case %d is malformed\n", k); return 2; }
        EditPic src[QI_MAX_EDIT_SRC];
        for (int j = 0; j < n; j++) {
            int sw = (int)jnum(srcs->kids[j], "w", 0), sh = (int)jnum(srcs->kids[j], "h", 0); int64_t nb = 0;
            uint8_t *a = ref_u8(&R, "c%d.src%d", k, j, &nb);
            if (!a || nb != (int64_t)sw * sh * 4) { fprintf(stderr, "[e2e-oracle] case %d picture %d is missing\n", k, j); return 2; }
            src[j] = (EditPic){ a, sw, sh };
        }
        int N = (h / 16) * (w / 16); int64_t nb = 0;
        float *lat = ref_f(&R, "c%d.lat", k, 0, NULL), *fin_ref = ref_f(&R, "c%d.final", k, 0, NULL);
        uint8_t *rgba_ref = ref_u8(&R, "c%d.rgba", k, 0, &nb);
        if (!lat || !fin_ref || !rgba_ref || nb != (int64_t)w * h * 4) { fprintf(stderr, "[e2e-oracle] case %d: a tensor is missing\n", k); return 2; }
        fprintf(stderr, "[e2e-oracle] case %d %s: %d picture(s) -> %dx%d, %d steps, ref_resolution %d\n", k,
                nm && nm->t == J_STR ? nm->str : "", n, w, h, steps, res);
        uint8_t *rgba = xmalloc((size_t)w * h * 4); float *fin = fmalloc((size_t)N * C); double tm[3]; char msg[512] = "";
        int ow = w, oh = h;
        if (engine_edit(e, pm->str, src, n, res, &ow, &oh, steps, 0, lat, rgba, (size_t)w * h * 4, tm, NULL, fin, msg, sizeof msg)) {
            fprintf(stderr, "[e2e-oracle] %s\n", msg); fails++; continue; }
        fails += cmp("final latents", fin, fin_ref, (size_t)N * C) > LOOSE;
        size_t big = 0, any = 0;
        for (size_t i = 0; i < (size_t)w * h * 4; i++) { int d = abs((int)rgba[i] - rgba_ref[i]); any += d != 0; big += d > 1; }
        fprintf(stderr, "[e2e-oracle] RGBA: %zu of %zu bytes differ, %zu by more than 1\n", any, (size_t)w * h * 4, big);
        fails += big * 1000 > (size_t)w * h * 4;
        free(rgba); free(fin); free(lat); free(fin_ref); free(rgba_ref);
        for (int j = 0; j < n; j++) free((void *)src[j].rgba);
    }
    fprintf(stderr, fails ? "[e2e-oracle] FAILED\n" : "[e2e-oracle] all cases within tolerance\n");
    return fails ? 1 : 0;
}
#endif

static void usage(void){
    fprintf(stderr,
        "usage: qwenimage --model DIR --prompt TEXT [--width 768] [--height 512] [--steps 8] [--seed N] --out FILE.png\n"
        "       qwenimage --model DIR --serve\n"
        "       qwenimage --model DIR --ref REFDIR\n"
        "       qwenimage --model DIR --edit-ref REFDIR   the reference-image path of the DiT\n"
        "       qwenimage --model DIR --vl-ref REFDIR     the vision tower and the text encoder with pictures\n"
        "       qwenimage --model DIR --edit-e2e-ref REFDIR   a whole edit against the pipeline\n"
        "env:   COLI_IMG_BITS=8|16|32 weight storage (default 8: int8 rows)\n"
        "       COLI_IMG_ACT8=0  f32 activations in the DiT (default where VNNI exists: int8, about 2x per step)\n"
        "       COLI_IMG_TE=resident|stage  keep the text encoder loaded between prompts (serve default: resident)\n"
        "       COLI_IMG_LOAD_THREADS=n  layers loaded at once (default 4)\n"
        "       COLI_VK_QI_RESIDENT=n  transformer blocks kept on the GPU (default: what its free memory holds)\n"
        "       COLI_VULKAN=1 (a VK=1 build): the transformer on the GPU; COLI_VK_CHAIN=0 keeps each step's blocks\n"
        "                    off the device chain (the matrices one by one)\n");
}

int main(int argc, char **argv){
    /* Windows: the IMAGE and PREVIEW frames carry raw bytes; a text-mode stdout
     * would turn every 0x0A inside them into 0x0D 0x0A (#748) */
    coli_serve_binary_mode();
    const char *model = NULL, *prompt = NULL, *out = NULL, *ref = NULL, *edit_ref = NULL, *vl_ref = NULL, *e2e_ref = NULL;
    int width = 768, height = 512, steps = 8, serve = 0;
    uint64_t seed = 42; int seed_set = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--model") && v) { model = v; i++; }
        else if (!strcmp(a, "--prompt") && v) { prompt = v; i++; }
        else if (!strcmp(a, "--out") && v) { out = v; i++; }
        else if (!strcmp(a, "--ref") && v) { ref = v; i++; }
        else if (!strcmp(a, "--edit-ref") && v) { edit_ref = v; i++; }
        else if (!strcmp(a, "--vl-ref") && v) { vl_ref = v; i++; }
        else if (!strcmp(a, "--edit-e2e-ref") && v) { e2e_ref = v; i++; }
        else if (!strcmp(a, "--width") && v) { width = atoi(v); i++; }
        else if (!strcmp(a, "--height") && v) { height = atoi(v); i++; }
        else if (!strcmp(a, "--steps") && v) { steps = atoi(v); i++; }
        else if (!strcmp(a, "--seed") && v) { seed = strtoull(v, NULL, 10); seed_set = 1; i++; }
        else if (!strcmp(a, "--threads") && v) {
#ifdef _OPENMP
            omp_set_num_threads(atoi(v));
#endif
            i++;
        }
        else if (!strcmp(a, "--serve")) serve = 1;
        else { usage(); return 2; }
    }
    if (!model || (!serve && !ref && !edit_ref && !vl_ref && !e2e_ref && !getenv("QWENIMAGE_PRINT_TOKENS") && (!prompt || !out))) { usage(); return 2; }
    const char *b = getenv("COLI_IMG_BITS");
    if (b && *b) { g_bits = atoi(b); if (g_bits != 8 && g_bits != 16 && g_bits != 32) { usage(); return 2; } }
    /* On by default where VNNI exists: measured 2x on the step (768x512: 34.3 -> 18.3 s
     * per step on 8 Zen 4 cores) with pictures that cannot be told apart by eye
     * (fox and neon-sign prompts; 30.1 dB against the f32 reference, 35.6 without). */
    const char *a8 = getenv("COLI_IMG_ACT8");
    g_act8 = !(a8 && *a8 == '0');
    g_prof = getenv("QWENIMAGE_PROF") != NULL;
#ifndef QI_HAVE_VNNI
    if (g_act8 && a8 && *a8 == '1') fprintf(stderr, "[qwenimage] COLI_IMG_ACT8 needs VNNI; this build has none, staying on f32 activations\n");
    g_act8 = 0;
#endif
    if (!seed_set && !serve && !ref) seed = (uint64_t)time(NULL);
    static Engine e;
    engine_init(&e, model);
    if (ref) { int rc = run_oracle(&e, ref); qi_vk_report(); return rc; }
    if (edit_ref) { int rc = run_edit_oracle(&e, edit_ref); qi_vk_report(); return rc; }
    if (vl_ref) { int rc = run_vl_oracle(&e, vl_ref); qi_vk_report(); return rc; }
#ifdef QI_HAVE_VAE
    if (e2e_ref) { int rc = run_edit_e2e_oracle(&e, e2e_ref); qi_vk_report(); return rc; }
#endif
    if (getenv("QWENIMAGE_PRINT_TOKENS")) {          /* tokenizer check against the processor */
        int n, drop; int *ids = te_encode_prompt(&e.te, prompt ? prompt : "", &n, &drop);
        printf("drop %d ids", drop);
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\n"); free(ids); return 0;
    }
    if (serve) {
        const char *te = getenv("COLI_IMG_TE");
        e.te_resident = !(te && !strcmp(te, "stage"));
        te_load(&e.te, model);
        dit_load(&e.dit, model);
        int rc = serve_loop(&e, width, height, steps);
        qi_vk_report();
        return rc;
    }
    char msg[512];
    if (check_size(width, height, steps, msg, sizeof msg)) { fprintf(stderr, "%s\n", msg); return 2; }
    uint8_t *rgba = xmalloc((size_t)width * height * 4);
    double tm[3];
    if (engine_generate(&e, prompt, width, height, steps, seed, rgba, tm, NULL, msg, sizeof msg)) {
        fprintf(stderr, "[qwenimage] %s\n", msg); return 1;
    }
    if (write_png(out, rgba, width, height)) { fprintf(stderr, "[qwenimage] cannot write %s\n", out); return 1; }
    fprintf(stderr, "[qwenimage] %s  %dx%d  %d steps  seed %llu  encode %.1f s  denoise %.1f s  decode %.1f s\n",
            out, width, height, steps, (unsigned long long)seed, tm[0], tm[1], tm[2]);
    qi_vk_report();
    return 0;
}
