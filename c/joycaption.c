/* joycaption.c -- LLaVA-style captioning models (SigLIP vision tower + MLP projector + Llama) in pure C.
 * Written for fancyfeast/llama-joycaption-beta-one-hf-llava (SigLIP2-so400m-patch14-384, Llama-3.1-8B-Instruct), and
 * for any LLaVA checkpoint with the same two parts.   (see docs/joycaption.md)
 *
 * The checkpoint is read as it is on Hugging Face (sharded safetensors, no conversion):
 *
 *   vision_tower      SiglipVisionModel: a 14x14 patch convolution + learned positions, N pre-norm layers of full
 *                     attention and a GELU(tanh) MLP, every linear with a bias. The model reads hidden_states[-2], the
 *                     output of the second-to-last layer, with no final norm and no pooling head: a 384x384 picture is
 *                     27 x 27 = 729 tokens.
 *   projector         Linear + GELU + Linear (both biased) from the tower's width to the language model's.
 *   language_model    Llama 3.1: GQA (32 heads over 8), RoPE with the llama3 frequency scaling, SwiGLU, RMSNorm, an
 *                     untied head. The picture's 729 rows replace the prompt's 729 placeholder tokens.
 *
 * The gateway renders the chat template and prepares each picture (squash to 384x384 with Lanczos); here a picture is an
 * IMAGE frame of RGB bytes. Weights are int8 rows by default (JC_BITS=16 keeps bf16, 32 f32); the vision tower stays f32.
 * The serve loop is the mux protocol of the other chat engines (docs/serve_protocol.md); the engine also runs
 *
 *   joycaption --model DIR --ref REFDIR   compare every stage with a reference dump (tools/make_llava_tiny.py)
 *   joycaption --model DIR --pic IMG.rgb --prompt TEXT [--n 128]   one caption from the command line (raw 384x384x3 bytes)
 */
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
#include "qi_gemm.h"
#include "omp_tune.h"
#include "kv_prefix.h"
#include "serve_codec.h"
#include "serve_budget.h"
#include "kv_image_key.h"
#include "constrain.h"
#ifdef COLI_VULKAN
#include "backend_vulkan.h"
static int g_vk_ready, g_vk_tried;
#endif

#define CHUNK 256               /* rows of a prompt processed together */
#define MAX_SLOTS 16
#define MAX_PICS 8              /* pictures in one request */

static double now_s(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void *xmalloc(size_t n){
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "[joycaption] out of memory (%zu bytes)\n", n); exit(1); }
    return p;
}
static float *fmalloc(size_t n){ return (float *)xmalloc(n * sizeof(float)); }
static void die(const char *fmt, ...) __attribute__((noreturn));
#include <stdarg.h>
static void die(const char *fmt, ...){
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "[joycaption] "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}
static double rss_gb(void){
#ifdef _WIN32
    return 0.0;
#else
    FILE *f = fopen("/proc/self/statm", "r"); long a = 0, b = 0;
    if (f) { if (fscanf(f, "%ld %ld", &a, &b) != 2) b = 0; fclose(f); }
    return b * 4096.0 / 1073741824.0;
#endif
}

static char *read_file(const char *path){
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = xmalloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    b[n] = 0; fclose(f);
    return b;
}
static double jnum(jval *o, const char *k, double def){
    jval *v = o ? json_get(o, k) : NULL;
    return v && v->t == J_NUM ? v->num : def;
}
static jval *jobj(jval *o, const char *k){
    jval *v = o ? json_get(o, k) : NULL;
    return v && v->t == J_OBJ ? v : NULL;
}

/* ---- weights ------------------------------------------------------------ */

static int g_bits = 8;     /* JC_BITS: storage of the language model's matrices (8: int8 rows, 16: bf16, 32: f32) */
static int g_prof;
static double g_t_lin, g_t_att;
static float *g_tap_emb, *g_tap_attn, *g_tap_mlp;   /* layer 0's attention and MLP outputs, for the oracle */
static float **g_tap;       /* the oracle: g_tap[l] receives the residual stream after layer l (when not NULL) */

typedef struct {
    QiMat m; void *own; float *own_sc; int act8;
    float *bias;    /* added to every output row, when the layer has one */
    int gpu;        /* may run on the GPU (COLI_VULKAN) */
    void *vk;       /* its device copy, made on first use */
    int vk_off;     /* the upload failed: this one stays on the CPU */
} Lin;

static st_tensor *need_tensor(shards *S, const char *name, int64_t n0, int64_t n1){
    st_tensor *t = st_find(S, name);
    if (!t) die("missing tensor %s", name);
    int64_t numel = 1; for (int i = 0; i < t->rank; i++) numel *= t->shape[i];
    if (numel != n0 * n1) die("%s has %lld values, expected %lld x %lld", name, (long long)numel, (long long)n0, (long long)n1);
    return t;
}

/* bits: 8 = int8 rows, 16 = bf16, 32 = f32 */
static void lin_load(shards *S, const char *name, int N, int K, int bits, Lin *out){
    st_tensor *t = need_tensor(S, name, N, K);
    if (bits == 8 && t->dtype == 0 && t->nbytes == (int64_t)N * K * 2) {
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

/* Y[M][N] = X . W^T on the GPU, for every row of X in one call; the formats are the shader's as stored. The bias is added here.
 * 0 when the product stays on the CPU. */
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
static inline void linear(float *y, const float *x, int M, const Lin *l){
    double t0 = g_prof ? now_s() : 0;
    if (!qi_vk_linear(y, x, M, l)) qi_gemm(y, x, M, &l->m, l->bias);
    if (g_prof) g_t_lin += now_s() - t0;
}

/* ---- small kernels -------------------------------------------------------- */

static void rmsnorm_rows(float *y, const float *x, const float *w, int T, int D, float eps){
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *r = x + (int64_t)t * D; float *o = y + (int64_t)t * D;
        double ss = 0; for (int i = 0; i < D; i++) ss += (double)r[i] * r[i];
        float s = 1.f / sqrtf((float)(ss / D) + eps);
        for (int i = 0; i < D; i++) o[i] = r[i] * s * w[i];
    }
}
/* LayerNorm with weight and bias (the tower's) */
static void layernorm_rows(float *y, const float *x, const float *w, const float *b, int T, int D, float eps){
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *r = x + (int64_t)t * D; float *o = y + (int64_t)t * D;
        double m = 0; for (int i = 0; i < D; i++) m += r[i];
        m /= D;
        double v = 0; for (int i = 0; i < D; i++) { double d = r[i] - m; v += d * d; }
        v /= D;
        float inv = 1.f / sqrtf((float)v + eps), mf = (float)m;
        for (int i = 0; i < D; i++) o[i] = (r[i] - mf) * inv * w[i] + b[i];
    }
}
static inline float silu(float x){ return x / (1.f + expf(-x)); }
static inline float gelu_tanh(float x){ return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
static inline float gelu_erf(float x){ return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

/* Attention for every head over a block of queries: out[Tq][heads*hd] = softmax(Q K^T / sqrt(hd)) V. Q rows have stride ldq,
 * K/V rows stride ldk; query head h reads kv head h / (heads/kvheads). causal >= 0: query i sees keys j <= i + causal. */
static void attention(float *out, int ldo, const float *Q, int ldq, int Tq, const float *K, const float *V, int ldk, int Tk,
                      int heads, int kvheads, int hd, int causal){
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
            int lim = causal >= 0 ? i + causal + 1 : Tk;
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

/* One query row over a KV cache of T positions (a decode step): no transposes, the scores of a head in a row. */
static void attend_one(float *out, const float *q, const float *K, const float *V, int T, int heads, int kvheads, int hd){
    const int kvd = kvheads * hd, group = heads / kvheads;
    const float scale = 1.f / sqrtf((float)hd);
    float *sc = fmalloc((size_t)heads * T);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < heads; h++) {
        const float *qh = q + (int64_t)h * hd; float *s = sc + (int64_t)h * T;
        const int kh = h / group;
        float mx = -INFINITY;
        for (int j = 0; j < T; j++) {
            const float *k = K + (int64_t)j * kvd + (int64_t)kh * hd;
            float a = 0.f; for (int d = 0; d < hd; d++) a += qh[d] * k[d];
            s[j] = a * scale; if (s[j] > mx) mx = s[j];
        }
        double sum = 0; for (int j = 0; j < T; j++) { s[j] = expf(s[j] - mx); sum += s[j]; }
        float inv = (float)(1.0 / sum);
        float *o = out + (int64_t)h * hd;
        for (int d = 0; d < hd; d++) o[d] = 0.f;
        for (int j = 0; j < T; j++) {
            const float *v = V + (int64_t)j * kvd + (int64_t)kh * hd; float p = s[j] * inv;
            for (int d = 0; d < hd; d++) o[d] += p * v[d];
        }
    }
    free(sc);
}
static void attention_any(float *out, int ldo, const float *Q, int ldq, int Tq, const float *K, const float *V, int ldk, int Tk,
                          int heads, int kvheads, int hd, int causal){
    if (Tq == 1 && ldq == heads * hd && ldo == heads * hd) { attend_one(out, Q, K, V, Tk, heads, kvheads, hd); return; }
    attention(out, ldo, Q, ldq, Tq, K, V, ldk, Tk, heads, kvheads, hd, causal);
}

/* ---- the checkpoint's shape ------------------------------------------------------------------------ */

typedef struct {
    /* language model (Llama) */
    int D, nl, nh, nkv, hd, I, V; float eps; double theta;
    int rope_scaled; double rs_factor, rs_low, rs_high; int rs_orig;
    int n_stop, stop[8];
    /* vision (SigLIP) */
    int vD, vnl, vnh, vI, vimg, vpatch, vP; float veps;
    int vrun;                    /* layers of the tower that run: hidden_states[vision_feature_layer] */
    int drop_first;              /* vision_feature_select_strategy "default": the first token is dropped (the tower has no CLS) */
    int proj_bias;
    int img_id;                  /* image_token_index */
    int n_img;                   /* tokens a picture makes */
} Cfg;

static void load_cfg(Cfg *c, const char *snap){
    char path[2048]; snprintf(path, sizeof path, "%s/config.json", snap);
    char *text = read_file(path);
    if (!text) die("cannot read %s", path);
    char *arena = NULL;
    jval *root = json_parse(text, &arena);
    if (!root) die("bad JSON in %s", path);
    jval *t = jobj(root, "text_config"), *v = jobj(root, "vision_config");
    if (!t || !v) die("%s: not a LLaVA config (needs text_config and vision_config)", path);
    jval *mt = json_get(t, "model_type"), *mv = json_get(v, "model_type");
    if (!mt || mt->t != J_STR || strcmp(mt->str, "llama")) die("%s: the language model is not Llama (model_type %s)", path, mt && mt->t == J_STR ? mt->str : "?");
    if (!mv || mv->t != J_STR || strncmp(mv->str, "siglip", 6)) die("%s: the vision tower is not SigLIP (model_type %s)", path, mv && mv->t == J_STR ? mv->str : "?");
    memset(c, 0, sizeof *c);
    c->D = (int)jnum(t, "hidden_size", 0); c->nl = (int)jnum(t, "num_hidden_layers", 0);
    c->nh = (int)jnum(t, "num_attention_heads", 0); c->nkv = (int)jnum(t, "num_key_value_heads", c->nh);
    c->hd = (int)jnum(t, "head_dim", c->nh ? c->D / c->nh : 0); c->I = (int)jnum(t, "intermediate_size", 0);
    c->V = (int)jnum(t, "vocab_size", 0); c->eps = (float)jnum(t, "rms_norm_eps", 1e-5);
    c->theta = jnum(t, "rope_theta", 10000.0);
    /* the rope description: `rope_scaling` in older exports, `rope_parameters` in transformers 5's */
    jval *rs = jobj(t, "rope_scaling"); if (!rs) rs = jobj(t, "rope_parameters");
    if (rs) {
        c->theta = jnum(rs, "rope_theta", c->theta);
        jval *ty = json_get(rs, "rope_type"); if (!ty) ty = json_get(rs, "type");
        if (ty && ty->t == J_STR && !strcmp(ty->str, "llama3")) {
            c->rope_scaled = 1; c->rs_factor = jnum(rs, "factor", 8.0); c->rs_low = jnum(rs, "low_freq_factor", 1.0);
            c->rs_high = jnum(rs, "high_freq_factor", 4.0); c->rs_orig = (int)jnum(rs, "original_max_position_embeddings", 8192);
        } else if (ty && ty->t == J_STR && strcmp(ty->str, "default")) die("%s: rope type %s is not supported", path, ty->str);
    }
    if (c->D <= 0 || c->nl <= 0 || c->nh <= 0 || c->nkv <= 0 || c->hd <= 0 || c->I <= 0 || c->V <= 0 || c->nh % c->nkv || c->hd % 2)
        die("%s: implausible text_config", path);
    jval *eos = json_get(t, "eos_token_id");
    if (!eos) eos = json_get(root, "eos_token_id");
    if (eos && eos->t == J_NUM) c->stop[c->n_stop++] = (int)eos->num;
    else if (eos && eos->t == J_ARR) for (int i = 0; i < eos->len && c->n_stop < 8; i++) if (eos->kids[i]->t == J_NUM) c->stop[c->n_stop++] = (int)eos->kids[i]->num;
    /* the generation config's stop tokens, when it has them (Llama's: end of text, end of message, end of turn) */
    snprintf(path, sizeof path, "%s/generation_config.json", snap);
    char *gtext = read_file(path);
    if (gtext) {
        char *garena = NULL; jval *g = json_parse(gtext, &garena);
        jval *ge = g ? json_get(g, "eos_token_id") : NULL;
        if (ge && ge->t == J_ARR) { c->n_stop = 0; for (int i = 0; i < ge->len && c->n_stop < 8; i++) if (ge->kids[i]->t == J_NUM) c->stop[c->n_stop++] = (int)ge->kids[i]->num; }
        else if (ge && ge->t == J_NUM) { c->n_stop = 0; c->stop[c->n_stop++] = (int)ge->num; }
        free(gtext);
    }
    c->vD = (int)jnum(v, "hidden_size", 0); c->vnl = (int)jnum(v, "num_hidden_layers", 0); c->vnh = (int)jnum(v, "num_attention_heads", 0);
    c->vI = (int)jnum(v, "intermediate_size", 0); c->vimg = (int)jnum(v, "image_size", 0); c->vpatch = (int)jnum(v, "patch_size", 0);
    c->veps = (float)jnum(v, "layer_norm_eps", 1e-6);
    if (c->vD <= 0 || c->vnl <= 0 || c->vnh <= 0 || c->vD % c->vnh || c->vI <= 0 || c->vpatch <= 0 || c->vimg < c->vpatch || (int)jnum(v, "num_channels", 3) != 3)
        die("%s: implausible vision_config", path);
    jval *act = json_get(v, "hidden_act");
    if (act && act->t == J_STR && strcmp(act->str, "gelu_pytorch_tanh")) die("%s: the tower's activation %s is not supported", path, act->str);
    jval *pact = json_get(root, "projector_hidden_act");
    if (pact && pact->t == J_STR && strcmp(pact->str, "gelu")) die("%s: the projector's activation %s is not supported", path, pact->str);
    c->vP = (c->vimg / c->vpatch) * (c->vimg / c->vpatch);      /* the patch convolution has no padding: a remainder (384 = 27 x 14 + 6) is dropped */
    int fl = (int)jnum(root, "vision_feature_layer", -2);
    int idx = fl < 0 ? c->vnl + 1 + fl : fl;                 /* hidden_states[idx]: the output of idx layers */
    if (idx < 0 || idx > c->vnl) die("%s: vision_feature_layer %d is out of range", path, fl);
    c->vrun = idx;
    jval *sel = json_get(root, "vision_feature_select_strategy");
    c->drop_first = sel && sel->t == J_STR && !strcmp(sel->str, "default");
    jval *pb = json_get(root, "multimodal_projector_bias");
    c->proj_bias = pb && pb->t == J_BOOL ? pb->boolean : 1;
    c->img_id = (int)jnum(root, "image_token_index", -1);
    c->n_img = c->vP - (c->drop_first ? 1 : 0);
    free(text);
}

/* ---- the model ------------------------------------------------------------------------------------ */

typedef struct { Lin q, k, v, o, gate, up, down; float *ln1, *ln2; } Layer;
typedef struct { Lin q, k, v, o, fc1, fc2; float *l1w, *l1b, *l2w, *l2b; } VLayer;
typedef struct {
    Cfg c;
    uint16_t *embed;                 /* [V][D] bf16 */
    float *embed_f;                  /* or f32, for a checkpoint not stored as bf16 */
    Layer *L; float *norm; Lin head;
    VLayer *VL; Lin patch; float *pos;     /* the tower: patch convolution as a linear, learned positions */
    Lin p1, p2;                      /* projector */
    float *inv_freq;                 /* [hd/2] */
    int ctx;
    int loaded;
} Model;

/* which of the layouts a checkpoint uses for its tensor names: the original `language_model.model.` and
 * `vision_tower.vision_model.`, or the newer `model.language_model.` and `vision_tower.` */
static const char *pick_prefix(shards *S, const char *const *cands, const char *probe, char *buf, size_t n){
    for (int i = 0; cands[i]; i++) {
        snprintf(buf, n, "%s%s", cands[i], probe);
        if (st_find(S, buf)) return cands[i];
    }
    die("no tensor named like %s in the checkpoint", probe);
    return NULL;
}

static void rope_freqs(Model *m){
    const Cfg *c = &m->c; int h2 = c->hd / 2;
    m->inv_freq = xmalloc(sizeof(float) * (size_t)h2);
    for (int i = 0; i < h2; i++) {
        double f = pow(c->theta, -(double)(2 * i) / c->hd);
        if (c->rope_scaled) {
            double wl = 6.283185307179586 / f, lo = c->rs_orig / c->rs_low, hi = c->rs_orig / c->rs_high;
            if (wl > lo) f = f / c->rs_factor;
            else if (!(wl < hi)) {
                double smooth = ((double)c->rs_orig / wl - c->rs_low) / (c->rs_high - c->rs_low);
                f = (1.0 - smooth) * f / c->rs_factor + smooth * f;
            }
        }
        m->inv_freq[i] = (float)f;
    }
}

static void model_load(Model *m, const char *snap, int ctx){
    memset(m, 0, sizeof *m);
    load_cfg(&m->c, snap);
    Cfg *c = &m->c; m->ctx = ctx;
    shards S; memset(&S, 0, sizeof S);
    st_init(&S, snap);
    double t0 = now_s();
    char n[320];
    static const char *const lm_cands[] = { "language_model.model.", "model.language_model.", "model.", NULL };
    static const char *const vt_cands[] = { "vision_tower.vision_model.", "vision_tower.", "model.vision_tower.vision_model.", "model.vision_tower.", NULL };
    static const char *const pj_cands[] = { "multi_modal_projector.", "model.multi_modal_projector.", NULL };
    static const char *const hd_cands[] = { "language_model.lm_head.weight", "lm_head.weight", "model.lm_head.weight", NULL };
    const char *lp = pick_prefix(&S, lm_cands, "embed_tokens.weight", n, sizeof n);
    const char *vp = pick_prefix(&S, vt_cands, "embeddings.patch_embedding.weight", n, sizeof n);
    const char *pp = pick_prefix(&S, pj_cands, "linear_1.weight", n, sizeof n);
    const char *hn = NULL; for (int i = 0; hd_cands[i]; i++) if (st_find(&S, hd_cands[i])) { hn = hd_cands[i]; break; }
    int tied = !hn;
    const int D = c->D, kvd = c->nkv * c->hd, qd = c->nh * c->hd, bits = g_bits;
    /* the embedding table, as stored */
    snprintf(n, sizeof n, "%sembed_tokens.weight", lp);
    st_tensor *et = need_tensor(&S, n, c->V, D);
    if (et->dtype == 0 && et->nbytes == (int64_t)c->V * D * 2) {
        m->embed = xmalloc((size_t)c->V * D * 2);
        st_read_raw_cap(&S, n, m->embed, (int64_t)c->V * D * 2, 1);
    } else {
        m->embed_f = fmalloc((size_t)c->V * D);
        st_read_f32_cap(&S, n, m->embed_f, (int64_t)c->V * D, 1);
    }
    m->L = calloc((size_t)c->nl, sizeof(Layer));
    #define NAME(...) (snprintf(n, sizeof n, __VA_ARGS__), n)
    for (int l = 0; l < c->nl; l++) {
        Layer *y = &m->L[l];
        lin_load(&S, NAME("%slayers.%d.self_attn.q_proj.weight", lp, l), qd, D, bits, &y->q);
        lin_load(&S, NAME("%slayers.%d.self_attn.k_proj.weight", lp, l), kvd, D, bits, &y->k);
        lin_load(&S, NAME("%slayers.%d.self_attn.v_proj.weight", lp, l), kvd, D, bits, &y->v);
        lin_load(&S, NAME("%slayers.%d.self_attn.o_proj.weight", lp, l), D, qd, bits, &y->o);
        lin_load(&S, NAME("%slayers.%d.mlp.gate_proj.weight", lp, l), c->I, D, bits, &y->gate);
        lin_load(&S, NAME("%slayers.%d.mlp.up_proj.weight", lp, l), c->I, D, bits, &y->up);
        lin_load(&S, NAME("%slayers.%d.mlp.down_proj.weight", lp, l), D, c->I, bits, &y->down);
        y->ln1 = vec_load(&S, NAME("%slayers.%d.input_layernorm.weight", lp, l), D);
        y->ln2 = vec_load(&S, NAME("%slayers.%d.post_attention_layernorm.weight", lp, l), D);
        Lin *all[] = { &y->q, &y->k, &y->v, &y->o, &y->gate, &y->up, &y->down };
        for (int i = 0; i < 7; i++) all[i]->gpu = 1;
    }
    m->norm = vec_load(&S, NAME("%snorm.weight", lp), D);
    if (tied) {                          /* tie_word_embeddings: the head is the embedding table */
        snprintf(n, sizeof n, "%sembed_tokens.weight", lp);
        lin_load(&S, n, c->V, D, bits, &m->head);
    } else lin_load(&S, hn, c->V, D, bits, &m->head);
    m->head.gpu = 1;
    /* the tower, f32: 0.4B parameters, and the picture's features want the precision */
    const int vD = c->vD, vI = c->vI, kp = 3 * c->vpatch * c->vpatch;
    lin_load(&S, NAME("%sembeddings.patch_embedding.weight", vp), vD, kp, 32, &m->patch);
    m->patch.bias = vec_load(&S, NAME("%sembeddings.patch_embedding.bias", vp), vD);
    m->pos = fmalloc((size_t)c->vP * vD);
    need_tensor(&S, NAME("%sembeddings.position_embedding.weight", vp), c->vP, vD);
    st_read_f32_cap(&S, n, m->pos, (int64_t)c->vP * vD, 1);
    m->VL = calloc((size_t)c->vrun ? (size_t)c->vrun : 1, sizeof(VLayer));
    for (int l = 0; l < c->vrun; l++) {
        VLayer *y = &m->VL[l];
        lin_load(&S, NAME("%sencoder.layers.%d.self_attn.q_proj.weight", vp, l), vD, vD, 32, &y->q);
        y->q.bias = vec_load(&S, NAME("%sencoder.layers.%d.self_attn.q_proj.bias", vp, l), vD);
        lin_load(&S, NAME("%sencoder.layers.%d.self_attn.k_proj.weight", vp, l), vD, vD, 32, &y->k);
        y->k.bias = vec_load(&S, NAME("%sencoder.layers.%d.self_attn.k_proj.bias", vp, l), vD);
        lin_load(&S, NAME("%sencoder.layers.%d.self_attn.v_proj.weight", vp, l), vD, vD, 32, &y->v);
        y->v.bias = vec_load(&S, NAME("%sencoder.layers.%d.self_attn.v_proj.bias", vp, l), vD);
        lin_load(&S, NAME("%sencoder.layers.%d.self_attn.out_proj.weight", vp, l), vD, vD, 32, &y->o);
        y->o.bias = vec_load(&S, NAME("%sencoder.layers.%d.self_attn.out_proj.bias", vp, l), vD);
        lin_load(&S, NAME("%sencoder.layers.%d.mlp.fc1.weight", vp, l), vI, vD, 32, &y->fc1);
        y->fc1.bias = vec_load(&S, NAME("%sencoder.layers.%d.mlp.fc1.bias", vp, l), vI);
        lin_load(&S, NAME("%sencoder.layers.%d.mlp.fc2.weight", vp, l), vD, vI, 32, &y->fc2);
        y->fc2.bias = vec_load(&S, NAME("%sencoder.layers.%d.mlp.fc2.bias", vp, l), vD);
        y->l1w = vec_load(&S, NAME("%sencoder.layers.%d.layer_norm1.weight", vp, l), vD);
        y->l1b = vec_load(&S, NAME("%sencoder.layers.%d.layer_norm1.bias", vp, l), vD);
        y->l2w = vec_load(&S, NAME("%sencoder.layers.%d.layer_norm2.weight", vp, l), vD);
        y->l2b = vec_load(&S, NAME("%sencoder.layers.%d.layer_norm2.bias", vp, l), vD);
    }
    lin_load(&S, NAME("%slinear_1.weight", pp), D, vD, 32, &m->p1);
    lin_load(&S, NAME("%slinear_2.weight", pp), D, D, 32, &m->p2);
    if (c->proj_bias) {
        m->p1.bias = vec_load(&S, NAME("%slinear_1.bias", pp), D);
        m->p2.bias = vec_load(&S, NAME("%slinear_2.bias", pp), D);
    }
    #undef NAME
    st_destroy(&S);
    rope_freqs(m);
    if (g_prof) { fprintf(stderr, "[joycaption] rope theta %g scaled %d orig %d inv_freq:", m->c.theta, m->c.rope_scaled, m->c.rs_orig); for (int i = 0; i < m->c.hd / 2; i++) fprintf(stderr, " %.6g", m->inv_freq[i]); fprintf(stderr, "\n"); }
    m->loaded = 1;
    size_t bytes = lin_bytes(&m->head) + (m->embed ? (size_t)c->V * D * 2 : (size_t)c->V * D * 4);
    for (int l = 0; l < c->nl; l++) {
        Layer *y = &m->L[l]; bytes += lin_bytes(&y->q) + lin_bytes(&y->k) + lin_bytes(&y->v) + lin_bytes(&y->o) + lin_bytes(&y->gate) + lin_bytes(&y->up) + lin_bytes(&y->down);
    }
    fprintf(stderr, "[joycaption] %d-layer Llama (%d wide, %d heads over %d) and a %d-layer tower (%d wide, %d tokens a picture, %d layers run), %.2f GB resident, %.1f s\n",
            c->nl, D, c->nh, c->nkv, c->vnl, vD, c->n_img, c->vrun, bytes / 1e9, now_s() - t0);
}

/* ---- the vision tower and the projector ------------------------------------------------------------ */

/* pix: the picture as the processor leaves it before normalising, RGB bytes [vimg][vimg][3]. Returns the language model's
 * input rows [n_img][D] (malloc). If trace is not NULL, trace[0] = the embeddings, [1] = after layer 0, [2] = the chosen
 * hidden state, [3] = the projector's output (all [P][..] buffers owned by the caller). */
#ifdef COLI_VULKAN
static float *jct_encode(Model *m, const float *patches, float **trace);   /* joycaption_vis.h: the tower on the device */
#endif
static float *vision_encode(Model *m, const uint8_t *pix, float **trace){
    const Cfg *c = &m->c; const int P = c->vP, vD = c->vD, vI = c->vI, ps = c->vpatch, W = c->vimg, gw = W / ps, kp = 3 * ps * ps;
    float *patches = fmalloc((size_t)P * kp);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < P; p++) {
        int py = p / gw, px = p % gw; float *o = patches + (size_t)p * kp;
        for (int ch = 0; ch < 3; ch++)
            for (int ky = 0; ky < ps; ky++)
                for (int kx = 0; kx < ps; kx++) {
                    float x = (float)(pix[((size_t)(py * ps + ky) * W + px * ps + kx) * 3 + ch] * 0.00392156862745098);   /* rescale, then (x - 0.5) / 0.5 */
                    o[ch * ps * ps + ky * ps + kx] = (x - 0.5f) / 0.5f;
                }
    }
#ifdef COLI_VULKAN
    {   /* the whole tower on the device when the chain is on; the rows are the CPU's to rounding */
        float *dev = jct_encode(m, patches, trace);
        if (dev) { free(patches); return dev; }
    }
#endif
    float *x = fmalloc((size_t)P * vD);
    linear(x, patches, P, &m->patch);
    free(patches);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)P * vD; i++) x[i] += m->pos[i];
    if (trace && trace[0]) memcpy(trace[0], x, (size_t)P * vD * 4);
    float *h = fmalloc((size_t)P * vD), *q = fmalloc((size_t)P * vD), *k = fmalloc((size_t)P * vD), *v = fmalloc((size_t)P * vD);
    float *a = fmalloc((size_t)P * vD), *f = fmalloc((size_t)P * vI);
    for (int l = 0; l < c->vrun; l++) {
        VLayer *y = &m->VL[l];
        layernorm_rows(h, x, y->l1w, y->l1b, P, vD, c->veps);
        linear(q, h, P, &y->q); linear(k, h, P, &y->k); linear(v, h, P, &y->v);
        attention(a, vD, q, vD, P, k, v, vD, P, c->vnh, c->vnh, vD / c->vnh, -1);
        linear(h, a, P, &y->o);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)P * vD; i++) x[i] += h[i];
        layernorm_rows(h, x, y->l2w, y->l2b, P, vD, c->veps);
        linear(f, h, P, &y->fc1);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)P * vI; i++) f[i] = gelu_tanh(f[i]);
        linear(h, f, P, &y->fc2);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)P * vD; i++) x[i] += h[i];
        if (l == 0 && trace && trace[1]) memcpy(trace[1], x, (size_t)P * vD * 4);
    }
    if (trace && trace[2]) memcpy(trace[2], x, (size_t)P * vD * 4);
    const int D = c->D, first = c->drop_first ? 1 : 0, n = P - first;
    float *t1 = fmalloc((size_t)n * D), *out = fmalloc((size_t)n * D);
    linear(t1, x + (size_t)first * vD, n, &m->p1);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n * D; i++) t1[i] = gelu_erf(t1[i]);
    linear(out, t1, n, &m->p2);
    if (trace && trace[3]) memcpy(trace[3], out, (size_t)n * D * 4);
    free(x); free(h); free(q); free(k); free(v); free(a); free(f); free(t1);
    return out;
}

/* ---- the language model ---------------------------------------------------------------------------- */

typedef struct { float **K, **V; kv_prefix kvp; } Seq;       /* one conversation's keys and values, [ctx][nkv*hd] per layer */

static void seq_init(Model *m, Seq *q){
    const Cfg *c = &m->c; size_t per = (size_t)m->ctx * c->nkv * c->hd;
    q->K = calloc((size_t)c->nl, sizeof(float *)); q->V = calloc((size_t)c->nl, sizeof(float *));
    for (int l = 0; l < c->nl; l++) { q->K[l] = fmalloc(per); q->V[l] = fmalloc(per); }
    memset(&q->kvp, 0, sizeof q->kvp);
    kv_prefix_alloc(&q->kvp, m->ctx);
}

typedef struct { int start, ntok; uint8_t *pix; float *feat; uint64_t key; } ImgSpan;

#ifdef COLI_VULKAN
#include "joycaption_chain.h"   /* the layers on the device, a step at a time */
#include "joycaption_vis.h"     /* the tower and the projector on the device, a picture at a time */
#endif

static const ImgSpan *span_at(const ImgSpan *sp, int nsp, int p){
    for (int i = 0; i < nsp; i++) if (p >= sp[i].start && p < sp[i].start + sp[i].ntok) return &sp[i];
    return NULL;
}

/* rotate_half RoPE on rows x[S][heads*hd] at positions pos0..: out[i] = x[i] c - x[i + hd/2] s, out[i + hd/2] = x[i + hd/2] c + x[i] s */
static void rope_rows(const Model *m, float *x, int S, int heads, int pos0){
    const int hd = m->c.hd, h2 = hd / 2, ld = heads * hd;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < S; t++) {
        double pos = (double)(pos0 + t);
        float cs[512], sn[512];
        for (int i = 0; i < h2; i++) { double a = pos * m->inv_freq[i]; cs[i] = (float)cos(a); sn[i] = (float)sin(a); }
        for (int h = 0; h < heads; h++) {
            float *r = x + (int64_t)t * ld + (int64_t)h * hd;
            for (int i = 0; i < h2; i++) {
                float a = r[i], b = r[i + h2];
                r[i] = a * cs[i] - b * sn[i]; r[i + h2] = b * cs[i] + a * sn[i];
            }
        }
    }
}

/* S rows at positions pos0..pos0+S-1: ids[S] are tokens, except the rows a picture covers, which take its features. Returns
 * the logits of the last row [V] (malloc), or, when `all` is not NULL, fills all[S][V] with every row's. */
static float *forward(Model *m, Seq *q, const int *ids, int S, int pos0, const ImgSpan *sp, int nsp, float *all){
    const Cfg *c = &m->c; const int D = c->D, qd = c->nh * c->hd, kvd = c->nkv * c->hd, I = c->I;
    float *x = fmalloc((size_t)S * D);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < S; t++) {
        const ImgSpan *g = span_at(sp, nsp, pos0 + t);
        float *o = x + (size_t)t * D;
        if (g && g->feat) { memcpy(o, g->feat + (size_t)(pos0 + t - g->start) * D, (size_t)D * 4); continue; }
        int id = ids[t];
        if (id < 0 || id >= c->V) id = 0;
        if (m->embed) { const uint16_t *e = m->embed + (size_t)id * D; for (int i = 0; i < D; i++) { union { uint32_t u; float f; } v; v.u = (uint32_t)e[i] << 16; o[i] = v.f; } }
        else memcpy(o, m->embed_f + (size_t)id * D, (size_t)D * 4);
    }
    float *h = fmalloc((size_t)S * D), *qq = fmalloc((size_t)S * qd), *k = fmalloc((size_t)S * kvd), *v = fmalloc((size_t)S * kvd);
    float *a = fmalloc((size_t)S * qd), *gt = fmalloc((size_t)S * I), *up = fmalloc((size_t)S * I);
    if (g_tap_emb) memcpy(g_tap_emb, x, (size_t)S * D * 4);
#ifdef COLI_VULKAN
    {   /* the whole step on the device when the chain takes it; its new keys and values are in the host's cache then */
        float *lg = NULL;
        if (jcc_forward(m, q, x, S, pos0, all, &lg)) { free(x); free(h); free(qq); free(k); free(v); free(a); free(gt); free(up); return all ? NULL : lg; }
        jcc_cpu_step(q, pos0);
    }
#endif
    for (int l = 0; l < c->nl; l++) {
        Layer *y = &m->L[l];
        rmsnorm_rows(h, x, y->ln1, S, D, c->eps);
        linear(qq, h, S, &y->q); linear(k, h, S, &y->k); linear(v, h, S, &y->v);
        rope_rows(m, qq, S, c->nh, pos0); rope_rows(m, k, S, c->nkv, pos0);
        memcpy(q->K[l] + (size_t)pos0 * kvd, k, (size_t)S * kvd * 4);
        memcpy(q->V[l] + (size_t)pos0 * kvd, v, (size_t)S * kvd * 4);
        attention_any(a, qd, qq, qd, S, q->K[l], q->V[l], kvd, pos0 + S, c->nh, c->nkv, c->hd, pos0);
        linear(h, a, S, &y->o);
        if (l == 0 && g_tap_attn) memcpy(g_tap_attn, h, (size_t)S * D * 4);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)S * D; i++) x[i] += h[i];
        rmsnorm_rows(h, x, y->ln2, S, D, c->eps);
        linear(gt, h, S, &y->gate); linear(up, h, S, &y->up);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)S * I; i++) gt[i] = silu(gt[i]) * up[i];
        linear(h, gt, S, &y->down);
        if (l == 0 && g_tap_mlp) memcpy(g_tap_mlp, h, (size_t)S * D * 4);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)S * D; i++) x[i] += h[i];
        if (g_tap && g_tap[l]) memcpy(g_tap[l], x, (size_t)S * D * 4);
    }
    float *out;
    if (all) {
        rmsnorm_rows(h, x, m->norm, S, D, c->eps);
        linear(all, h, S, &m->head);
        out = NULL;
    } else {
        rmsnorm_rows(h, x + (size_t)(S - 1) * D, m->norm, 1, D, c->eps);
        out = fmalloc((size_t)c->V);
        linear(out, h, 1, &m->head);
    }
    free(x); free(h); free(qq); free(k); free(v); free(a); free(gt); free(up);
    return out;
}

/* ---- sampling ------------------------------------------------------------------------------------- */

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static double rndu(void){ g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (double)(g_rng >> 11) / 9007199254740992.0; }
static int argmax_v(const float *lo, int V){ int b = 0; for (int i = 1; i < V; i++) if (lo[i] > lo[b]) b = i; return b; }
typedef struct { float v; int i; } VI;
static int cmp_vi(const void *a, const void *b){ float x = ((const VI *)a)->v, y = ((const VI *)b)->v; return x < y ? 1 : x > y ? -1 : 0; }

/* temperature, then nucleus (top_p); top_k > 0 keeps only the k most likely first. temp <= 0 is greedy. */
static int pick_token(const float *lo, int V, float temp, float top_p, int top_k){
    if (temp <= 0.f) return argmax_v(lo, V);
    VI *c = xmalloc((size_t)V * sizeof(VI));
    for (int i = 0; i < V; i++) { c[i].v = lo[i]; c[i].i = i; }
    int n = V;
    if (top_k > 0 && top_k < V) {                      /* the k largest, by a partial selection pass */
        float lo_v = c[0].v, hi_v = c[0].v;
        for (int i = 1; i < V; i++) { if (c[i].v < lo_v) lo_v = c[i].v; if (c[i].v > hi_v) hi_v = c[i].v; }
        float a = lo_v, b = hi_v;
        for (int it = 0; it < 40; it++) {              /* bisect the threshold that leaves about k */
            float mid = 0.5f * (a + b); int cnt = 0;
            for (int i = 0; i < V; i++) cnt += c[i].v >= mid;
            if (cnt > top_k) a = mid; else b = mid;
        }
        int w = 0; for (int i = 0; i < V; i++) if (c[i].v >= b) c[w++] = c[i];
        if (w == 0) { w = 1; c[0].v = hi_v; }
        n = w;
    }
    qsort(c, (size_t)n, sizeof(VI), cmp_vi);
    float mx = c[0].v, sum = 0.f;
    for (int i = 0; i < n; i++) { c[i].v = expf((c[i].v - mx) / temp); sum += c[i].v; }
    float cum = 0.f; int keep = n;
    for (int i = 0; i < n; i++) { cum += c[i].v / sum; if (top_p > 0.f && top_p < 1.f && cum >= top_p) { keep = i + 1; break; } }
    float tot = 0.f; for (int i = 0; i < keep; i++) tot += c[i].v;
    double r = rndu() * tot; int pick = c[keep - 1].i;
    for (int i = 0; i < keep; i++) { r -= c[i].v; if (r <= 0) { pick = c[i].i; break; } }
    free(c);
    return pick;
}
static int is_stop(const Cfg *c, int t){ for (int i = 0; i < c->n_stop; i++) if (c->stop[i] == t) return 1; return 0; }

/* ---- the oracle: every stage against a reference dump (tools/make_llava_tiny.py) ---------------------- */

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
static double oracle_limit(double f32, double bf16, double i8){ return g_bits == 32 ? f32 : g_bits == 16 ? bf16 : i8; }

static int load_tok(Tok *T, const char *snap){
    char tp[2048]; snprintf(tp, sizeof tp, "%s/tokenizer.json", snap);
    tok_load(T, tp);
    return 1;
}

/* The HF tokenizer's ids for a set of strings: file is JSON with "tok_cases": [{"text", "ids"}, ...]. 0 when they all agree. */
static int check_tokenizer(Tok *T, const char *path){
    char *text = read_file(path); char *arena = NULL; jval *j = text ? json_parse(text, &arena) : NULL;
    jval *cases = j ? json_get(j, "tok_cases") : NULL;
    int bad = 0, nc = 0;
    for (int i = 0; cases && cases->t == J_ARR && i < cases->len; i++) {
        jval *cs = cases->kids[i], *s = json_get(cs, "text"), *ids = json_get(cs, "ids");
        if (!s || !ids || s->t != J_STR || ids->t != J_ARR) continue;
        int cap = (int)strlen(s->str) + 16;
        int *out = xmalloc(sizeof(int) * (size_t)cap); int n = tok_encode(T, s->str, (int)strlen(s->str), out, cap);
        int same = n == ids->len;
        for (int k = 0; same && k < n; k++) same = (double)out[k] == ids->kids[k]->num;
        nc++; if (!same) { bad++; fprintf(stderr, "[oracle] tokenizer: \"%.60s\" -> %d ids, HF %d ids: DIFFERENT\n", s->str, n, ids->len); }
        free(out);
    }
    fprintf(stderr, "[oracle] %-26s %d strings, %s\n", "tokenizer", nc, bad ? "DIFFERENT" : "identical to the reference");
    free(text);
    return bad || !nc;
}

static int run_oracle(Model *m, const char *snap, const char *refdir){
    shards R; memset(&R, 0, sizeof R);
    st_init(&R, refdir);
    const Cfg *c = &m->c;
    int rc = 0;
    /* 1. the tokenizer: the HF tokenizer's ids for a set of strings (ref.json) */
    static Tok T; load_tok(&T, snap);
    { char path[2048]; snprintf(path, sizeof path, "%s/ref.json", refdir); if (check_tokenizer(&T, path)) rc = 1; }
    /* 2. the tower and the projector, from the reference's own pixels */
    int64_t npx = 0, nids = 0;
    float *pv = ref_tensor(&R, "pixel_values", &npx), *idf = ref_tensor(&R, "input_ids", &nids);
    if (!pv || !idf || npx != 3LL * c->vimg * c->vimg) { fprintf(stderr, "[oracle] bad pixel_values/input_ids in the dump\n"); return 1; }
    int W = c->vimg;
    uint8_t *pix = xmalloc((size_t)W * W * 3);
    for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) for (int ch = 0; ch < 3; ch++) {
        float p = pv[((size_t)ch * W + y) * W + x];
        pix[((size_t)y * W + x) * 3 + ch] = (uint8_t)(int)floorf((p * 0.5f + 0.5f) * 255.f + 0.5f);
    }
    const int P = c->vP, vD = c->vD, D = c->D;
    float *tr[4] = { fmalloc((size_t)P * vD), fmalloc((size_t)P * vD), fmalloc((size_t)P * vD), fmalloc((size_t)c->n_img * D) };
    double t0 = now_s();
    float *feat = vision_encode(m, pix, tr);
    fprintf(stderr, "[oracle] vision tower + projector %.2f s\n", now_s() - t0);
    {
        struct { const char *name; const float *got; size_t n; double lim; } rows[] = {
            { "vis_embeddings", tr[0], (size_t)P * vD, oracle_limit(2e-6, 2e-6, 2e-6) },
            { "vis_layer0", tr[1], (size_t)P * vD, oracle_limit(2e-6, 2e-6, 2e-6) },
            { "vis_m2", tr[2], (size_t)P * vD, oracle_limit(4e-6, 4e-6, 4e-6) },
            { "proj", tr[3], (size_t)c->n_img * D, oracle_limit(4e-6, 4e-6, 4e-6) },
        };
        for (int i = 0; i < 4; i++) {
            int64_t nn = 0; float *want = ref_tensor(&R, rows[i].name, &nn);
            if (!want || (size_t)nn != rows[i].n) { fprintf(stderr, "[oracle] %s: missing or the wrong size in the dump\n", rows[i].name); rc = 1; free(want); continue; }
            double r = cmp(rows[i].name, rows[i].got, want, rows[i].n);
            if (!(r < rows[i].lim)) { fprintf(stderr, "[oracle] %s: rel %.3e is over %.1e\n", rows[i].name, r, rows[i].lim); rc = 1; }
            free(want);
        }
    }
    /* 3. the prompt through the language model: every position's logits, the picture's rows from our projector */
    int n = (int)nids, V = c->V;
    int *ids = xmalloc(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) ids[i] = (int)idf[i];
    ImgSpan sp[1]; int nsp = 0;
    for (int i = 0; i < n;) { if (ids[i] != c->img_id) { i++; continue; } int j = i; while (j < n && ids[j] == c->img_id) j++; sp[0] = (ImgSpan){ i, j - i, NULL, feat, 0 }; nsp = 1; i = j; }
    if (nsp != 1 || sp[0].ntok != c->n_img) { fprintf(stderr, "[oracle] the prompt has no run of %d picture tokens\n", c->n_img); return 1; }
    Seq seq; seq_init(m, &seq);
    float *all = fmalloc((size_t)n * V);
    t0 = now_s();
    forward(m, &seq, ids, n, 0, sp, nsp, all);
    fprintf(stderr, "[oracle] prefill of %d tokens %.2f s\n", n, now_s() - t0);
    {
        int64_t nn = 0; float *want = ref_tensor(&R, "logits", &nn);
        double lim = oracle_limit(2e-5, 2e-5, 0.1);
        if (!want || nn != (int64_t)n * V) { fprintf(stderr, "[oracle] bad logits in the dump\n"); rc = 1; }
        else {
            double r = cmp("logits (all positions)", all, want, (size_t)nn);
            if (!(r < lim)) { fprintf(stderr, "[oracle] logits: rel %.3e is over %.1e\n", r, lim); rc = 1; }
            /* the same prompt in chunks, as the serve loop reads it: the last row's logits must not depend on the chunking */
            Seq s2; seq_init(m, &s2);
            int done = 0; float *lo = NULL; int step = n / 3 + 1;
            while (done < n) { int k = n - done < step ? n - done : step; free(lo); lo = forward(m, &s2, ids + done, k, done, sp, nsp, NULL); done += k; }
            double r2 = cmp("logits (chunked, last row)", lo, want + (size_t)(n - 1) * V, (size_t)V);
            if (!(r2 < lim)) { fprintf(stderr, "[oracle] chunked logits: rel %.3e is over %.1e\n", r2, lim); rc = 1; }
            free(lo);
        }
        free(want);
    }
    /* 4. a decode: the reference's greedy tokens fed one at a time on the KV the prefill left; each step's logits against the
     * teacher-forced pass, and our own greedy choice against the reference's */
    {
        int64_t ng = 0, nl = 0; float *gen = ref_tensor(&R, "gen_ids", &ng), *lg = ref_tensor(&R, "logits_gen", &nl);
        if (!gen || !lg || nl != ng * V) { fprintf(stderr, "[oracle] bad gen_ids/logits_gen in the dump\n"); rc = 1; }
        else {
            double lim = oracle_limit(3e-5, 3e-5, 0.1), worst = 0; int agree = 1;
            for (int g = 0; g < ng; g++) {
                float *lo = g == 0 ? all + (size_t)(n - 1) * V : NULL, *own = NULL;
                if (g > 0) { int tok = (int)gen[g - 1]; own = forward(m, &seq, &tok, 1, n + g - 1, sp, nsp, NULL); lo = own; }
                double r = cmp("decode step", lo, lg + (size_t)g * V, (size_t)V);
                if (r > worst) worst = r;
                { int best = -1; for (int i = 0; i < V; i++) if (!is_stop(c, i) && (best < 0 || lo[i] > lo[best])) best = i;   /* the reference generated with its stop tokens held back (min_new_tokens) */
                  if (best != (int)gen[g]) agree = 0; }
                free(own);
            }
            fprintf(stderr, "[oracle] %-26s %d steps, worst rel %.3e, greedy tokens %s\n", "decode", (int)ng, worst, agree ? "identical to the reference" : "DIFFERENT");
            if (!(worst < lim) || !agree) rc = 1;
        }
        free(gen); free(lg);
    }
    /* 5. a prompt with no picture */
    {
        int64_t nt = 0, nl = 0; float *tid = ref_tensor(&R, "ids_text", &nt), *tl = ref_tensor(&R, "logits_text", &nl);
        if (!tid || !tl || nl != nt * V) { fprintf(stderr, "[oracle] bad ids_text/logits_text in the dump\n"); rc = 1; }
        else {
            int *ti = xmalloc(sizeof(int) * (size_t)nt); for (int i = 0; i < nt; i++) ti[i] = (int)tid[i];
            Seq s3; seq_init(m, &s3);
            float *al = fmalloc((size_t)nt * V);
            float **taps = calloc((size_t)c->nl, sizeof(float *));
            for (int l = 0; l < c->nl; l++) taps[l] = fmalloc((size_t)nt * D);
            g_tap = taps; g_tap_emb = fmalloc((size_t)nt * D); g_tap_attn = fmalloc((size_t)nt * D); g_tap_mlp = fmalloc((size_t)nt * D);
            forward(m, &s3, ti, (int)nt, 0, NULL, 0, al);
            g_tap = NULL;
            { int64_t na = 0; float *we = ref_tensor(&R, "text_hs0", &na); if (we && na == nt * D) cmp("embeddings", g_tap_emb, we, (size_t)na); free(we);
              float *wa = ref_tensor(&R, "text_l0_attn", &na); if (wa && na == nt * D) cmp("layer 0 attention", g_tap_attn, wa, (size_t)na);
              if (wa && na == nt * D && g_prof) for (int t = 0; t < nt && t < 40; t += 3) { double e = 0, w2 = 0; for (int i = 0; i < D; i++) { double d = g_tap_attn[(size_t)t * D + i] - wa[(size_t)t * D + i]; e += d * d; w2 += (double)wa[(size_t)t * D + i] * wa[(size_t)t * D + i]; } fprintf(stderr, "  row %d: rel %.3e\n", t, sqrt(e / (w2 > 0 ? w2 : 1))); }
              if (wa && g_prof) { fprintf(stderr, "  row 0 mine:"); for (int i = 0; i < 6; i++) fprintf(stderr, " %.5f", g_tap_attn[i]); fprintf(stderr, "\n  row 0 ref: "); for (int i = 0; i < 6; i++) fprintf(stderr, " %.5f", wa[i]); fprintf(stderr, "\n"); }
              free(wa);
              float *wm = ref_tensor(&R, "text_l0_mlp", &na); if (wm && na == nt * D) cmp("layer 0 mlp", g_tap_mlp, wm, (size_t)na); free(wm); }
            for (int l = 0; l < c->nl - 1; l++) {          /* the last layer's output is not in the dump (it comes normed) */
                char nm[40]; int64_t nh = 0; snprintf(nm, sizeof nm, "text_hs%d", l + 1);
                float *want = ref_tensor(&R, nm, &nh);
                if (want && nh == nt * D) cmp(nm, taps[l], want, (size_t)nh);
                free(want);
            }
            double r = cmp("logits (text only)", al, tl, (size_t)nl), lim = oracle_limit(2e-5, 2e-5, 0.1);
            if (!(r < lim)) { fprintf(stderr, "[oracle] text-only logits: rel %.3e is over %.1e\n", r, lim); rc = 1; }
            /* and our own tokenizer's ids for the reference's prompt text agree with HF's */
            char path[2048]; snprintf(path, sizeof path, "%s/prompt_text_only.txt", refdir);
            char *pt = read_file(path);
            if (pt) {
                int out[4096]; int k = 0; out[k++] = tok_id_of(&T, "<|begin_of_text|>");
                k += tok_encode(&T, pt, (int)strlen(pt), out + k, 4096 - k);
                int same = k == nt; for (int i = 0; same && i < k; i++) same = out[i] == ti[i];
                fprintf(stderr, "[oracle] %-26s %s\n", "prompt tokens (text only)", same ? "identical to the reference" : "DIFFERENT");
                if (!same) { int i0 = 0; while (i0 < k && i0 < nt && out[i0] == ti[i0]) i0++; fprintf(stderr, "[oracle]   %d ids against HF's %d; first difference at %d: ours %d, HF %d\n", k, (int)nt, i0, i0 < k ? out[i0] : -1, i0 < nt ? ti[i0] : -1); }
                if (!same) rc = 1;
                free(pt);
            }
            free(ti); free(al);
        }
        free(tid); free(tl);
    }
    /* 6. two pictures in two turns: each through the tower, each at its own run of placeholders, every position's logits, the
     * chunking not mattering, and a few decode steps on the KV the prefill left. Skipped when the dump has none (an older one). */
    {
        int64_t npm = 0, nim = 0;
        g_tap = NULL; g_tap_emb = g_tap_attn = g_tap_mlp = NULL;     /* stage 5's taps were sized for its prompt */
        float *pvm = ref_tensor(&R, "pixel_values_multi", &npm), *idm = ref_tensor(&R, "input_ids_multi", &nim);
        if (pvm && idm) {
            const size_t one = (size_t)3 * W * W;
            int nm = (int)nim; int *im = xmalloc(sizeof(int) * (size_t)nm);
            for (int i = 0; i < nm; i++) im[i] = (int)idm[i];
            ImgSpan spm[MAX_PICS]; int nspm = 0;
            for (int i = 0; i < nm;) { if (im[i] != c->img_id) { i++; continue; } int j = i; while (j < nm && im[j] == c->img_id) j++; if (nspm < MAX_PICS) spm[nspm] = (ImgSpan){ i, j - i, NULL, NULL, 0 }; nspm++; i = j; }
            if ((size_t)npm != (size_t)nspm * one || nspm < 2) { fprintf(stderr, "[oracle] multi: %d runs of placeholders and %lld pixel values\n", nspm, (long long)npm); rc = 1; }
            else {
                for (int k = 0; k < nspm; k++) {
                    uint8_t *px = xmalloc((size_t)W * W * 3);
                    for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) for (int ch = 0; ch < 3; ch++) {
                        float p = pvm[k * one + ((size_t)ch * W + y) * W + x];
                        px[((size_t)y * W + x) * 3 + ch] = (uint8_t)(int)floorf((p * 0.5f + 0.5f) * 255.f + 0.5f);
                    }
                    spm[k].feat = vision_encode(m, px, NULL); free(px);
                }
                Seq sm; seq_init(m, &sm);
                float *am = fmalloc((size_t)nm * V);
                forward(m, &sm, im, nm, 0, spm, nspm, am);
                int64_t nl = 0; float *wl = ref_tensor(&R, "logits_multi", &nl);
                double lim = oracle_limit(2e-5, 2e-5, 0.1);
                if (!wl || nl != (int64_t)nm * V) { fprintf(stderr, "[oracle] bad logits_multi in the dump\n"); rc = 1; }
                else {
                    double r = cmp("logits (two pictures)", am, wl, (size_t)nl);
                    if (!(r < lim)) { fprintf(stderr, "[oracle] two-picture logits: rel %.3e is over %.1e\n", r, lim); rc = 1; }
                    Seq s2; seq_init(m, &s2);
                    int done = 0; float *lo = NULL; int step = 37;       /* chunks that split both pictures */
                    while (done < nm) { int k = nm - done < step ? nm - done : step; free(lo); lo = forward(m, &s2, im + done, k, done, spm, nspm, NULL); done += k; }
                    double r2 = cmp("logits (two pictures, chunked)", lo, wl + (size_t)(nm - 1) * V, (size_t)V);
                    if (!(r2 < lim)) { fprintf(stderr, "[oracle] chunked two-picture logits: rel %.3e is over %.1e\n", r2, lim); rc = 1; }
                    free(lo);
                    int64_t ng = 0, ngl = 0; float *gen = ref_tensor(&R, "gen_ids_multi", &ng), *lg = ref_tensor(&R, "logits_gen_multi", &ngl);
                    if (gen && lg && ngl == ng * V) {
                        double worst = 0, dl = oracle_limit(3e-5, 3e-5, 0.1); int agree = 1;
                        for (int g = 0; g < ng; g++) {
                            float *own = NULL, *lg_ = am + (size_t)(nm - 1) * V;
                            if (g > 0) { int tok = (int)gen[g - 1]; own = forward(m, &sm, &tok, 1, nm + g - 1, spm, nspm, NULL); lg_ = own; }
                            double r3 = cmp("decode step (two pictures)", lg_, lg + (size_t)g * V, (size_t)V);
                            if (r3 > worst) worst = r3;
                            int best = -1; for (int i = 0; i < V; i++) if (!is_stop(c, i) && (best < 0 || lg_[i] > lg_[best])) best = i;
                            if (best != (int)gen[g]) agree = 0;
                            free(own);
                        }
                        fprintf(stderr, "[oracle] %-26s %d steps, worst rel %.3e, greedy tokens %s\n", "decode (two pictures)", (int)ng, worst, agree ? "identical to the reference" : "DIFFERENT");
                        if (!(worst < dl) || !agree) rc = 1;
                    } else { fprintf(stderr, "[oracle] bad gen_ids_multi/logits_gen_multi in the dump\n"); rc = 1; }
                    free(gen); free(lg);
                }
                free(wl); free(am);
                for (int k = 0; k < nspm; k++) free(spm[k].feat);
            }
            free(im);
        }
        free(pvm); free(idm);
    }
    fprintf(stderr, "[oracle] %s\n", rc ? "FAILED" : "all stages agree with the reference");
    return rc;
}

/* ---- serve --------------------------------------------------------------------------------------- */

typedef struct {
    int active, phase;                  /* phase 0 = prompt still being read, 1 = decoding */
    char id[COLI_SERVE_ID_CAP];
    int *ids, np, done_np;              /* prompt tokens, how many are in the KV */
    int gen, max_tok, limited, cancel;
    float temp, top_p;
    float *lo;
    double t0;
    int reuse;
    int *keys;                          /* what the cache records per prompt row: the ids, a picture's rows keyed by the picture */
    ImgSpan *sp; int nsp;               /* the prompt's pictures */
    Cn *cn;                             /* the request's grammar (response_format), NULL when it has none: constrain.h */
} Req;

/* Pictures that arrived (IMAGE frames) for the SUBMIT that follows; the gateway writes them together. */
static struct { uint8_t *pix; } g_pend[MAX_PICS];
static int g_npend, g_pend_bad;
static void pending_clear(void){ for (int i = 0; i < g_npend; i++) free(g_pend[i].pix); g_npend = 0; }

static const ColiServeWireProfile jc_wire = {
    .max_header_bytes = 511, .max_payload_bytes = 1u << 25, .max_tokens = 1 << 20,
    .require_exact_lf = 1, .require_finite_sampling = 0,
    .max_extension_bytes = 1u << 20, .allow_extension_bytes = 1,   /* the optional 7th SUBMIT field: a grammar's bytes, after the prompt */
};

/* What each token adds to the answer, for constrain.h: built from the tokenizer the first time a request brings a grammar. */
static CnVocab *jc_cn_vocab(const Cfg *c, Tok *T){
    CnVocab *v = cn_vocab_new(c->V);
    if (!v) return NULL;
    static char piece[512];
    for (int t = 0; t < c->V; t++) {
        if (is_stop(c, t)) { cn_vocab_set(v, t, NULL, 0, CN_END); continue; }
        if (t >= T->n_ids || !T->id2str[t] || T->id_special[t]) continue;           /* stays CN_SPECIAL: never chosen */
        int n = tok_decode(T, &t, 1, piece, (int)sizeof piece);
        if (n > 0 && n < (int)sizeof piece) cn_vocab_set(v, t, (const unsigned char *)piece, n, CN_TEXT);
    }
    return v;
}
typedef struct { int V, top_k; float temp, top_p; } JcSampler;
static int jc_sample_cb(const float *lo, void *ctx){
    const JcSampler *s = (const JcSampler *)ctx;
    return pick_token(lo, s->V, s->temp, s->top_p, s->top_k);
}

static void serve_hwinfo(void){
    double rt = 0, ra = 0; compat_meminfo_gb(&rt, &ra);
    int cores = 1;
#ifdef _OPENMP
    cores = omp_get_max_threads();
#endif
    printf("HWINFO %d %.1f %.1f 0 0.0 unknown|\n", cores, rt, ra); fflush(stdout);
}

static void req_release(Req *r){
    free(r->ids); free(r->lo); r->ids = NULL; r->lo = NULL; r->active = 0;
    free(r->keys); r->keys = NULL;
    for (int i = 0; i < r->nsp; i++) { free(r->sp[i].pix); free(r->sp[i].feat); }
    free(r->sp); r->sp = NULL; r->nsp = 0;
    cn_free(r->cn); r->cn = NULL;
}
static void req_finish(Req *r){
    double dt = now_s() - r->t0;
    ColiServeDone done = { .completion_tokens = r->gen, .tokens_per_second = dt > 0 ? r->gen / dt : 0.0,
                           .cache_hit_percent = 100.0, .rss_gb = rss_gb(), .prompt_tokens = r->np,
                           .length_limited = r->cancel ? 0 : r->limited };
    coli_serve_write_done_i32_suffix(stdout, r->id, &done, &r->reuse, 1);   /* last field: prompt tokens not read again */
    req_release(r);
}

static void req_fail(Req *r, const char *msg){      /* an error in mid-answer: the request ends with it, not with a DONE */
    coli_serve_write_error(stdout, r->id, msg);
    req_release(r);
}

static int image_row_key(uint64_t picture, int t){
    uint64_t h = (picture ^ ((uint64_t)(t + 1) * 0x9E3779B97F4A7C15ULL)) * 0xD1B54A32D192ED03ULL;
    return -1 - (int)((h >> 33) & 0x3fffffff);
}
static int kv_prefix_off(void){ const char *e = getenv("COLI_KV_PREFIX"); return e && *e == '0'; }

/* How much of what a slot holds this prompt may keep: the common prefix of what was fed, a picture whole or not at all, at
 * least one token always left to feed. */
static int reuse_len(Seq *q, const int *keys, int np, const ImgSpan *sp, int nsp){
    kv_prefix *p = &q->kvp;
    if (!p->fed || p->tainted || p->len <= 0) return 0;
    int c = 0, top = p->len < np ? p->len : np;
    while (c < top && p->fed[c] == keys[c]) c++;
    if (c > np - 1) c = np - 1;
    for (int i = 0; i < nsp; i++) if (c > sp[i].start && c < sp[i].start + sp[i].ntok) c = sp[i].start;
    if (c <= 0) return 0;
    p->len = c;
    return c;
}

/* Begin a request: tokenize, budget, match the placeholders with the pictures that arrived, find what the slot already holds.
 * 0 when it ended here. */
static int req_start(Model *m, Tok *T, Req *r, Seq *q, const char *payload, int plen, int ctx_cap){
    const Cfg *c = &m->c;
    int cap = plen + 16;
    r->ids = xmalloc((size_t)cap * sizeof(int));
    r->np = tok_encode(T, payload, plen, r->ids, cap);
    if (r->np <= 0) { coli_serve_write_error(stdout, r->id, "empty prompt"); free(r->ids); r->ids = NULL; pending_clear(); return 0; }
    int budget = coli_serve_budget(r->np, r->max_tok, ctx_cap, 0);
    if (budget < 0) {
        char msg[160]; snprintf(msg, sizeof msg, "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d", r->np, r->max_tok, ctx_cap);
        coli_serve_write_error(stdout, r->id, msg); free(r->ids); r->ids = NULL; pending_clear(); return 0;
    }
    if (budget < r->max_tok) r->max_tok = budget;
    r->keys = xmalloc((size_t)r->np * sizeof(int)); memcpy(r->keys, r->ids, (size_t)r->np * sizeof(int));
    r->sp = NULL; r->nsp = 0;
    {
        ImgSpan found[MAX_PICS + 1]; int nf = 0, total = 0; char msg[200]; msg[0] = 0;
        for (int i = 0; i < r->np;) {
            if (r->ids[i] != c->img_id) { i++; continue; }
            int j = i; while (j < r->np && r->ids[j] == c->img_id) j++;
            if (nf < MAX_PICS) { found[nf].start = i; found[nf].ntok = j - i; }
            nf++; i = j;
        }
        (void)total;
        if (nf > MAX_PICS) snprintf(msg, sizeof msg, "BAD_IMAGE the prompt has more than %d pictures", MAX_PICS);
        else if (nf != g_npend) snprintf(msg, sizeof msg, "BAD_IMAGE the prompt has %d image placeholder run%s and %d picture%s arrived", nf, nf == 1 ? "" : "s", g_npend, g_npend == 1 ? "" : "s");
        for (int i = 0; !msg[0] && i < nf; i++)
            if (found[i].ntok != c->n_img) snprintf(msg, sizeof msg, "BAD_IMAGE picture %d makes %d soft tokens and the prompt has %d placeholders", i + 1, c->n_img, found[i].ntok);
        if (msg[0]) {
            coli_serve_write_error(stdout, r->id, msg);
            free(r->ids); r->ids = NULL; free(r->keys); r->keys = NULL; pending_clear(); return 0;
        }
        if (nf) {
            r->sp = calloc((size_t)nf, sizeof(ImgSpan));
            for (int i = 0; i < nf; i++) {
                ImgSpan *g = &r->sp[i];
                g->start = found[i].start; g->ntok = found[i].ntok;
                g->pix = g_pend[i].pix; g_pend[i].pix = NULL;
                g->key = kv_image_hash(g->pix, (size_t)c->vimg * c->vimg * 3, c->vimg / c->vpatch, c->vimg / c->vpatch);
                for (int t = 0; t < g->ntok; t++) r->keys[g->start + t] = image_row_key(g->key, t);
            }
            r->nsp = nf;
        }
        g_npend = 0;
    }
    int reuse = kv_prefix_off() ? 0 : reuse_len(q, r->keys, r->np, r->sp, r->nsp);
    if (!reuse) kv_prefix_clear(&q->kvp);
    if (getenv("COLI_PREFIX_LOG"))
        fprintf(stderr, reuse ? "[PREFIX] reusing %d of %d prompt tokens\n" : "[PREFIX] no reuse of %d held, prompt %d\n", reuse ? reuse : q->kvp.len, r->np);
    r->done_np = reuse; r->reuse = reuse;
    r->t0 = now_s();
    r->phase = 0; r->active = 1; r->limited = 1; r->gen = 0; r->cancel = 0; r->lo = NULL;
    return 1;
}

/* a picture's tokens go through the tower the first time a chunk needs them */
static int need_features(Model *m, Req *r, int from, int to){
    for (int k = 0; k < r->nsp; k++) {
        ImgSpan *g = &r->sp[k];
        if (!g->feat && g->start < to && g->start + g->ntok > from) { g->feat = vision_encode(m, g->pix, NULL); return 1; }
    }
    return 0;
}

static void serve_loop(Model *m, Tok *T, int ctx_cap, int n_slots){
    const Cfg *c = &m->c; const int V = c->V;
    Seq *seq = calloc((size_t)n_slots, sizeof(Seq));
    Req *rq = calloc((size_t)n_slots, sizeof(Req));
    for (int i = 0; i < n_slots; i++) seq_init(m, &seq[i]);
    coli_serve_stdio_init();
    {   char caps[160]; snprintf(caps, sizeof caps, "vision=1 img_tokens=%d max_images=%d grammar=1 ctx=%d", c->n_img, MAX_PICS, ctx_cap);
        coli_serve_write_ready_caps(stdout, rss_gb(), caps); }
    serve_hwinfo();
    fprintf(stderr, "[joycaption] serving %d conversation%s, context %d\n", n_slots, n_slots == 1 ? "" : "s", ctx_cap);
    int input_eof = 0, rr = 0;
    float top_k_env = getenv("JC_TOP_K") ? (float)atoi(getenv("JC_TOP_K")) : 0;
    CnVocab *cn_vocab_g = NULL;                                  /* made when the first grammar arrives */
    for (;;) {
        int active = 0; for (int i = 0; i < n_slots; i++) active += rq[i].active;
        if (!input_eof && (!active || coli_stdin_readable())) {
            ColiServeCommand cmd;
            ColiServeReadResult res = coli_serve_read_command(stdin, &jc_wire, &cmd);
            if (res == COLI_SERVE_READ_EOF || res == COLI_SERVE_READ_BAD_FRAME) input_eof = 1;
            else if (res == COLI_SERVE_READ_NOMEM) { coli_serve_write_error(stdout, cmd.id, "out of memory"); input_eof = 1; }
            else if (res == COLI_SERVE_READ_BAD_REQUEST) {
                if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) coli_serve_write_error(stdout, cmd.id, "bad submit header");
                coli_serve_command_dispose(&cmd);
            } else if (res == COLI_SERVE_READ_OK) {
                if (cmd.kind == COLI_SERVE_COMMAND_CANCEL || cmd.kind == COLI_SERVE_COMMAND_STOP) {   /* both end the request with its DONE */
                    for (int i = 0; i < n_slots; i++) if (rq[i].active && !strcmp(rq[i].id, cmd.id)) rq[i].cancel = 1;
                } else if (cmd.kind == COLI_SERVE_COMMAND_IMAGE) {
                    /* IMAGE <id> <bytes> <gh> <gw>: one picture, RGB bytes [vimg][vimg][3], for the SUBMIT that follows */
                    size_t want = (size_t)c->vimg * c->vimg * 3;
                    const char *why = NULL; char msg[160];
                    if (g_npend >= MAX_PICS) { snprintf(msg, sizeof msg, "BAD_IMAGE at most %d pictures in a request", MAX_PICS); why = msg; }
                    else if (cmd.grid_h != c->vimg / c->vpatch || cmd.grid_w != c->vimg / c->vpatch) {
                        snprintf(msg, sizeof msg, "BAD_IMAGE the patch grid %dx%d is not %dx%d", cmd.grid_h, cmd.grid_w, c->vimg / c->vpatch, c->vimg / c->vpatch); why = msg; }
                    else if ((size_t)cmd.payload_bytes != want) { snprintf(msg, sizeof msg, "BAD_IMAGE bytes=%llu expected=%zu", (unsigned long long)cmd.payload_bytes, want); why = msg; }
                    if (why) { coli_serve_write_error(stdout, cmd.id, why); g_pend_bad = 1; }
                    else { g_pend[g_npend].pix = (uint8_t *)coli_serve_command_take_payload(&cmd); g_npend++; }
                } else if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT && g_pend_bad) {
                    g_pend_bad = 0; pending_clear();                 /* its picture was refused and answered: nothing more to say */
                    free(coli_serve_command_take_payload(&cmd));
                } else if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
                    if (cmd.slot < 0 || cmd.slot >= n_slots) { coli_serve_write_error(stdout, cmd.id, "invalid cache slot"); pending_clear(); }
                    else if (rq[cmd.slot].active) { coli_serve_write_error(stdout, cmd.id, "SLOT_BUSY"); pending_clear(); }
                    else {
                        Req *r = &rq[cmd.slot];
                        memset(r, 0, sizeof *r);
                        snprintf(r->id, sizeof r->id, "%s", cmd.id);
                        r->max_tok = cmd.max_tokens; r->temp = cmd.temperature; r->top_p = cmd.top_p;
                        char *payload = (char *)coli_serve_command_take_payload(&cmd);
                        int ok = 1;
                        if (cmd.extension_bytes) {                       /* a grammar: compile it before anything else is touched */
                            char *gtext = xmalloc((size_t)cmd.extension_bytes + 1), gerr[200];
                            memcpy(gtext, payload + cmd.payload_bytes + 1, (size_t)cmd.extension_bytes);
                            gtext[cmd.extension_bytes] = 0;
                            if (!cn_vocab_g && !(cn_vocab_g = jc_cn_vocab(c, T))) { coli_serve_write_error(stdout, r->id, "out of memory"); ok = 0; }
                            else if (!(r->cn = cn_new(gtext, gerr, sizeof gerr))) {
                                char msg[260]; snprintf(msg, sizeof msg, "BAD_GRAMMAR %s", gerr);
                                coli_serve_write_error(stdout, r->id, msg); ok = 0;
                            }
                            free(gtext);
                            if (!ok) pending_clear();
                        }
                        if (ok && req_start(m, T, r, &seq[cmd.slot], payload, (int)cmd.payload_bytes, ctx_cap)) coli_serve_write_accept(stdout, r->id, r->np);
                        else cn_free(r->cn), r->cn = NULL;               /* r is inactive here: a request that ended before it began */
                        free(payload);
                    }
                } else {
                    coli_serve_write_error(stdout, cmd.id, "NOT_SUPPORTED");
                }
                coli_serve_command_dispose(&cmd);
            }
        }
        active = 0; for (int i = 0; i < n_slots; i++) active += rq[i].active;
        if (!active) { if (input_eof) break; continue; }
        /* one unit of work for the next active request in turn: a picture through the tower, a chunk of prompt, or one token */
        int i = -1;
        for (int k = 0; k < n_slots; k++) { int j = (rr + k) % n_slots; if (rq[j].active) { i = j; break; } }
        rr = i + 1;
        Req *r = &rq[i]; Seq *q = &seq[i];
        if (r->cancel) { r->limited = 0; req_finish(r); continue; }
        if (r->phase == 0) {
            int n = r->np - r->done_np; if (n > CHUNK) n = CHUNK;
            if (need_features(m, r, r->done_np, r->done_np + n)) continue;         /* the tower is this turn's work */
            float *lo = forward(m, q, r->ids + r->done_np, n, r->done_np, r->sp, r->nsp, NULL);
            /* record what was fed, per row, for the next turn's prefix reuse */
            for (int t = 0; t < n; t++) q->kvp.fed[r->done_np + t] = r->keys[r->done_np + t];
            q->kvp.len = r->done_np + n;
            r->done_np += n;
            if (r->done_np >= r->np) { r->lo = lo; r->phase = 1; } else free(lo);
            continue;
        }
        /* decode one token */
        int t;
        if (r->cn) {                                         /* a grammar: only tokens that keep the answer inside it */
            JcSampler sm = { V, (int)top_k_env, r->temp, r->top_p };
            t = cn_pick(r->cn, cn_vocab_g, r->lo, jc_sample_cb, &sm);
            if (t < 0) {
                req_fail(r, t == -1 ? "GRAMMAR_STUCK no token of this vocabulary can continue the grammar"
                                    : "GRAMMAR_LOST the grammar is too ambiguous to follow");
                continue;
            }
        } else t = pick_token(r->lo, V, r->temp, r->top_p, (int)top_k_env);
        if (is_stop(c, t)) { r->limited = 0; req_finish(r); continue; }
        char piece[512]; int np_ = tok_decode(T, &t, 1, piece, (int)sizeof piece);
        coli_serve_write_data(stdout, r->id, piece, (size_t)np_);
        r->gen++;
        if (r->gen >= r->max_tok || r->np + r->gen >= ctx_cap) { req_finish(r); continue; }
        free(r->lo); r->lo = NULL;
        int pos = r->np + r->gen - 1;
        r->lo = forward(m, q, &t, 1, pos, r->sp, r->nsp, NULL);
        q->kvp.fed[pos] = t; q->kvp.len = pos + 1;
    }
    cn_vocab_free(cn_vocab_g);
    free(seq); free(rq);
}

/* ------------------------------------------------------------------------------ main */

static int one_caption(Model *m, Tok *T, const char *picfile, const char *prompt, int ntok){
    const Cfg *c = &m->c;
    size_t want = (size_t)c->vimg * c->vimg * 3;
    uint8_t *pix = NULL;
    if (picfile) {
        char *raw = read_file(picfile);
        if (!raw) die("cannot read %s", picfile);
        pix = xmalloc(want); FILE *f = fopen(picfile, "rb"); size_t got = fread(pix, 1, want, f); fclose(f); free(raw);
        if (got != want) die("%s: %zu bytes, a %dx%d RGB picture is %zu", picfile, got, c->vimg, c->vimg, want);
    }
    /* the template by hand: Llama 3 turns, the picture's markers in the first user turn (the gateway does this in Python) */
    char *text = xmalloc(strlen(prompt) + 4096 + (size_t)c->n_img * 32);
    char *p = text;
    p += sprintf(p, "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 July 2024\n\nYou are a helpful image captioner.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n");
    if (pix) { p += sprintf(p, "<|reserved_special_token_70|>"); for (int i = 0; i < c->n_img; i++) p += sprintf(p, "<|reserved_special_token_69|>"); p += sprintf(p, "<|reserved_special_token_71|>"); }
    p += sprintf(p, "%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", prompt);
    int cap = (int)strlen(text) + 16;
    int *ids = xmalloc(sizeof(int) * (size_t)cap);
    int np = tok_encode(T, text, (int)strlen(text), ids, cap);
    ImgSpan sp[1]; int nsp = 0;
    if (pix) {
        int s0 = -1; for (int i = 0; i < np; i++) if (ids[i] == c->img_id) { s0 = i; break; }
        if (s0 < 0) die("the template made no picture tokens (image_token_index %d)", c->img_id);
        sp[0] = (ImgSpan){ s0, c->n_img, pix, NULL, 0 }; nsp = 1;
        double t0 = now_s(); sp[0].feat = vision_encode(m, pix, NULL); fprintf(stderr, "[joycaption] picture read in %.2f s\n", now_s() - t0);
    }
    Seq q; seq_init(m, &q);
    double t0 = now_s();
    float *lo = NULL; int done = 0;
    while (done < np) { int n = np - done < CHUNK ? np - done : CHUNK; free(lo); lo = forward(m, &q, ids + done, n, done, sp, nsp, NULL); done += n; }
    fprintf(stderr, "[joycaption] prompt of %d tokens in %.2f s\n", np, now_s() - t0);
    t0 = now_s(); int gen = 0;
    float temp = getenv("JC_TEMP") ? (float)atof(getenv("JC_TEMP")) : 0.6f;     /* 0: greedy */
    for (; gen < ntok; gen++) {
        int t = pick_token(lo, c->V, temp, 0.9f, 0);
        if (is_stop(c, t)) break;
        char piece[512]; int n = tok_decode(T, &t, 1, piece, (int)sizeof piece);
        fwrite(piece, 1, (size_t)n, stdout); fflush(stdout);
        free(lo); lo = forward(m, &q, &t, 1, np + gen, sp, nsp, NULL);
    }
    printf("\n");
    fprintf(stderr, "[joycaption] %d tokens in %.2f s (%.2f tok/s)\n", gen, now_s() - t0, gen / (now_s() - t0));
    return 0;
}

static void vk_init(void){
#ifdef COLI_VULKAN
    if (!g_vk_tried) { g_vk_tried = 1; g_vk_ready = coli_vk_init_env("joycaption"); }
#endif
}

int main(int argc, char **argv){
    coli_omp_tune_threads("joycaption");
    /* a decode's attention over the context in blocks of positions (chain_attn_dec; it strides the position-major caches): 734 ms of a 200-token
     * caption's attention to 251, 79 to 126 tokens a second, the same words */
    if (!getenv("COLI_VK_ATTN_DEC")) setenv("COLI_VK_ATTN_DEC", "2", 0);
    const char *snap = getenv("SNAP"), *ref = NULL, *pic = NULL, *prompt = NULL, *tokfile = NULL, *visdiff = NULL;
    int ntok = 128;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--model") && v) { snap = v; i++; }
        else if (!strcmp(a, "--ref") && v) { ref = v; i++; }
        else if (!strcmp(a, "--pic") && v) { pic = v; i++; }
        else if (!strcmp(a, "--prompt") && v) { prompt = v; i++; }
        else if (!strcmp(a, "--n") && v) { ntok = atoi(v); i++; }
        else if (!strcmp(a, "--tokcheck") && v) { tokfile = v; i++; }
        else if (!strcmp(a, "--visdiff") && v) { visdiff = v; i++; }
        else if (a[0] == '-') { fprintf(stderr, "usage: joycaption --model DIR --ref REFDIR | --prompt TEXT [--pic IMG.rgb] [--n 128]\n       (served by the gateway: SNAP=DIR SERVE=1 SERVE_BATCH=1)\n"); return 2; }
    }
    if (!snap) { coli_print_launcher_help("JoyCaption", "SNAP=<model directory> SERVE=1 ./joycaption"); return 1; }
    const char *b = getenv("JC_BITS");
    if (b && *b) { g_bits = atoi(b); if (g_bits != 8 && g_bits != 16 && g_bits != 32) { fprintf(stderr, "JC_BITS must be 8, 16 or 32\n"); return 2; } }
    g_prof = getenv("JC_PROF") != NULL;
    int ctx = getenv("CTX") ? atoi(getenv("CTX")) : 8192;
    if (ctx < 64 || ctx > 131072) { fprintf(stderr, "CTX must be 64..131072 (got %d)\n", ctx); return 2; }
    int n_slots = 1;
    if (getenv("KV_SLOTS") && *getenv("KV_SLOTS")) {
        char *end; long v = strtol(getenv("KV_SLOTS"), &end, 10);
        if (*end || v < 1 || v > MAX_SLOTS) { fprintf(stderr, "KV_SLOTS must be between 1 and %d\n", MAX_SLOTS); return 2; }
        n_slots = (int)v;
    }
    if (getenv("SEED")) g_rng ^= (uint64_t)atoll(getenv("SEED")) * 0xD1B54A32D192ED03ULL; else g_rng ^= (uint64_t)time(NULL) * 0xD1B54A32D192ED03ULL;
    if (tokfile) { static Tok T0; load_tok(&T0, snap); return check_tokenizer(&T0, tokfile); }
    vk_init();
    static Model m;
    model_load(&m, snap, ref ? 1024 : ctx);
#ifdef COLI_VULKAN
    if (visdiff) {      /* the tower on the device against the CPU's, on one picture (raw 384x384 RGB bytes) */
        size_t want = (size_t)m.c.vimg * m.c.vimg * 3; uint8_t *pix = xmalloc(want);
        FILE *f = fopen(visdiff, "rb"); if (!f || fread(pix, 1, want, f) != want) die("cannot read %zu bytes from %s", want, visdiff);
        fclose(f);
        double t0 = now_s(); float *dev = vision_encode(&m, pix, NULL); double td = now_s() - t0;
        t0 = now_s(); dev = vision_encode(&m, pix, NULL); td = now_s() - t0;      /* the second: the weights are up */
        if (g_jv.failed || !g_jv.pics) die("the device's tower did not run");
        g_jv.failed = 1;
        t0 = now_s(); float *cpu = vision_encode(&m, pix, NULL); double tc = now_s() - t0;
        double e = 0, w2 = 0, mx = 0; size_t nn = (size_t)m.c.n_img * m.c.D;
        for (size_t i = 0; i < nn; i++) { double d = (double)dev[i] - cpu[i]; e += d * d; w2 += (double)cpu[i] * cpu[i]; if (fabs(d) > mx) mx = fabs(d); }
        fprintf(stderr, "[visdiff] device %.3f s, CPU %.3f s; %zu values, max|diff| %.3e, rel %.3e\n", td, tc, nn, mx, sqrt(e / w2));
        return 0;
    }
#endif
    (void)visdiff;
    if (ref) { int rc = run_oracle(&m, snap, ref);
#ifdef COLI_VULKAN
        jcc_report();
#endif
        if (g_prof) fprintf(stderr, "[joycaption] linears %.2f s, attention %.2f s\n", g_t_lin, g_t_att); return rc; }
    static Tok T; load_tok(&T, snap);
    if (prompt) { int rc = one_caption(&m, &T, pic, prompt, ntok);
#ifdef COLI_VULKAN
        jcc_report();
#endif
        return rc; }
    serve_loop(&m, &T, ctx, n_slots);
#ifdef COLI_VULKAN
    jcc_report();
#endif
    return 0;
}
