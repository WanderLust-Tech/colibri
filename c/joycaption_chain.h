/* joycaption_chain.h -- the Llama's layers on the Vulkan device (vk_chain.h), a step at a time.
 * Included by joycaption.c in a COLI_VULKAN build, after Model, Seq and Lin are defined and before forward(), which calls it.
 *
 * Without it each of a step's 224 matrices (7 a layer, 32 layers) is a synchronous coli_vk_matmul (upload the rows, run, wait for
 * the answer) with the norms, RoPE, attention and activations on the CPU between them: 21 tokens a second. Here a step is the
 * dense chain of the speech and planner engines (acestep_lm_vk.h is the code this follows, on Llama's layers): norm, q/k/v, RoPE,
 * the new keys and values into the device's cache, attention over it, o, the residual, norm, gate, up, SwiGLU, down, the residual,
 * layer after layer in a few submissions, the residual stream never leaving the card, then the final norm and the head. Only
 * the embedding rows go up and the logits (and the new keys and values) come down.
 *
 * A step is any number of rows, so a prompt chunk of 256 runs here as well as a decode row: the tiled GEMM does the prompt.
 *
 * The KV caches, and who owns them. The host's (Seq.K and Seq.V, [position][kv head][head dim] per layer) stay canonical:
 * every step copies its new rows back, so a prefix reuse, a rewind and the CPU path (a step the chain declines, a device lost)
 * see what they always saw. The device holds a mirror for the one conversation it last served (owner), in the same layout:
 * layer l's keys at (l * cap) positions in; valid for positions [0, v_hi). A step at pos0 uploads what is missing from the host
 * first (another conversation, a mirror that grew, a CPU step that lowered v_hi), then appends its own rows. The mirror grows in
 * steps of 2048 positions as a conversation does, so it is never the whole context's size unless the conversation is.
 *
 * Declines (the per-matrix path runs): COLI_VK_CHAIN=0 or JC_VK_CHAIN=0, a head dimension the attention does not take, a matrix
 * that did not reach the device, no room for the mirror, the oracle's taps on, all positions' logits asked for past 256 MB. The
 * device sums in other orders than the CPU (the norms in float trees, the GEMMs by tiles), so a logit agrees with the CPU's to
 * rounding. */
#include "vk_chain.h"
#include "vk_kvsplit.h"   /* vkc_dev_avail */

#define JCC_GROW 2048     /* the mirror's capacity grows in steps of this many positions */

typedef struct {
    int planned, on, failed, ok;
    ColiVkTensor **t;                  /* [nl][7]: q k v o gate up down */
    ColiVkTensor *head;
    VkcBuf *prm;                       /* per layer: ln1 [D], ln2 [D]; then the final norm [D] */
    VkcBuf *cs; size_t cs_cap;         /* the rope table out to cs_cap positions, (cos, sin) pairs [cap][hd] */
    VkcBuf *xu, *x, *nrm, *tmp, *q, *k, *v, *ctx, *g, *u, *kvd, *lg, *lgd;
    size_t rows;                       /* the rows the step buffers hold */
    VkcBuf *kc, *vc; size_t cap;       /* the mirror: [nl][cap][nkv * hd] */
    const void *owner; int v_hi;       /* the Seq it follows, and the positions [0, v_hi) that equal the host's */
    unsigned long long steps, uploads, declined;
    double wait_s;
} JcChain;
static JcChain g_jc;

static void jcc_off(const char *why){
    if (!g_jc.failed) fprintf(stderr, "[VK] joycaption chain: %s; the matrices run on the device one by one\n", why);
    g_jc.failed = 1;
}

static ColiVkTensor *jcc_tensor(Lin *l){
    if (l->vk) return (ColiVkTensor *)l->vk;
    if (l->m.ld || l->vk_off) return NULL;
    int fmt = l->m.fmt == QI_I8 ? 1 : l->m.fmt == QI_BF16 ? 11 : 10;
    return coli_vk_tensor_ensure((ColiVkTensor **)&l->vk, l->m.w, l->m.fmt == QI_I8 ? l->m.sc : NULL, fmt, l->m.K, l->m.N, 0)
               ? (ColiVkTensor *)l->vk : NULL;
}

/* Whether the chain runs, decided once; the weights go up on the first step. */
static int jcc_plan(const Model *m){
    if (g_jc.planned) return g_jc.on;
    g_jc.planned = 1;
    const char *e = getenv("JC_VK_CHAIN");
    if (e && *e == '0') return 0;
    if (!g_vk_ready || !coli_vk_dense() || !vkc_init() || coli_vk_chain_decide("joycaption", -1, COLI_VK_CHAIN_ON) != COLI_VK_CHAIN_ON) return 0;
    if (m->c.hd > 256 || m->c.hd % 2 || m->c.D > 4096) return 0;
    g_jc.on = 1;
    return 1;
}

static int jcc_setup(Model *m){
    if (g_jc.ok) return 1;
    const Cfg *c = &m->c; const int nl = c->nl, D = c->D;
    g_jc.t = (ColiVkTensor **)calloc((size_t)nl * 7, sizeof(ColiVkTensor *));
    const size_t per = (size_t)2 * D, total = (size_t)nl * per + D;
    float *arena = (float *)calloc(total, sizeof(float));
    if (!g_jc.t || !arena) { free(arena); jcc_off("out of memory"); return 0; }
    for (int l = 0; l < nl; l++) {
        Layer *y = &m->L[l];
        Lin *mats[7] = { &y->q, &y->k, &y->v, &y->o, &y->gate, &y->up, &y->down };
        for (int i = 0; i < 7; i++) {
            g_jc.t[(size_t)l * 7 + i] = jcc_tensor(mats[i]);
            if (!g_jc.t[(size_t)l * 7 + i]) { free(arena); jcc_off("a matrix did not reach the device"); return 0; }
        }
        memcpy(arena + l * per, y->ln1, (size_t)D * 4);
        memcpy(arena + l * per + D, y->ln2, (size_t)D * 4);
    }
    memcpy(arena + (size_t)nl * per, m->norm, (size_t)D * 4);
    g_jc.head = jcc_tensor(&m->head);
    if (!g_jc.head) { free(arena); jcc_off("the output matrix did not reach the device"); return 0; }
    g_jc.prm = vkc_buf(total * 4, VKC_DEV);
    int ok = g_jc.prm && vkc_begin() && vkc_write(g_jc.prm, 0, arena, total * 4) && vkc_submit(1);
    free(arena);
    if (!ok) { jcc_off("the device refused the norm weights"); return 0; }
    g_jc.ok = 1;
    fprintf(stderr, "[VK] joycaption chain: %d layers on the device\n", nl);
    return 1;
}

/* The step buffers for `rows` rows, and the rope table out to `cap` positions. */
static int jcc_reserve(Model *m, size_t rows, size_t cap){
    const Cfg *c = &m->c; const size_t D = c->D, qd = (size_t)c->nh * c->hd, kvd = (size_t)c->nkv * c->hd, I = c->I, hd = c->hd;
    if (rows > g_jc.rows) {
        if (!vkc_reserve(&g_jc.xu, rows * D * 4, VKC_UP) || !vkc_reserve(&g_jc.x, rows * D * 4, VKC_DEV) ||
            !vkc_reserve(&g_jc.nrm, rows * D * 4, VKC_DEV) || !vkc_reserve(&g_jc.tmp, rows * D * 4, VKC_DEV) ||
            !vkc_reserve(&g_jc.q, rows * qd * 4, VKC_DEV) || !vkc_reserve(&g_jc.ctx, rows * qd * 4, VKC_DEV) ||
            !vkc_reserve(&g_jc.k, rows * kvd * 4, VKC_DEV) || !vkc_reserve(&g_jc.v, rows * kvd * 4, VKC_DEV) ||
            !vkc_reserve(&g_jc.g, rows * I * 4, VKC_DEV) || !vkc_reserve(&g_jc.u, rows * I * 4, VKC_DEV) ||
            !vkc_reserve(&g_jc.kvd, (size_t)c->nl * 2 * rows * kvd * 4, VKC_DOWN)) return 0;
        g_jc.rows = rows;
    }
    if (cap > g_jc.cs_cap) {
        float *tab = (float *)malloc(cap * hd * sizeof(float));
        if (!tab || !vkc_reserve(&g_jc.cs, cap * hd * 4, VKC_DEV)) { free(tab); return 0; }
        for (size_t r = 0; r < cap; r++)
            for (size_t j = 0; j < hd / 2; j++) {
                double a = (double)r * m->inv_freq[j];
                tab[r * hd + 2 * j] = (float)cos(a); tab[r * hd + 2 * j + 1] = (float)sin(a);   /* the CPU's own angles */
            }
        int ok = vkc_begin() && vkc_write(g_jc.cs, 0, tab, cap * hd * sizeof(float)) && vkc_submit(1);
        free(tab);
        if (!ok) return 0;
        g_jc.cs_cap = cap;
    }
    return 1;
}

/* The mirror made to cover `need` positions for this conversation, its first pos0 equal to the host's. */
static int jcc_mirror(Model *m, Seq *q, int pos0, int need){
    const Cfg *c = &m->c; const size_t kvd = (size_t)c->nkv * c->hd;
    size_t cap = ((size_t)need + JCC_GROW - 1) / JCC_GROW * JCC_GROW;
    if (cap > (size_t)m->ctx) cap = (size_t)m->ctx;
    if (cap < (size_t)need) return 0;
    if (g_jc.owner != q) g_jc.v_hi = 0;
    if (cap > g_jc.cap) {
        size_t bytes = (size_t)c->nl * cap * kvd * 4;
        size_t avail = vkc_dev_avail();
        if (2 * bytes + ((size_t)256 << 20) > avail + 2 * (size_t)c->nl * g_jc.cap * kvd * 4) return 0;
        if (!vkc_reserve(&g_jc.kc, bytes, VKC_DEV) || !vkc_reserve(&g_jc.vc, bytes, VKC_DEV)) return 0;
        g_jc.cap = cap; g_jc.v_hi = 0;                     /* the layers' places moved, and a grown buffer lost its contents */
    }
    g_jc.owner = q;
    if (g_jc.v_hi < pos0) {                                /* what the host has and the device lacks */
        const size_t n = (size_t)(pos0 - g_jc.v_hi);
        for (int l = 0; l < c->nl; l++) {
            const size_t at = ((size_t)l * g_jc.cap + (size_t)g_jc.v_hi) * kvd;
            if (!vkc_begin() || !vkc_write(g_jc.kc, at, q->K[l] + (size_t)g_jc.v_hi * kvd, n * kvd * 4) ||
                !vkc_write(g_jc.vc, at, q->V[l] + (size_t)g_jc.v_hi * kvd, n * kvd * 4) || !vkc_submit(1)) return 0;
        }
        g_jc.v_hi = pos0; g_jc.uploads++;
    }
    return 1;
}

/* A step the CPU made at pos0 changed the host's rows from there on: the mirror no longer equals them. */
static void jcc_cpu_step(const Seq *q, int pos0){
    if (g_jc.owner == q && g_jc.v_hi > pos0) g_jc.v_hi = pos0;
}

/* S rows (xrows [S][D], embeddings) at positions pos0.. through every layer and, when asked, the head. Returns 1 with the new
 * keys and values in the host's cache and the logits of the last row in *last (malloc, [V]) or every row's in all[S][V]; 0 when
 * the step must run on the CPU (nothing of the host's changed). */
static int jcc_forward(Model *m, Seq *q, const float *xrows, int S, int pos0, float *all, float **last){
    if (g_jc.failed || !jcc_plan(m)) return 0;
    const Cfg *c = &m->c;
    if (g_tap || g_tap_emb || g_tap_attn || g_tap_mlp) return 0;
    if (all && (size_t)S * c->V * 4 > ((size_t)256 << 20)) return 0;
    if (!jcc_setup(m)) return 0;
    if (vkc_lost()) { jcc_off("the device was lost"); return 0; }
    const int D = c->D, H = c->nh, KVH = c->nkv, hd = c->hd, I = c->I, V = c->V;
    const size_t qd = (size_t)H * hd, kvd = (size_t)KVH * hd, per = (size_t)2 * D;
    if (pos0 + S > m->ctx) return 0;
    size_t need_cs = (size_t)pos0 + S > g_jc.cs_cap ? ((size_t)(pos0 + S) + JCC_GROW - 1) / JCC_GROW * JCC_GROW : g_jc.cs_cap;
    if (need_cs > (size_t)m->ctx) need_cs = (size_t)m->ctx;
    if (!jcc_reserve(m, (size_t)S, need_cs) || !jcc_mirror(m, q, pos0, pos0 + S)) { g_jc.declined++; return 0; }
    const size_t cap = g_jc.cap;
    memcpy(vkc_ptr(g_jc.xu), xrows, (size_t)S * D * 4);
    const float scale = 1.f / sqrtf((float)hd);
    double t0 = now_s();
    int ok = vkc_begin() && vkc_copy(g_jc.x, 0, g_jc.xu, 0, (size_t)S * D);
    for (int l = 0; l < c->nl && ok; l++) {
        ColiVkTensor **t = g_jc.t + (size_t)l * 7;
        const int wb = (int)(l * per);
        const size_t base = (size_t)l * cap * kvd;
        VkcNorm n1 = {S, D, 1, 0, D, D, 0, D, D, wb, 0, 0, c->eps, 1.f};
        VkcRope rq = {S * H, H, 0, (int)qd, hd, hd / 2, pos0 * hd, hd}, rk = {S * KVH, KVH, 0, (int)kvd, hd, hd / 2, pos0 * hd, hd};
        ok = vkc_norm(g_jc.x, g_jc.prm, g_jc.nrm, &n1) &&
             vkc_matmul(t[0], g_jc.nrm, 0, g_jc.q, 0, S) && vkc_matmul(t[1], g_jc.nrm, 0, g_jc.k, 0, S) && vkc_matmul(t[2], g_jc.nrm, 0, g_jc.v, 0, S) &&
             vkc_rope(g_jc.q, g_jc.cs, &rq) && vkc_rope(g_jc.k, g_jc.cs, &rk) &&
             vkc_copy(g_jc.kc, base + (size_t)pos0 * kvd, g_jc.k, 0, (size_t)S * kvd) &&
             vkc_copy(g_jc.vc, base + (size_t)pos0 * kvd, g_jc.v, 0, (size_t)S * kvd) &&
             vkc_copy(g_jc.kvd, ((size_t)l * 2) * S * kvd, g_jc.k, 0, (size_t)S * kvd) &&          /* the host's copy of the new rows */
             vkc_copy(g_jc.kvd, ((size_t)l * 2 + 1) * S * kvd, g_jc.v, 0, (size_t)S * kvd);
        if (ok) {
            VkcAttnW a;
            memset(&a, 0, sizeof a);
            a.a = (VkcAttn){.S = S, .H = H, .KVH = KVH, .hd = hd, .pos_base = pos0, .cap = pos0 + S, .q_off = 0, .q_row = (int)qd, .q_seg = hd,
                            .o_off = 0, .o_row = (int)qd, .scale = scale, .k_off = (int)base, .v_off = (int)base};
            a.vd = hd; a.kv_pm = 1;
            ok = vkc_attn_w(g_jc.q, g_jc.kc, g_jc.vc, g_jc.ctx, NULL, NULL, NULL, &a);
        }
        VkcNorm n2 = {S, D, 1, 0, D, D, 0, D, D, wb + D, 0, 0, c->eps, 1.f};
        VkcEw add = {VKC_EW_ADD, S * D, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1.f}, act = {VKC_EW_SWIGLU, S * I, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
        ok = ok && vkc_matmul(t[3], g_jc.ctx, 0, g_jc.tmp, 0, S) && vkc_ew(g_jc.x, g_jc.x, g_jc.tmp, NULL, NULL, &add) &&
             vkc_norm(g_jc.x, g_jc.prm, g_jc.nrm, &n2) && vkc_matmul(t[4], g_jc.nrm, 0, g_jc.g, 0, S) && vkc_matmul(t[5], g_jc.nrm, 0, g_jc.u, 0, S) &&
             vkc_ew(g_jc.g, g_jc.g, g_jc.u, NULL, NULL, &act) && vkc_matmul(t[6], g_jc.g, 0, g_jc.tmp, 0, S) && vkc_ew(g_jc.x, g_jc.x, g_jc.tmp, NULL, NULL, &add);
        if (ok && S > 1) ok = vkc_submit(0) && vkc_begin();         /* a prompt chunk: a submission a layer, so no one runs for long */
    }
    /* the head: the last row's logits, or every row's */
    const int hr = all ? S : 1;
    const size_t first = all ? 0 : (size_t)(S - 1);
    if (ok) ok = vkc_reserve(&g_jc.lg, (size_t)hr * V * 4, VKC_DEV) && vkc_reserve(&g_jc.lgd, (size_t)hr * V * 4, VKC_DOWN);
    if (ok) {
        VkcNorm fn = {hr, D, 1, (int)(first * D), D, D, 0, D, D, (int)((size_t)c->nl * per), 0, 0, c->eps, 1.f};
        ok = vkc_norm(g_jc.x, g_jc.prm, g_jc.nrm, &fn) && vkc_matmul(g_jc.head, g_jc.nrm, 0, g_jc.lg, 0, hr) &&
             vkc_copy(g_jc.lgd, 0, g_jc.lg, 0, (size_t)hr * V);
    }
    ok = ok && vkc_submit(1);
    if (!ok) {
        if (vkc_lost()) jcc_off("the device was lost");
        else jcc_off("a step failed (the device's memory, or a shape its ops do not take)");
        g_jc.v_hi = 0;
        return 0;
    }
    /* the host's cache gets the step's rows, as the CPU path writes them */
    for (int l = 0; l < c->nl; l++) {
        const float *kk = (const float *)vkc_ptr(g_jc.kvd) + ((size_t)l * 2) * S * kvd, *vv = kk + (size_t)S * kvd;
        memcpy(q->K[l] + (size_t)pos0 * kvd, kk, (size_t)S * kvd * 4);
        memcpy(q->V[l] + (size_t)pos0 * kvd, vv, (size_t)S * kvd * 4);
    }
    if (all) memcpy(all, vkc_ptr(g_jc.lgd), (size_t)S * V * 4);
    else { *last = fmalloc((size_t)V); memcpy(*last, vkc_ptr(g_jc.lgd), (size_t)V * 4); }
    g_jc.v_hi = pos0 + S;
    g_jc.steps++;
    g_jc.wait_s += now_s() - t0;
    return 1;
}

static void jct_report(void);
static void jcc_report(void){
    jct_report();
    if (!g_jc.ok || !g_jc.steps) return;
    VkcStats st; vkc_stats(&st);
    fprintf(stderr, "[VK] joycaption chain: %llu steps (%.2f s on the device), %llu mirror uploads, %llu declined, %llu frames, %.1f MiB on the device\n",
            g_jc.steps, g_jc.wait_s, g_jc.uploads, g_jc.declined, st.frames, st.dev_bytes / 1048576.0);
    vkc_prof_print();   /* COLI_VK_CHAIN_PROF=1 or 2: where the device time goes */
}
