/* flux2_chain.h -- FLUX.2 klein's transformer as a dense chain on the Vulkan device (vk_chain.h). Included once by flux2.c
 * in a COLI_VULKAN build, after the CPU transformer it stands in for; COLI_VK_CHAIN decides (coli_vk_chain_decide).
 *
 * A denoising step runs every block on the device, the rows staying there from the two embedders to proj_out:
 *   x = [context_embedder(text rows) ; x_embedder(image rows, then the reference pictures' rows)]
 *   double block (text rows and image rows are two streams that share one joint attention):
 *     h = LayerNorm(x) * (1 + scale) + shift   per stream, with that stream's modulation
 *     q, k, v of h (the text stream through add_q/k/v_proj), an RMSNorm on every head of q and k (the text stream's
 *     own weights), RoPE, ONE attention of every row over all rows; the two output projections; x += gate * out
 *     h = LayerNorm(x) * (1 + scale) + shift; x += gate * w2(silu(w1 h) * w3 h), the feed-forward per stream
 *   single block over all rows: h = LayerNorm(x) * (1 + scale) + shift; q, k, v and the SwiGLU's two halves from
 *     one fused matrix; norms, RoPE, attention; x += gate * out([attention | swiglu])
 *   prediction = proj_out(LayerNorm(x) * (1 + scale) + shift) over the image rows
 * The fused matrices become several on the device (rows of a matrix are independent: q, k, v, gate and up are row views
 * of the fused weight, with no copy; a column split of the single block's output matrix is copied once, its two halves'
 * products added on the device). The modulation (the timestep's embedding through three one-row linears) stays on the CPU
 * and goes up as one buffer a step. Crossing a step: the text rows and the latents up, the prediction down.
 *
 * The rotary pairs: the CPU rotates (2i, 2i+1) in place; the device writes each pair's result into the two halves of the
 * head, (i, i + hd/2) (chain_mla.comp's interleaved style). That permutes q's and k's dimensions alike and leaves every
 * q . k as it was; v is not touched.
 *
 * The device sums in other orders than the CPU (the norms in float trees, the GEMMs by tiles, the softmax online), so a
 * prediction agrees with the CPU's to rounding.
 *
 * Declines (the CPU's path runs, its matrices on the device one by one): COLI_VK_CHAIN off, a matrix the device does not
 * take, the device's memory refusing a buffer or not holding the blocks. A device lost in a step: the step runs again on
 * the CPU. */
#include "vk_chain.h"
#include "vk_kvsplit.h"   /* vkc_dev_avail */

typedef struct {
    int ok, failed, planned, on;
    int N, Nl, Ni;               /* rows the buffers hold; latent rows (image + reference); rows predicted (the image's own) */
    VkcBuf *prm;                 /* the RMS norms of q and k: per double block [nq | nk | naq | nak] (hd each), then per single [nq | nk] */
    VkcBuf *mod;                 /* VKC_UP, a step's [mod_img 6D | mod_txt 6D | mod_single 3D | out 2D], every scale as (1 + scale) */
    VkcBuf *cs;                  /* VKC_UP, the rows' (cos, sin) pairs, [N][hd] */
    VkcBuf *txt, *lat;           /* VKC_UP: the text rows [Nt][joint], the latents [Nl][in_ch] */
    VkcBuf *x, *h, *h2, *a, *g, *u, *qkv;   /* [N][D]; g and u [N][inner]; qkv [3][N][D] */
    VkcBuf *pred, *predd;        /* [Ni][in_ch], and its read-back (VKC_DOWN) */
    unsigned long long steps;
} FxChain;

static FxChain g_fc;

static ColiVkTensor *fc_tensor(Lin *l) {
    if (l->vk) return (ColiVkTensor *)l->vk;
    if (l->m.ld) return NULL;
    int fmt = l->m.fmt == QI_I8 ? 1 : l->m.fmt == QI_BF16 ? 11 : 10;
    return coli_vk_tensor_ensure((ColiVkTensor **)&l->vk, l->m.w, l->m.fmt == QI_I8 ? l->m.sc : NULL, fmt,
                                 l->m.K, l->m.N, 0) ? (ColiVkTensor *)l->vk : NULL;
}

static void fc_off(const char *why) {
    if (!g_fc.failed) fprintf(stderr, "[VK] flux2 chain: %s; the matrices run on the device one by one\n", why);
    g_fc.failed = 1;
}

static size_t fc_esz(const Lin *l) { return l->m.fmt == QI_F32 ? 4 : l->m.fmt == QI_BF16 ? 2 : 1; }

/* rows r0 .. r0+n-1 of a matrix, as a matrix of its own that shares the bytes (nothing to free but its device copy) */
static void fc_rows(Lin *dst, const Lin *src, int r0, int n) {
    memset(dst, 0, sizeof *dst);
    dst->m = src->m;
    dst->m.N = n;
    dst->m.w = (char *)src->m.w + (size_t)r0 * src->m.K * fc_esz(src);
    if (src->m.sc) dst->m.sc = src->m.sc + r0;
    dst->gpu = 1;
}
/* columns k0 .. k0+k-1 of a matrix, copied (a column range is not contiguous). int8 rows keep their scale: the scale of
 * a row is over the whole row, and both halves of the product are taken with it. */
static int fc_cols(Lin *dst, const Lin *src, int k0, int k) {
    memset(dst, 0, sizeof *dst);
    size_t es = fc_esz(src), N = src->m.N;
    char *w = malloc(N * (size_t)k * es);
    float *sc = src->m.sc ? malloc(N * sizeof(float)) : NULL;
    if (!w || (src->m.sc && !sc)) { free(w); free(sc); return 0; }
    for (size_t r = 0; r < N; r++)
        memcpy(w + r * (size_t)k * es, (const char *)src->m.w + (r * src->m.K + (size_t)k0) * es, (size_t)k * es);
    if (sc) memcpy(sc, src->m.sc, N * sizeof(float));
    dst->m = src->m;
    dst->m.K = k;
    dst->m.w = dst->own = w;
    dst->m.sc = dst->own_sc = sc;
    dst->gpu = 1;
    return 1;
}

static void fc_block_mats(DBlock *B, Lin **m) {
    m[0] = &B->q; m[1] = &B->k; m[2] = &B->v; m[3] = &B->o; m[4] = &B->aq; m[5] = &B->ak; m[6] = &B->av; m[7] = &B->ao;
    m[8] = &B->fg; m[9] = &B->fu; m[10] = &B->fo; m[11] = &B->cfg; m[12] = &B->cfu; m[13] = &B->cfo;
}
static void fc_single_mats(SBlock *B, Lin **m) {
    m[0] = &B->q; m[1] = &B->k; m[2] = &B->v; m[3] = &B->g; m[4] = &B->u; m[5] = &B->oa; m[6] = &B->om;
}

/* When the weights load: whether the chain runs, and whether the device's memory holds every block and a step. */
static void fc_plan(Dit *d) {
    g_fc.planned = 1;
    vkc_gemm_tt(2);   /* a step's GEMMs have thousands of rows: two token tiles a workgroup run them 10-14% faster than four on 32-wide subgroups (vk_chain.h) */
    g_fc.on = vkc_init() && coli_vk_chain_decide("flux2", -1, COLI_VK_CHAIN_ON) == COLI_VK_CHAIN_ON;
    if (g_fc.on <= 0 || !coli_vk_dense()) { g_fc.on = 0; return; }
    size_t blocks = 0, D = d->dim, I = d->inner, N = 512 + 4096 + 256;
    for (int l = 0; l < d->nd; l++) {
        DBlock *B = &d->D[l];
        Lin *all[] = { &B->q, &B->k, &B->v, &B->o, &B->aq, &B->ak, &B->av, &B->ao, &B->fi, &B->fo, &B->cfi, &B->cfo };
        for (size_t k = 0; k < sizeof all / sizeof *all; k++) {
            int fmt = all[k]->m.fmt == QI_I8 ? 1 : all[k]->m.fmt == QI_BF16 ? 11 : 10;
            blocks += coli_vk_tensor_payload(fmt, all[k]->m.K, all[k]->m.N, 0) + coli_vk_buffer_alignment();
        }
    }
    for (int l = 0; l < d->ns; l++) {
        SBlock *B = &d->Sg[l];
        Lin *all[] = { &B->qkvm, &B->out };
        for (size_t k = 0; k < 2; k++) {
            int fmt = all[k]->m.fmt == QI_I8 ? 1 : all[k]->m.fmt == QI_BF16 ? 11 : 10;
            blocks += coli_vk_tensor_payload(fmt, all[k]->m.K, all[k]->m.N, 0) + 5 * coli_vk_buffer_alignment();
        }
    }
    size_t work = 4 * (7 * N * D + 2 * N * I) + (size_t)(d->nd * 4 + d->ns * 2) * d->hd * 4;
    size_t avail = vkc_dev_avail(), need = vkc_fit_reserve() + blocks + work;
    if (avail / 10 * 9 < need) {
        g_fc.on = 0;
        fprintf(stderr, "[VK] flux2: the device (%.1f GiB free) does not hold the %d + %d blocks and a step (%.1f GiB); "
                        "the matrices run on the device one by one\n", avail / 1073741824.0, d->nd, d->ns, need / 1073741824.0);
    }
}

/* The weights and the norms, once. */
static int fc_setup(Dit *d) {
    int hd = d->hd, D = d->dim, I = d->inner;
    for (int l = 0; l < d->nd; l++) {
        DBlock *B = &d->D[l];
        fc_rows(&B->fg, &B->fi, 0, I); fc_rows(&B->fu, &B->fi, I, I);
        fc_rows(&B->cfg, &B->cfi, 0, I); fc_rows(&B->cfu, &B->cfi, I, I);
        B->fo.gpu = B->cfo.gpu = 1;
    }
    for (int l = 0; l < d->ns; l++) {
        SBlock *B = &d->Sg[l];
        fc_rows(&B->q, &B->qkvm, 0, D); fc_rows(&B->k, &B->qkvm, D, D); fc_rows(&B->v, &B->qkvm, 2 * D, D);
        fc_rows(&B->g, &B->qkvm, 3 * D, I); fc_rows(&B->u, &B->qkvm, 3 * D + I, I);
        if (!fc_cols(&B->oa, &B->out, 0, D) || !fc_cols(&B->om, &B->out, D, I)) { fc_off("out of memory"); return 0; }
    }
    for (int l = 0; l < d->nd; l++) {
        Lin *m[14]; fc_block_mats(&d->D[l], m);
        for (int k = 0; k < 14; k++) if (!fc_tensor(m[k])) { fc_off("the device refused a block's matrices"); return 0; }
    }
    for (int l = 0; l < d->ns; l++) {
        Lin *m[7]; fc_single_mats(&d->Sg[l], m);
        for (int k = 0; k < 7; k++) if (!fc_tensor(m[k])) { fc_off("the device refused a block's matrices"); return 0; }
        /* the halves of the output matrix are on the device now: their host copies are not needed again */
        free(d->Sg[l].oa.own); free(d->Sg[l].oa.own_sc); free(d->Sg[l].om.own); free(d->Sg[l].om.own_sc);
        d->Sg[l].oa.own = d->Sg[l].om.own = NULL; d->Sg[l].oa.own_sc = d->Sg[l].om.own_sc = NULL;
        d->Sg[l].oa.m.w = d->Sg[l].om.m.w = NULL; d->Sg[l].oa.m.sc = d->Sg[l].om.m.sc = NULL;
    }
    Lin *sm[] = { &d->xe, &d->ce, &d->po };
    for (int k = 0; k < 3; k++) if (!fc_tensor(sm[k])) { fc_off("the device refused an embedder"); return 0; }
    size_t per = (size_t)d->nd * 4 * hd + (size_t)d->ns * 2 * hd;
    float *n = malloc(per * sizeof(float));
    if (!n) return 0;
    float *p = n;
    for (int l = 0; l < d->nd; l++) {
        memcpy(p, d->D[l].nq, (size_t)hd * 4); memcpy(p + hd, d->D[l].nk, (size_t)hd * 4);
        memcpy(p + 2 * hd, d->D[l].naq, (size_t)hd * 4); memcpy(p + 3 * hd, d->D[l].nak, (size_t)hd * 4);
        p += 4 * hd;
    }
    for (int l = 0; l < d->ns; l++) {
        memcpy(p, d->Sg[l].nq, (size_t)hd * 4); memcpy(p + hd, d->Sg[l].nk, (size_t)hd * 4);
        p += 2 * hd;
    }
    g_fc.prm = vkc_buf(per * 4, VKC_DEV);
    int ok = g_fc.prm && vkc_begin() && vkc_write(g_fc.prm, 0, n, per * 4) && vkc_submit(1);
    free(n);
    g_fc.mod = vkc_buf((size_t)17 * D * 4, VKC_UP);
    if (!ok || !g_fc.mod) { fc_off("the device refused the parameters' buffer"); return 0; }
    g_fc.ok = 1;
    fprintf(stderr, "[VK] flux2 chain: %d + %d blocks on the device\n", d->nd, d->ns);
    return 1;
}

static int fc_buffers(Dit *d, int N, int Nt, int Nl, int Ni) {
    size_t D = d->dim, I = d->inner, t = N;
    int ok = vkc_reserve(&g_fc.x, t * D * 4, VKC_DEV) && vkc_reserve(&g_fc.h, t * D * 4, VKC_DEV) &&
             vkc_reserve(&g_fc.h2, t * D * 4, VKC_DEV) && vkc_reserve(&g_fc.a, t * D * 4, VKC_DEV) &&
             vkc_reserve(&g_fc.g, t * I * 4, VKC_DEV) && vkc_reserve(&g_fc.u, t * I * 4, VKC_DEV) &&
             vkc_reserve(&g_fc.qkv, 3 * t * D * 4, VKC_DEV) && vkc_reserve(&g_fc.cs, t * d->hd * 4, VKC_UP) &&
             vkc_reserve(&g_fc.txt, (size_t)Nt * d->joint * 4, VKC_UP) &&
             vkc_reserve(&g_fc.lat, (size_t)Nl * d->in_ch * 4, VKC_UP) &&
             vkc_reserve(&g_fc.pred, (size_t)Ni * d->in_ch * 4, VKC_DEV) &&
             vkc_reserve(&g_fc.predd, (size_t)Ni * d->in_ch * 4, VKC_DOWN);
    if (!ok) { fc_off("the device refused a step's buffers"); return 0; }
    return 1;
}

/* The attention of every row over all rows, in slices of rows that end their submission (COLI_VK_ATTN_SLICE): a big
 * picture's attention is seconds a block on an integrated GPU, past a driver's job timeout. */
static int fc_attn(const Dit *d, int N, size_t KO, size_t VO) {
    int D = d->dim, H = d->heads, hd = d->hd;
    int rr = vkc_attn_full_slice(N, N, H, hd);
    /* the attention on the matrix units where the device has them: flash attention (chain_attn_fa.comp), or with FLUX2_ATTN=coop the two-pass
     * kernel; FLUX2_ATTN=f32 keeps the f32 kernel. Their operands are f16, the f32 path's result to about 1e-3 (less than the weights' own rounding). */
    const char *ae = getenv("FLUX2_ATTN");
    int kind = 0, ok = 1;                  /* 0 the f32 kernel, 1 the two-pass matrix kernel, 2 flash */
    if (!(ae && !strcmp(ae, "f32"))) kind = ae && !strcmp(ae, "coop") ? vkc_attn_full_coop_ready(hd) : 2 * vkc_attn_full_flash_ready(hd);
    for (int r0 = 0; ok && r0 < N; r0 += rr) {
        int n = N - r0 < rr ? N - r0 : rr;
        VkcAttnFull f = {n, N, H, hd, r0 * D, D, (int)KO, (int)VO, D, r0 * D, D, 1.f / sqrtf((float)hd)};
        ok = (kind == 2 && vkc_attn_full_flash(g_fc.qkv, g_fc.a, &f)) || (kind == 1 && vkc_attn_full_coop(g_fc.qkv, g_fc.a, &f)) ||
             vkc_attn_full(g_fc.qkv, g_fc.a, &f);   /* a kernel that declines (a scratch too big for the device) records nothing: the f32 one takes the slice */
        ok = ok && (r0 + rr >= N || (vkc_submit(0) && vkc_begin()));
    }
    return ok;
}

/* One step on the device. txt[Nt][joint], lat[Nl][in_ch] (the image rows, then the reference pictures'), cs/sn [N][hd]
 * (the repeated-pair tables, N = Nt + Nl), the three modulation vectors and the output norm's [scale | shift]; the
 * prediction of the first Ni latent rows goes to out. 0: not taken (the CPU runs the step). */
static int fc_step(Dit *d, const float *txt, int Nt, const float *lat, int Nl, int Ni, const float *cs, const float *sn,
                   const float *mod_i, const float *mod_t, const float *mod_s, const float *emb, float *out) {
    if (!g_fc.planned) fc_plan(d);
    if (g_fc.on <= 0 || g_fc.failed || vkc_lost()) return 0;
    if (!g_fc.ok && !fc_setup(d)) return 0;
    const int D = d->dim, H = d->heads, hd = d->hd, I = d->inner, N = Nt + Nl, C = d->in_ch;
    if (hd != 128 && hd != 64 && hd != 32) { fc_off("a head width the attention does not take"); return 0; }
    if (hd % 2 || D > 4096) { fc_off("a head or a row its ops do not take"); return 0; }
    if (!vkc_attn_full_ready()) { fc_off("the full attention does not load for this head size"); return 0; }
    if (!vkc_enc_ready()) { fc_off("the layer-norm shader does not load"); return 0; }
    if (N != g_fc.N || Nl != g_fc.Nl || Ni != g_fc.Ni) {
        if (!fc_buffers(d, N, Nt, Nl, Ni)) return 0;
        g_fc.N = N; g_fc.Nl = Nl; g_fc.Ni = Ni;
    }
    {                                      /* the rows' rotations: (cos, sin) pairs */
        float *c = vkc_ptr(g_fc.cs);
        for (int r = 0; r < N; r++)
            for (int j = 0; j < hd / 2; j++) {
                c[(size_t)r * hd + 2 * j] = cs[(size_t)r * hd + 2 * j];
                c[(size_t)r * hd + 2 * j + 1] = sn[(size_t)r * hd + 2 * j];
            }
    }
    memcpy(vkc_ptr(g_fc.txt), txt, (size_t)Nt * d->joint * 4);
    memcpy(vkc_ptr(g_fc.lat), lat, (size_t)Nl * C * 4);
    /* the modulation, every scale as (1 + scale): the norm multiplies by w and adds the bias */
    float *mv = vkc_ptr(g_fc.mod);
    const int MI = 0, MT = 6 * D, MS = 12 * D, MO = 15 * D;
    for (int s = 0; s < 6; s++)
        for (int i = 0; i < D; i++) {
            float vi = mod_i[s * D + i], vt = mod_t[s * D + i];
            if (s == 1 || s == 4) { vi += 1.f; vt += 1.f; }
            mv[MI + s * D + i] = vi; mv[MT + s * D + i] = vt;
        }
    for (int s = 0; s < 3; s++)
        for (int i = 0; i < D; i++) mv[MS + s * D + i] = mod_s[s * D + i] + (s == 1 ? 1.f : 0.f);
    for (int i = 0; i < D; i++) { mv[MO + i] = 1.f + emb[i]; mv[MO + D + i] = emb[D + i]; }

    const size_t KO = (size_t)N * D, VO = 2 * KO, TD = (size_t)Nt * D, TI = (size_t)Nt * I;
    VkcMlaRow rq = {N * H, H, hd, hd, VKC_ROPE_INTERLEAVED, 0, D, hd, 0, D, hd, 0, hd, 0, 0, 0, 0.f}, rk = rq;
    rk.x_off = rk.y_off = (int)KO;
    VkcEw sw = {VKC_EW_SWIGLU, N * I, I, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    VkcEw add = {VKC_EW_ADD, N * D, D, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    int ok = vkc_begin() &&
         vkc_matmul(fc_tensor(&d->ce), g_fc.txt, 0, g_fc.x, 0, Nt) &&
         vkc_matmul(fc_tensor(&d->xe), g_fc.lat, 0, g_fc.x, TD, Nl);
    size_t pb = 0;
    for (int l = 0; ok && l < d->nd; l++) {
        DBlock *B = &d->D[l];
        /* LayerNorm with (1 + scale) and shift: image/reference rows with the image stream's, text rows with the text's */
        VkcEncNorm ni = {0, Nl, D, (int)TD, D, 0, 0, (int)TD, D, MI + D, MI, 0, d->eps};
        VkcEncNorm nt = {0, Nt, D, 0, D, 0, 0, 0, D, MT + D, MT, 0, d->eps};
        VkcNorm qi = {Nl * H, hd, H, (int)TD, D, hd, (int)TD, D, hd, (int)pb, 0, 0, d->eps, 1.f};
        VkcNorm ki = qi; ki.x_off = ki.y_off = (int)(KO + TD); ki.w_off = (int)(pb + hd);
        VkcNorm qt = {Nt * H, hd, H, 0, D, hd, 0, D, hd, (int)(pb + 2 * hd), 0, 0, d->eps, 1.f};
        VkcNorm kt = qt; kt.x_off = kt.y_off = (int)KO; kt.w_off = (int)(pb + 3 * hd);
        VkcEw gi = {VKC_EW_GATE_ADD, Nl * D, D, 1, 0, 0, (int)TD, (int)TD, (int)TD, 0, MI + 2 * D, 1.f};
        VkcEw gt = {VKC_EW_GATE_ADD, Nt * D, D, 1, 0, 0, 0, 0, 0, 0, MT + 2 * D, 1.f};
        VkcEw gim = gi, gtm = gt;
        gim.e_off = MI + 5 * D; gtm.e_off = MT + 5 * D;
        VkcEncNorm ni2 = ni, nt2 = nt;
        ni2.w_off = MI + 4 * D; ni2.bias_off = MI + 3 * D; nt2.w_off = MT + 4 * D; nt2.bias_off = MT + 3 * D;
        ok = vkc_enc_norm(g_fc.x, NULL, g_fc.mod, g_fc.h, &ni) && vkc_enc_norm(g_fc.x, NULL, g_fc.mod, g_fc.h, &nt) &&
             vkc_matmul(fc_tensor(&B->q), g_fc.h, TD, g_fc.qkv, TD, Nl) &&
             vkc_matmul(fc_tensor(&B->k), g_fc.h, TD, g_fc.qkv, KO + TD, Nl) &&
             vkc_matmul(fc_tensor(&B->v), g_fc.h, TD, g_fc.qkv, VO + TD, Nl) &&
             vkc_matmul(fc_tensor(&B->aq), g_fc.h, 0, g_fc.qkv, 0, Nt) &&
             vkc_matmul(fc_tensor(&B->ak), g_fc.h, 0, g_fc.qkv, KO, Nt) &&
             vkc_matmul(fc_tensor(&B->av), g_fc.h, 0, g_fc.qkv, VO, Nt) &&
             vkc_norm(g_fc.qkv, g_fc.prm, g_fc.qkv, &qi) && vkc_norm(g_fc.qkv, g_fc.prm, g_fc.qkv, &ki) &&
             vkc_norm(g_fc.qkv, g_fc.prm, g_fc.qkv, &qt) && vkc_norm(g_fc.qkv, g_fc.prm, g_fc.qkv, &kt) &&
             vkc_mla_rope(g_fc.qkv, g_fc.cs, g_fc.qkv, &rq) && vkc_mla_rope(g_fc.qkv, g_fc.cs, g_fc.qkv, &rk) &&
             fc_attn(d, N, KO, VO) &&
             vkc_matmul(fc_tensor(&B->o), g_fc.a, TD, g_fc.h2, TD, Nl) &&
             vkc_matmul(fc_tensor(&B->ao), g_fc.a, 0, g_fc.h2, 0, Nt) &&
             vkc_ew(g_fc.x, g_fc.x, g_fc.h2, NULL, g_fc.mod, &gi) && vkc_ew(g_fc.x, g_fc.x, g_fc.h2, NULL, g_fc.mod, &gt) &&
             vkc_enc_norm(g_fc.x, NULL, g_fc.mod, g_fc.h, &ni2) && vkc_enc_norm(g_fc.x, NULL, g_fc.mod, g_fc.h, &nt2) &&
             vkc_matmul(fc_tensor(&B->fg), g_fc.h, TD, g_fc.g, TI, Nl) &&
             vkc_matmul(fc_tensor(&B->fu), g_fc.h, TD, g_fc.u, TI, Nl) &&
             vkc_matmul(fc_tensor(&B->cfg), g_fc.h, 0, g_fc.g, 0, Nt) &&
             vkc_matmul(fc_tensor(&B->cfu), g_fc.h, 0, g_fc.u, 0, Nt) &&
             vkc_ew(g_fc.g, g_fc.g, g_fc.u, NULL, NULL, &sw) &&
             vkc_matmul(fc_tensor(&B->fo), g_fc.g, TI, g_fc.h2, TD, Nl) &&
             vkc_matmul(fc_tensor(&B->cfo), g_fc.g, 0, g_fc.h2, 0, Nt) &&
             vkc_ew(g_fc.x, g_fc.x, g_fc.h2, NULL, g_fc.mod, &gim) && vkc_ew(g_fc.x, g_fc.x, g_fc.h2, NULL, g_fc.mod, &gtm) &&
             vkc_submit(0);   /* a submission a block: no single one runs for seconds */
        pb += 4 * (size_t)hd;
        ok = ok && vkc_begin();
    }
    for (int l = 0; ok && l < d->ns; l++) {
        SBlock *B = &d->Sg[l];
        VkcEncNorm ns = {0, N, D, 0, D, 0, 0, 0, D, MS + D, MS, 0, d->eps};
        VkcNorm q = {N * H, hd, H, 0, D, hd, 0, D, hd, (int)pb, 0, 0, d->eps, 1.f};
        VkcNorm k = q; k.x_off = k.y_off = (int)KO; k.w_off = (int)(pb + hd);
        VkcEw gs = {VKC_EW_GATE_ADD, N * D, D, 1, 0, 0, 0, 0, 0, 0, MS + 2 * D, 1.f};
        ok = vkc_enc_norm(g_fc.x, NULL, g_fc.mod, g_fc.h, &ns) &&
             vkc_matmul(fc_tensor(&B->q), g_fc.h, 0, g_fc.qkv, 0, N) &&
             vkc_matmul(fc_tensor(&B->k), g_fc.h, 0, g_fc.qkv, KO, N) &&
             vkc_matmul(fc_tensor(&B->v), g_fc.h, 0, g_fc.qkv, VO, N) &&
             vkc_matmul(fc_tensor(&B->g), g_fc.h, 0, g_fc.g, 0, N) &&
             vkc_matmul(fc_tensor(&B->u), g_fc.h, 0, g_fc.u, 0, N) &&
             vkc_norm(g_fc.qkv, g_fc.prm, g_fc.qkv, &q) && vkc_norm(g_fc.qkv, g_fc.prm, g_fc.qkv, &k) &&
             vkc_mla_rope(g_fc.qkv, g_fc.cs, g_fc.qkv, &rq) && vkc_mla_rope(g_fc.qkv, g_fc.cs, g_fc.qkv, &rk) &&
             fc_attn(d, N, KO, VO) &&
             vkc_ew(g_fc.g, g_fc.g, g_fc.u, NULL, NULL, &sw) &&
             vkc_matmul(fc_tensor(&B->oa), g_fc.a, 0, g_fc.h2, 0, N) &&
             vkc_matmul(fc_tensor(&B->om), g_fc.g, 0, g_fc.h, 0, N) &&
             vkc_ew(g_fc.h2, g_fc.h2, g_fc.h, NULL, NULL, &add) &&
             vkc_ew(g_fc.x, g_fc.x, g_fc.h2, NULL, g_fc.mod, &gs) &&
             vkc_submit(0);
        pb += 2 * (size_t)hd;
        ok = ok && vkc_begin();
    }
    VkcEncNorm no = {0, Ni, D, (int)TD, D, 0, 0, (int)TD, D, MO, MO + D, 0, d->eps};
    ok = ok && vkc_enc_norm(g_fc.x, NULL, g_fc.mod, g_fc.h, &no) &&
         vkc_matmul(fc_tensor(&d->po), g_fc.h, TD, g_fc.pred, 0, Ni) &&
         vkc_copy(g_fc.predd, 0, g_fc.pred, 0, (size_t)Ni * C) && vkc_submit(1);
    if (!ok) {
        if (!vkc_lost()) { vkc_finish(); coli_vk_mark_lost_dev(0); }
        fc_off("a frame failed (the device was lost); this step runs again on the CPU");
        return 0;
    }
    memcpy(out, vkc_ptr(g_fc.predd), (size_t)Ni * C * 4);
    g_fc.steps++;
    return 1;
}

static void fc_report(void) {
    if (!g_fc.ok || !g_fc.steps) return;
    VkcStats st; vkc_stats(&st);
    fprintf(stderr, "[VK] flux2 chain: %llu steps, %llu frames (%llu ops, %llu matmuls, %llu tiled GEMM), "
                    "%.1f ms waiting for the device, %.1f MiB on the device\n",
            g_fc.steps, st.frames, st.ops, st.matmuls, st.gemms, st.wait_ms, st.dev_bytes / 1048576.0);
    vkc_prof_print();   /* COLI_VK_CHAIN_PROF=1 or 2: where the device time goes */
}
