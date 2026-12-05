/* zimage_vae_vk.h -- the VAE decoder of zimage.c on the Vulkan chain (vk_chain.h): FLUX.2's device decoder (flux2_vae_vk.h) for
 * the 16-channel Flux VAE Z-Image uses. Included by zimage.c in a COLI_VULKAN build after the CPU decoder's pieces; it runs when the
 * transformer's chain does (COLI_VK_CHAIN), and vae_decode's CPU path otherwise or when anything here fails.
 *
 * The same arithmetic as the CPU's, the maps channel-last on the device from conv_in to conv_out:
 *   - a 3x3 convolution is chain_vae.comp's taps of a band of output rows (zero padding, the nearest 2x upsample of an up
 *     block folded into the read) and one GEMM over them with the f32 weights zimage.c permuted to
 *     [cout][kx][ky][cin], then its bias (vkc_enc_bias);
 *   - GroupNorm (+ SiLU) is chain_gn.comp: partial statistics a chunk of pixels, merged per group, then applied;
 *   - a 1x1 shortcut conv is a GEMM and its bias; a residual is chain_ew.comp's ADD;
 *   - the mid block's single-head attention over every pixel (512 channels a head) runs between the two mid resnets as GroupNorm, three
 *     GEMMs and their biases, chain_attnf's bidirectional mode (vkc_attn_w with win = -1: every row over all the pixels), the output
 *     GEMM and bias and the residual add; where the chain's attention does not take it (a head dim other than 256 or 512, fewer than
 *     COLI_VK_ATTN_F pixels, COLI_VK_ZI_VAEATTN=cpu) the map comes down, the CPU's attention runs and it goes back up (33 MB at 1024x1024);
 *   - z / scaling + shift run on the CPU before the upload (this VAE has no post_quant_conv), the clamp and the uint8 rounding
 *     after the read-back.
 * The device sums in other orders than the CPU (the statistics in float trees, the GEMMs by tiles), so the pixels agree with
 * the CPU's to rounding. */
#include "vk_chain.h"

#define ZVV_TAPS ((size_t)64 << 20)   /* floats of a band's taps (256 MB) */

static struct {
    int ok, failed;
    VkcBuf *prm;                       /* the decoder's convs' biases, then every norm's gamma and beta */
    VkcBuf *cur;                       /* whichever of the two the run in progress reads (zvv_bias, zvv_gn) */
    VkcBuf *q;                         /* a band's taps */
    VkcBuf *st;                        /* GroupNorm's statistics */
    size_t st_floats;
    void *at[4];                       /* the mid attention's q, k, v and output matrices (ColiVkTensor) */
    int abo[4];                        /* and their biases' places in prm */
    unsigned long long decodes;
} g_zvv;

static void zvv_off(const char *why) {
    if (!g_zvv.failed) fprintf(stderr, "[VK] zimage vae: %s; the VAE decodes on the CPU\n", why);
    g_zvv.failed = 1;
}

/* every conv the device runs, in the order their biases are laid out */
static int zvv_convs(Vae *v, Conv **cv) {
    int n = 0;
    cv[n++] = &v->in;
    for (int m = 0; m < 2; m++) { cv[n++] = &v->mid[m].c1; cv[n++] = &v->mid[m].c2; if (v->mid[m].has_sc) cv[n++] = &v->mid[m].sc; }
    for (int b = 0; b < 4; b++) {
        for (int r = 0; r < 3; r++) {
            VRes *rs = &v->up[b][r];
            cv[n++] = &rs->c1; cv[n++] = &rs->c2;
            if (rs->has_sc) cv[n++] = &rs->sc;
        }
        if (b < 3) cv[n++] = &v->upc[b];
    }
    cv[n++] = &v->out;
    return n;
}
static int zvv_setup(Vae *v) {
    Conv *cv[2 + 3 * 2 + 4 * 3 * 3 + 3 + 2];
    int nc = zvv_convs(v, cv);
    /* norms: (gn, channels) */
    struct { GNorm *g; int C; } nm[2 * 2 + 4 * 3 * 2 + 3]; int nn = 0;
    for (int m = 0; m < 2; m++) { nm[nn].g = &v->mid[m].n1; nm[nn++].C = v->mid[m].cin; nm[nn].g = &v->mid[m].n2; nm[nn++].C = v->mid[m].cout; }
    for (int b = 0; b < 4; b++)
        for (int r = 0; r < 3; r++) {
            nm[nn].g = &v->up[b][r].n1; nm[nn++].C = v->up[b][r].cin;
            nm[nn].g = &v->up[b][r].n2; nm[nn++].C = v->up[b][r].cout;
        }
    nm[nn].g = &v->nout; nm[nn++].C = v->ch[3];
    nm[nn].g = &v->att.gn; nm[nn++].C = v->ch[0];
    size_t n = 0;
    for (int k = 0; k < nc; k++) { cv[k]->bo = (int)n; n += cv[k]->cout; }
    for (int k = 0; k < nn; k++) { nm[k].g->wo = (int)n; n += 2 * (size_t)nm[k].C; }
    Lin *al[4] = {&v->att.q, &v->att.k, &v->att.v, &v->att.o};
    {   /* COLI_VK_ZI_VAEATTN_CHECK=3 (a test; the picture is lost): seeded random attention weights, before they go to the device, so the CPU's and the
         * device's attention run on the same ones: the model's own attention is degenerate (every pixel gets the same output, whatever the scale, a bias
         * or a key), and a wrong scale, a missing bias or key shows only in an attention that spreads */
        const char *ck = getenv("COLI_VK_ZI_VAEATTN_CHECK");
        if (ck && atoi(ck) == 3) {
            unsigned st = 777u;
            const float amp[4] = {0.1f, 0.1f, 0.05f, 0.05f}, bamp[4] = {0.5f, 0.5f, 0.2f, 0.2f};
            for (int k = 0; k < 4; k++) {
                float *w = (float *)al[k]->m.w;
                size_t C = (size_t)v->ch[0];
                for (size_t i = 0; i < C * C; i++) { st = st * 1664525u + 1013904223u; w[i] = ((st >> 8) * (1.f / 16777216.f) - 0.5f) * 2.f * amp[k]; }
                for (size_t i = 0; i < C; i++) { st = st * 1664525u + 1013904223u; al[k]->bias[i] = ((st >> 8) * (1.f / 16777216.f) - 0.5f) * 2.f * bamp[k]; }
            }
        }
    }
    for (int k = 0; k < 4; k++) { g_zvv.abo[k] = (int)n; n += (size_t)v->ch[0]; }
    float *a = malloc(n * sizeof(float));
    if (!a) return 0;
    for (int k = 0; k < 4; k++) memcpy(a + g_zvv.abo[k], al[k]->bias, (size_t)v->ch[0] * sizeof(float));
    for (int k = 0; k < nc; k++) memcpy(a + cv[k]->bo, cv[k]->b, (size_t)cv[k]->cout * sizeof(float));
    for (int k = 0; k < nn; k++) {
        memcpy(a + nm[k].g->wo, nm[k].g->g, (size_t)nm[k].C * sizeof(float));
        memcpy(a + nm[k].g->wo + nm[k].C, nm[k].g->b, (size_t)nm[k].C * sizeof(float));
    }
    g_zvv.prm = vkc_buf(n * sizeof(float), VKC_DEV);
    int ok = g_zvv.prm && vkc_begin() && vkc_write(g_zvv.prm, 0, a, n * sizeof(float)) && vkc_submit(1);
    free(a);
    for (int k = 0; ok && k < nc; k++)
        ok = coli_vk_tensor_ensure((ColiVkTensor **)&cv[k]->vk, cv[k]->w, NULL, 10, cv[k]->cin * cv[k]->k * cv[k]->k,
                                   cv[k]->cout, 0);
    for (int k = 0; ok && k < 4; k++)   /* the attention's matrices: f32 [out][in] rows, as the convolutions' */
        ok = coli_vk_tensor_ensure((ColiVkTensor **)&g_zvv.at[k], al[k]->m.w, NULL, 10, v->ch[0], v->ch[0], 0);
    if (!ok) { zvv_off(vkc_lost() ? "the device was lost" : "the device refused its weights"); return 0; }
    g_zvv.ok = 1;
    return 1;
}

static int zvv_bias(VkcBuf *y, size_t yo, int rows, const Conv *c) {
    VkcEncBias b = {1, rows * c->cout, c->cout, (int)yo, c->cout, c->bo, 0};
    return vkc_enc_bias(y, g_zvv.cur, &b);
}
/* y = SiLU(GroupNorm(x)) over an HW-pixel map of C channels */
static int zvv_gn(const Vae *v, VkcBuf *x, VkcBuf *y, int HW, int C, const GNorm *g, int act) {
    size_t need = vkc_gnorm_stats_floats(HW, v->groups);
    if (need > g_zvv.st_floats) {
        if (!vkc_reserve(&g_zvv.st, need * sizeof(float), VKC_DEV)) return 0;
        g_zvv.st_floats = need;
    }
    VkcGn p = {HW, C, v->groups, 0, 0, g->wo, act, v->eps};
    return vkc_gnorm(x, y, g_zvv.st, g_zvv.cur, &p);
}
/* y = conv3x3(x) + bias over an Ho x Wo map (x H x W, upsampled 2x first with up), in bands of output rows; a submission a band */
static int zvv_conv3(const Conv *c, VkcBuf *x, int H, int W, int up, VkcBuf *y) {
    int C = c->cin, Co = c->cout, Ho = H << up, Wo = W << up;
    size_t per_row = (size_t)Wo * 9 * C;
    int band = (int)(ZVV_TAPS / per_row);
    if (band > 65535 / Wo) band = 65535 / Wo;   /* vkc_matmul's rows a call */
    if (band < 1) band = 1;
    if (band > Ho) band = Ho;
    if (!vkc_reserve(&g_zvv.q, (size_t)band * per_row * sizeof(float), VKC_DEV)) return 0;
    int ok = 1;
    for (int y0 = 0; ok && y0 < Ho; y0 += band) {
        int nb = Ho - y0 < band ? Ho - y0 : band;
        VkcVae p = {0, C, H, W, up, Ho, Wo, y0, (int)((size_t)nb * per_row), 0, 0, Co, 0};
        ok = vkc_vae(x, g_zvv.q, NULL, &p) &&
             vkc_matmul((ColiVkTensor *)c->vk, g_zvv.q, 0, y, (size_t)y0 * Wo * Co, nb * Wo) &&
             zvv_bias(y, (size_t)y0 * Wo * Co, nb * Wo, c) && vkc_submit(0) && vkc_begin();
    }
    return ok;
}
static VkcBuf *zvv_map(size_t floats) { return vkc_buf(floats * sizeof(float), VKC_DEV); }
/* one residual block; x is kept (the caller frees it), the result is new */
static VkcBuf *zvv_resnet(const Vae *v, const VRes *r, VkcBuf *x, int H, int W) {
    size_t HW = (size_t)H * W;
    VkcBuf *pa = zvv_map(HW * r->cin), *t = zvv_map(HW * r->cout), *pb = zvv_map(HW * r->cout), *y = zvv_map(HW * r->cout);
    VkcBuf *s = r->has_sc ? zvv_map(HW * r->cout) : NULL;
    int ok = pa && t && pb && y && (!r->has_sc || s) &&
             zvv_gn(v, x, pa, (int)HW, r->cin, &r->n1, 1) && zvv_conv3(&r->c1, pa, H, W, 0, t) &&
             zvv_gn(v, t, pb, (int)HW, r->cout, &r->n2, 1) && zvv_conv3(&r->c2, pb, H, W, 0, y);
    for (size_t p0 = 0; ok && s && p0 < HW; p0 += 32768) {   /* the 1x1 shortcut of x, 32768 pixels a GEMM */
        int np = HW - p0 < 32768 ? (int)(HW - p0) : 32768;
        ok = vkc_matmul((ColiVkTensor *)r->sc.vk, x, p0 * r->cin, s, p0 * r->cout, np) && zvv_bias(s, p0 * r->cout, np, &r->sc);
    }
    VkcEw add = {VKC_EW_ADD, (int)(HW * r->cout), r->cout, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    ok = ok && vkc_ew(y, y, s ? s : x, NULL, NULL, &add) && vkc_submit(0) && vkc_begin();
    vkc_free(pa); vkc_free(t); vkc_free(pb); vkc_free(s);
    if (!ok) { vkc_free(y); return NULL; }
    return y;
}

/* y[HW][C] = x @ W^T + bias for the attention's matrix k (0 q, 1 k, 2 v, 3 output), 32768 pixels a GEMM */
static int zvv_alin(int k, VkcBuf *x, VkcBuf *y, int HW, int C) {
    for (int p0 = 0; p0 < HW; p0 += 32768) {
        int np = HW - p0 < 32768 ? HW - p0 : 32768;
        VkcEncBias b = {1, np * C, C, p0 * C, C, g_zvv.abo[k], 0};
        if (!vkc_matmul((ColiVkTensor *)g_zvv.at[k], x, (size_t)p0 * C, y, (size_t)p0 * C, np) || !vkc_enc_bias(y, g_zvv.cur, &b)) return 0;
    }
    return 1;
}
/* x += attention(x) over an H x W map: 1 when it ran on the device, 0 when the chain's attention does not take this shape (nothing
 * of x is changed: the output is added last) and -1 on a failure. COLI_VK_ZI_VAEATTN=cpu: 0 */
static int zvv_attn(const Vae *v, VkcBuf *x, int H, int W) {
    const int C = v->ch[0], HW = H * W;
    const char *e = getenv("COLI_VK_ZI_VAEATTN");
    if ((e && !strcmp(e, "cpu")) || (C != 256 && C != 512) || HW < 16 || (size_t)HW * C > (size_t)INT_MAX) return 0;
    VkcBuf *pa = zvv_map((size_t)HW * C), *q = zvv_map((size_t)HW * C), *k = zvv_map((size_t)HW * C), *vv = zvv_map((size_t)HW * C);
    VkcBuf *o = zvv_map((size_t)HW * C);
    float *chk = NULL;   /* COLI_VK_ZI_VAEATTN_CHECK=1: the map before, to run the CPU's attention on it after (a test) */
    if (getenv("COLI_VK_ZI_VAEATTN_CHECK") && pa && (chk = fmalloc((size_t)HW * C))) {
        if (!(vkc_submit(1) && vkc_read(x, 0, chk, (size_t)HW * C * sizeof(float)) && vkc_begin())) { free(chk); chk = NULL; }
        else if (atoi(getenv("COLI_VK_ZI_VAEATTN_CHECK")) >= 2) {   /* =2 and 3: noise in place of the map (the picture is lost): the real map's attention is nearly one-hot, */
            unsigned st = 12345u;                                   /* so scale, a bias or a missing key hardly show in it, and in noise they do */
            for (size_t i = 0; i < (size_t)HW * C; i++) { st = st * 1664525u + 1013904223u; chk[i] = ((st >> 8) * (1.f / 16777216.f) - 0.5f) * 4.f; }
            if (!(vkc_write(x, 0, chk, (size_t)HW * C * sizeof(float)))) { free(chk); chk = NULL; }
        }
    }
    int ok = pa && q && k && vv && o && zvv_gn(v, x, pa, HW, C, &v->att.gn, 0) &&
             zvv_alin(0, pa, q, HW, C) && zvv_alin(1, pa, k, HW, C) && zvv_alin(2, pa, vv, HW, C), ran = 0;
    if (ok) {
        VkcAttnW p = {{HW, 1, 1, C, HW - 1, HW, 0, C, C, 0, 0, 0, 0, 0, C, 0, 0, 1.f / sqrtf((float)C), 0, 0}, -1, 0, C, 1, 0, 0};
        ran = vkc_attn_w(q, k, vv, o, NULL, NULL, NULL, &p);
    }
    if (ok && ran) {   /* the output projection into pa (free now), then the residual */
        VkcEw add = {VKC_EW_ADD, HW * C, C, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
        ok = zvv_alin(3, o, pa, HW, C) && vkc_ew(x, x, pa, NULL, NULL, &add) && vkc_submit(0) && vkc_begin();
        if (ok && chk) {
            float *dev = fmalloc((size_t)HW * C), *t1 = fmalloc((size_t)HW * C), *t2 = fmalloc((size_t)HW * C), *t3 = fmalloc((size_t)HW * C), *t4 = fmalloc((size_t)HW * C);
            if (vkc_submit(1) && vkc_read(x, 0, dev, (size_t)HW * C * sizeof(float)) && vkc_begin()) {
                float *in = fmalloc((size_t)HW * C);
                memcpy(in, chk, (size_t)HW * C * sizeof(float));
                vattn_fwd(v, &v->att, chk, H, W, t1, t2, t3, t4);
                /* the attention's own change to the map (output minus input), not the map: the residual is most of it */
                double num = 0, den = 0, var = 0;
                double *mu = calloc(C, sizeof(double));   /* the attention's change averaged over the pixels, per channel: for a nearly uniform attention it is most of the change, */
                if (mu) {                                  /* and an error in the rest (a scale, a bias, a key) hides behind it */
                    for (size_t i = 0; i < (size_t)HW * C; i++) mu[i % C] += ((double)chk[i] - in[i]) / HW;
                    for (size_t i = 0; i < (size_t)HW * C; i++) { double r = (double)chk[i] - in[i] - mu[i % C]; var += r * r; }
                    free(mu);
                }
                for (size_t i = 0; i < (size_t)HW * C; i++) { double d = ((double)dev[i] - chk[i]), r = (double)chk[i] - in[i]; num += d * d; den += r * r; }
                fprintf(stderr, "[VK] zimage vae attention check: the device against the CPU, rel %.3e of the attention's change, %.3e of its variation across pixels (%d x %d pixels, %d channels)\n",
                        sqrt(num / (den > 0 ? den : 1)), sqrt(num / (var > 0 ? var : 1)), H, W, C);
                free(in);
            }
            free(dev); free(t1); free(t2); free(t3); free(t4);
        }
    }
    free(chk);
    vkc_free(pa); vkc_free(q); vkc_free(k); vkc_free(vv); vkc_free(o);
    return ok ? ran : -1;
}

/* vae_decode on the device: 0, or -1 (nothing written; the CPU decodes) */
static int zvv_decode(Vae *v, const float *z, int gh, int gw, uint8_t *rgba, float *rgb_f) {
    if (g_zvv.failed || vkc_lost() || !vkc_vae_ready() || !vkc_gnorm_ready() || !vkc_enc_ready() || !z) return -1;
    if (!g_zvv.ok && !zvv_setup(v)) return -1;
    g_zvv.cur = g_zvv.prm;
    const int LC = v->latent_ch;
    int H = gh, W = gw;
    size_t HW = (size_t)H * W;
    float *a = fmalloc(HW * LC), *b = fmalloc(HW * LC);
    VkcBuf *x = NULL, *bb = NULL, *nx = NULL;
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < gh * gw; p++)
        for (int c = 0; c < LC; c++) a[(size_t)p * LC + c] = z[(size_t)c * gh * gw + p] / v->scaling + v->shift;
    int ok = 1;
    memcpy(b, a, HW * LC * sizeof(float));                  /* no post-quant convolution in this VAE */
    ok = (bb = zvv_map(HW * LC)) && (x = zvv_map(HW * v->ch[0])) && vkc_begin() &&
         vkc_write(bb, 0, b, HW * LC * sizeof(float)) && zvv_conv3(&v->in, bb, H, W, 0, x);
    free(a); free(b);
    vkc_free(bb); bb = NULL;
    /* mid: a resnet, the attention (on the device where the chain's attention takes it, else on the CPU), a resnet */
    ok = ok && (nx = zvv_resnet(v, &v->mid[0], x, H, W));
    if (ok) { vkc_free(x); x = nx; nx = NULL; }
    int att = ok ? zvv_attn(v, x, H, W) : 0;
    if (att < 0) ok = 0;
    if (ok && att == 0) {
        size_t mid = HW * v->ch[0];
        float *host = ok ? fmalloc(mid) : NULL;
        float *t1 = ok ? fmalloc(mid) : NULL, *t2 = ok ? fmalloc(mid) : NULL, *t3 = ok ? fmalloc(mid) : NULL, *t4 = ok ? fmalloc(mid) : NULL;
        ok = ok && vkc_submit(1) && vkc_read(x, 0, host, mid * sizeof(float));
        if (ok) {
            vattn_fwd(v, &v->att, host, H, W, t1, t2, t3, t4);
            ok = vkc_begin() && vkc_write(x, 0, host, mid * sizeof(float));
        }
        free(host); free(t1); free(t2); free(t3); free(t4);
    }
    ok = ok && (nx = zvv_resnet(v, &v->mid[1], x, H, W));
    if (ok) { vkc_free(x); x = nx; nx = NULL; }
    for (int bl = 0; ok && bl < 4; bl++) {
        VkcBuf *cur = x;
        for (int r = 0; ok && r < 3; r++) {
            ok = (nx = zvv_resnet(v, &v->up[bl][r], cur, H, W)) != NULL;
            if (ok) { if (cur != x) vkc_free(cur); cur = nx; nx = NULL; }
        }
        if (ok && bl < 3) {                 /* the nearest 2x and a 3x3 convolution, the upsample folded into the taps */
            VkcBuf *y = zvv_map(HW * 4 * v->ch[bl]);
            ok = y && zvv_conv3(&v->upc[bl], cur, H, W, 1, y);
            if (cur != x) vkc_free(cur);
            vkc_free(x);
            x = y;
            H *= 2; W *= 2; HW = (size_t)H * W;
        } else if (ok) {
            if (cur != x) vkc_free(x);
            x = cur;
        } else {
            if (cur != x) vkc_free(cur);
        }
    }
    VkcBuf *pre = NULL, *o = NULL, *od = NULL;
    ok = ok && (pre = zvv_map(HW * v->ch[3])) && (o = zvv_map(HW * 3)) && (od = vkc_buf(HW * 3 * sizeof(float), VKC_DOWN)) &&
         zvv_gn(v, x, pre, (int)HW, v->ch[3], &v->nout, 1) && zvv_conv3(&v->out, pre, H, W, 0, o) &&
         vkc_copy(od, 0, o, 0, HW * 3) && vkc_submit(1);
    if (ok) {
        const float *oth = (const float *)vkc_ptr(od);
        if (rgb_f)
            for (int c = 0; c < 3; c++) for (size_t p = 0; p < HW; p++) rgb_f[c * HW + p] = oth[p * 3 + c];
        if (rgba)
            for (size_t p = 0; p < HW; p++) {
                for (int c = 0; c < 3; c++) {
                    float t = (oth[p * 3 + c] + 1.f) * 127.5f;
                    t = t < 0 ? 0 : t > 255 ? 255 : t;
                    rgba[p * 4 + c] = (uint8_t)(t + 0.5f);
                }
                rgba[p * 4 + 3] = 255;
            }
    }
    vkc_free(pre); vkc_free(o); vkc_free(od); vkc_free(x);
    if (!ok) {
        if (vkc_lost()) zvv_off("the device was lost");
        else zvv_off("a step of the decode failed (the device's memory, or a shape its ops do not take)");
        return -1;
    }
    g_zvv.decodes++;
    return 0;
}
