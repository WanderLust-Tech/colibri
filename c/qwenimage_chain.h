/* qwenimage_chain.h -- Qwen-Image's diffusion transformer as a dense chain on the Vulkan
 * device (vk_chain.h). Included once by qwenimage.c in a COLI_VULKAN build, after the CPU
 * DiT it stands in for; COLI_VK_CHAIN decides (coli_vk_chain_decide).
 *
 * A denoising step runs every block on the device, the image rows staying there from
 * img_in to proj_out:
 *   x = img_in(latents)
 *   per block: h = LayerNorm(x) * (1 + scale1); q, k, v of h; an RMSNorm on every head of
 *   q and k; RoPE; the image rows' attention over the prompt's keys and values and their
 *   own; x += tanh(gate1) * o(attention); h = LayerNorm(x) * (1 + scale2);
 *   x += tanh(gate2) * out(silu(gate(h)) * proj(h))
 *   prediction = proj_out(LayerNorm(x) * (1 + outs))
 * The modulation (the timestep's embedding and its two one-row linears) stays on the
 * CPU and goes up as five vectors a step; the prompt's keys and values, which the CPU
 * computes once per prompt (dit_prefix), go up once per prompt. Crossing a step: the
 * latents (in_ch floats a row) up, the prediction down.
 *
 * The rotary pairs: the CPU rotates (2i, 2i+1) in place; the device writes each pair's
 * result into the two halves of the head, (i, i + hd/2) (chain_mla.comp's interleaved
 * style). That permutes q's and k's dimensions alike and leaves every q . k as it was;
 * the prompt's keys go up in that order too, and v is not touched.
 *
 * The device sums in other orders than the CPU (the norms in float trees, the GEMMs by
 * tiles, the softmax online), so a prediction agrees with the CPU's to rounding: the
 * oracle (tests/vulkan_engines.sh, mimo-qwenimage) holds every stage to its tolerance.
 *
 * A device whose free memory does not hold every block (an 8 GB card: the int8 DiT is
 * 7.1 GB) keeps blocks 0..R-1 and uploads the others each step, two at a time: block l
 * goes up while block l-1 runs, into the place block l-2 leaves once its frame is
 * through (qic_plan decides R when the weights load, from the device's free memory less
 * the steps' buffers and COLI_VK_TIER_RESERVE_GB; COLI_VK_QI_RESIDENT=n forces it). The
 * streamed blocks' matrices then stay off the per-matrix path (the prompt's prefix, a
 * step the chain does not take: on the CPU), so nothing asks the device for more than it
 * has, and the VAE decodes on the CPU.
 *
 * The prompt's keys and values (dit_prefix_run: an edit's prefix is the prompt and the reference pictures' rows, 2336 rows at
 * 768x768, 60 blocks) are computed on the device too, by qic_prefix_run: the same block over L rows at t = 0, the keys and values
 * written to the device buffers the steps read (so the first step uploads nothing) and read back to the host's Prefix (the CPU
 * step and the oracle read it). The attention is masked: a row sees the keys up to qlim[row]. The rows of a reference picture all
 * see the same range (up to the end of their picture), so each picture's rows are one flash-attention call; the text rows are
 * causal, one range each, and go through the per-row-range attention (chain_enc.comp) in a single call whose other rows have an
 * empty range. COLI_VK_QI_PREFIX=cpu keeps the prefix on the CPU.
 *
 * Declines (the CPU's path runs, its matrices on the device one by one as before):
 * COLI_VK_CHAIN off, a matrix the device does not take, the device's memory refusing a
 * buffer. A device lost in a step: the step runs again on the CPU, and the CPU runs from
 * there (the latents are the host's). */
#include "vk_chain.h"
#include "vk_kvsplit.h"   /* vkc_dev_avail */

typedef struct {
    int ok, failed;
    int N, L;                    /* image rows and prompt rows the buffers hold */
    unsigned prefix_gen, step_gen;
    VkcBuf *prm;                 /* the q and k norms, [layers][2][hd] */
    VkcBuf *mod;                 /* VKC_UP, a step's [5][D]: 1+scale1, tanh(gate1), 1+scale2, tanh(gate2), 1+outs */
    VkcBuf *cs;                  /* VKC_UP, the image rows' (cos, sin) pairs, [N][hd] */
    VkcBuf *rng;                 /* VKC_UP, int32 [N][2]: every image row sees rows 0 .. L+N-1 */
    VkcBuf *x, *h, *a, *g, *u;   /* [N][D] and [N][mlp] */
    VkcBuf *qkv;                 /* q [N][D], then k and v [L+N][D] each: the prompt's rows first */
    VkcBuf *lat, *pred, *predd;  /* the latents, the prediction and its read-back, [N][in_ch] */
    VkcBuf **pk, **pv;           /* per block, the prompt's keys (permuted) and values, [L][D] */
    unsigned long long steps;
    double wait_ms;
    int resident, streamed;      /* blocks the device keeps (0..resident-1), blocks uploaded each step */
    int coop_attn;               /* the attention on the matrix units, two passes (int8 weights) */
    int flash_attn;              /* the same as flash attention, where the device has the units (int8 weights; the default) */
    int slot[2];                 /* the streamed block in each of the two places (-1: none) */
    unsigned long long ser[2];   /* the frame that last read it */
    unsigned long long stream_bytes;
} QiChain;

static QiChain g_qic;
static int g_qic_on = -1;        /* -1: not decided yet */
static unsigned g_qi_gen;        /* a new prompt prefix or step layout takes the next number */

static ColiVkTensor *qic_tensor(Lin *l) {
    if (l->vk) return (ColiVkTensor *)l->vk;
    if (l->m.ld) return NULL;
    int fmt = l->m.fmt == QI_I8 ? 1 : l->m.fmt == QI_BF16 ? 11 : 10;
    return coli_vk_tensor_ensure((ColiVkTensor **)&l->vk, l->m.w, l->m.fmt == QI_I8 ? l->m.sc : NULL, fmt,
                                 l->m.K, l->m.N, 0) ? (ColiVkTensor *)l->vk : NULL;
}

static void qic_off(const char *why) {
    if (!g_qic.failed) fprintf(stderr, "[VK] qwenimage chain: %s; the matrices run on the device one by one\n", why);
    g_qic.failed = 1;
}

static void qic_block_mats(DitBlock *B, Lin **m) {
    m[0] = &B->q; m[1] = &B->k; m[2] = &B->v; m[3] = &B->o; m[4] = &B->gate; m[5] = &B->proj; m[6] = &B->out;
}
static size_t qic_block_bytes(DitBlock *B) {
    Lin *m[7]; qic_block_mats(B, m);
    size_t b = 0;
    for (int k = 0; k < 7; k++) {
        int fmt = m[k]->m.fmt == QI_I8 ? 1 : m[k]->m.fmt == QI_BF16 ? 11 : 10;
        b += coli_vk_tensor_payload(fmt, m[k]->m.K, m[k]->m.N, 0) + coli_vk_buffer_alignment();
    }
    return b;
}
/* When the weights load, before anything goes up: whether the chain runs, and how many
 * blocks the device keeps (all, or what its free memory holds after a 1024x1024 step's
 * buffers, a prompt of 256 tokens' keys and values and COLI_VK_TIER_RESERVE_GB). */
static void qic_plan(Dit *d) {
    g_qic_on = vkc_init() && coli_vk_chain_decide("qwenimage", -1, COLI_VK_CHAIN_ON) == COLI_VK_CHAIN_ON;
    int L = d->layers, R = L;
    size_t block = qic_block_bytes(&d->B[0]), avail = 0;
    const char *e = getenv("COLI_VK_QI_RESIDENT");
    if (e && *e) R = atoi(e) < 0 ? 0 : atoi(e) > L ? L : atoi(e);
    else if (coli_vk_dense()) {
        size_t N = 4096, T = N + 256, D = d->dim, M = d->mlp;
        size_t work = 4 * (3 * N * D + 2 * N * M + (N + 2 * T) * D + 2 * (size_t)L * 256 * D) + 2 * block;
        avail = vkc_dev_avail();
        size_t room = avail / 10 * 8, need = vkc_fit_reserve() + work;
        room = room > need ? room - need : 0;
        R = block ? (int)(room / block) : L;
        if (R > L) R = L;
    }
    g_qic.resident = R; g_qic.streamed = L - R; g_qic.slot[0] = g_qic.slot[1] = -1;
    const char *ae = getenv("COLI_VK_QI_ATTN");
    /* int8 weights only (the f16 operands cost less than their own rounding). COLI_VK_QI_ATTN=coop: the two-pass matrix kernel, opt-in:
     * on a Radeon 780M the f32 tiles beat it (a 1024x1024 step's attention 17.9 s against 32.5: RDNA3's f16 MMA is twice its f32 rate, and
     * the two passes cost more than that). Default: flash attention (chain_attn_fa.comp, one pass, 3x the two-pass kernel and 8x the f32 one
     * on an RTX 5090) where the device has the matrix units; COLI_VK_QI_ATTN=f32 keeps the f32 kernel. */
    g_qic.coop_attn = ae && !strcmp(ae, "coop") && d->B[0].q.m.fmt == QI_I8;
    g_qic.flash_attn = !(ae && *ae) && d->B[0].q.m.fmt == QI_I8;
    if (R == L) return;
    for (int l = R; l < L; l++) {   /* the per-matrix path leaves them on the CPU */
        Lin *m[7]; qic_block_mats(&d->B[l], m);
        for (int k = 0; k < 7; k++) m[k]->gpu = 0;
    }
    char why[96];
    if (e && *e) snprintf(why, sizeof why, "COLI_VK_QI_RESIDENT=%s", e);
    else snprintf(why, sizeof why, "%.1f GiB free on the device", avail / 1073741824.0);
    if (g_qic_on)
        fprintf(stderr, "[VK] qwenimage: %d of %d blocks stay on the device (%s); the other %d go up each step, "
                        "the VAE decodes on the CPU\n", R, L, why, L - R);
    else
        fprintf(stderr, "[VK] qwenimage: %d of %d blocks' matrices on the device (%s); the other %d run on the CPU\n",
                R, L, why, L - R);
}

/* A streamed block's matrices up, into the place block l-2 leaves once its frame is
 * through */
static void qic_unstream(Dit *d, int s) {
    if (g_qic.slot[s] < 0) return;
    Lin *m[7]; qic_block_mats(&d->B[g_qic.slot[s]], m);
    for (int k = 0; k < 7; k++) if (m[k]->vk) { coli_vk_tensor_free((ColiVkTensor *)m[k]->vk); m[k]->vk = NULL; }
    g_qic.slot[s] = -1;
}
static int qic_stream(Dit *d, int l) {
    int s = l & 1;
    if (g_qic.slot[s] >= 0) {
        if (!vkc_wait_serial(g_qic.ser[s])) return 0;
        qic_unstream(d, s);
    }
    Lin *m[7]; qic_block_mats(&d->B[l], m);
    g_qic.slot[s] = l;
    for (int k = 0; k < 7; k++) {
        if (!qic_tensor(m[k])) return 0;
        g_qic.stream_bytes += coli_vk_tensor_bytes((ColiVkTensor *)m[k]->vk);
    }
    return 1;
}

/* The weights and the norms, once: the same device copies the per-matrix path uses
 * (the blocks the device keeps; the streamed ones go up each step). */
static int qic_setup(Dit *d) {
    int H = d->hd, Lr = d->layers;
    for (int l = 0; l < g_qic.resident; l++) {
        DitBlock *B = &d->B[l];
        Lin *m[7] = {&B->q, &B->k, &B->v, &B->o, &B->gate, &B->proj, &B->out};
        for (int k = 0; k < 7; k++)
            if (!qic_tensor(m[k])) { qic_off("the device refused a block's matrices"); return 0; }
    }
    if (!qic_tensor(&d->img_in) || !qic_tensor(&d->proj_out)) { qic_off("the device refused img_in or proj_out"); return 0; }
    float *n = malloc((size_t)Lr * 2 * H * sizeof(float));
    if (!n) return 0;
    for (int l = 0; l < Lr; l++) {
        memcpy(n + (size_t)l * 2 * H, d->B[l].nq, (size_t)H * sizeof(float));
        memcpy(n + (size_t)l * 2 * H + H, d->B[l].nk, (size_t)H * sizeof(float));
    }
    g_qic.prm = vkc_buf((size_t)Lr * 2 * H * sizeof(float), VKC_DEV);
    int ok = g_qic.prm && vkc_begin() && vkc_write(g_qic.prm, 0, n, (size_t)Lr * 2 * H * sizeof(float)) && vkc_submit(1);
    free(n);
    g_qic.pk = calloc(Lr, sizeof(VkcBuf *)); g_qic.pv = calloc(Lr, sizeof(VkcBuf *));
    g_qic.mod = vkc_buf(5 * (size_t)d->dim * sizeof(float), VKC_UP);
    if (!ok || !g_qic.pk || !g_qic.pv || !g_qic.mod) { qic_off("the device refused the parameters' buffer"); return 0; }
    g_qic.ok = 1;
    fprintf(stderr, "[VK] qwenimage chain: %d blocks on the device\n", Lr);   /* resident or streamed */
    return 1;
}

/* The buffers for N image rows after L prompt rows (grown, never shrunk). */
static int qic_buffers(Dit *d, int N, int L) {
    size_t D = d->dim, M = d->mlp, C = d->in_ch, n = N, t = (size_t)L + N;
    int ok = vkc_reserve(&g_qic.x, n * D * 4, VKC_DEV) && vkc_reserve(&g_qic.h, n * D * 4, VKC_DEV) &&
             vkc_reserve(&g_qic.a, n * D * 4, VKC_DEV) && vkc_reserve(&g_qic.g, n * M * 4, VKC_DEV) &&
             vkc_reserve(&g_qic.u, n * M * 4, VKC_DEV) && vkc_reserve(&g_qic.qkv, (n + 2 * t) * D * 4, VKC_DEV) &&
             vkc_reserve(&g_qic.lat, n * C * 4, VKC_DEV) && vkc_reserve(&g_qic.pred, n * C * 4, VKC_DEV) &&
             vkc_reserve(&g_qic.predd, n * C * 4, VKC_DOWN) && vkc_reserve(&g_qic.cs, n * d->hd * 4, VKC_UP) &&
             vkc_reserve(&g_qic.rng, n * 2 * 4, VKC_UP);
    if (!ok) { qic_off("the device refused a step's buffers"); return 0; }
    return 1;
}

/* The prompt's keys and values, once per prefix: the keys' heads in the device's order. */
static int qic_prefix(Dit *d, const Prefix *p) {
    int L = p->L, D = d->dim, H = d->heads, hd = d->hd, half = hd / 2;
    float *kp = malloc((size_t)L * D * sizeof(float));
    if (!kp) return 0;
    int ok = vkc_begin();
    for (int l = 0; ok && l < d->layers; l++) {
        ok = vkc_reserve(&g_qic.pk[l], (size_t)L * D * 4, VKC_DEV) && vkc_reserve(&g_qic.pv[l], (size_t)L * D * 4, VKC_DEV);
        for (int r = 0; ok && r < L; r++)
            for (int h = 0; h < H; h++) {
                const float *src = p->K[l] + (size_t)r * D + (size_t)h * hd;
                float *dst = kp + (size_t)r * D + (size_t)h * hd;
                for (int j = 0; j < half; j++) { dst[j] = src[2 * j]; dst[j + half] = src[2 * j + 1]; }
            }
        ok = ok && vkc_write(g_qic.pk[l], 0, kp, (size_t)L * D * 4) && vkc_write(g_qic.pv[l], 0, p->V[l], (size_t)L * D * 4) &&
             vkc_submit(1) && (l + 1 == d->layers || vkc_begin());
    }
    free(kp);
    if (!ok) { qic_off(vkc_lost() ? "the device was lost" : "the device refused the prompt's keys and values"); return 0; }
    g_qic.prefix_gen = p->gen;
    return 1;
}

/* The image rows' attention, in slices of rows that end their submission (the chain's
 * COLI_VK_ATTN_SLICE budget of rows x positions x width): a 1024x1024 step's attention
 * is seconds a block on an integrated GPU, past a driver's job timeout (amdgpu 10 s). */
static int qic_attn(const VkcEncAttn *at, int N, int L) {
    int rr = vkc_attn_full_slice(N, L + N, at->H, at->hd);
    /* on the matrix units with COLI_VK_QI_ATTN=coop and int8 weights (their f16
     * operands cost less than the weights' own rounding), else chain_attn_full where it
     * loads (head dims 32, 64 and 128), else the encoders' attention over row ranges */
    int flash = g_qic.flash_attn && vkc_attn_full_flash_ready(at->hd);
    int coop = !flash && g_qic.coop_attn && vkc_attn_full_coop_ready(at->hd);
    int full = flash || coop || ((at->hd == 32 || at->hd == 64 || at->hd == 128) && vkc_attn_full_ready()), ok = 1;
    for (int r0 = 0; ok && r0 < N; r0 += rr) {
        int n = N - r0 < rr ? N - r0 : rr;
        if (full) {
            VkcAttnFull f = {n, L + N, at->H, at->hd, at->q_off + r0 * at->kv_row, at->kv_row, at->k_off, at->v_off,
                             at->kv_row, at->o_off + r0 * at->o_row, at->o_row, at->scale};
            ok = (flash && vkc_attn_full_flash(g_qic.qkv, g_qic.a, &f)) || (coop && vkc_attn_full_coop(g_qic.qkv, g_qic.a, &f)) ||
                 ((at->hd == 32 || at->hd == 64 || at->hd == 128) && vkc_attn_full(g_qic.qkv, g_qic.a, &f));   /* a decline records nothing */
        } else {
            VkcEncAttn x = *at;
            x.S = n; x.q_off = at->q_off + r0 * at->kv_row; x.o_off = at->o_off + r0 * at->o_row;
            ok = vkc_enc_attn(g_qic.qkv, NULL, NULL, g_qic.a, g_qic.rng, NULL, NULL, &x);
        }
        ok = ok && (r0 + rr >= N || (vkc_submit(0) && vkc_begin()));
    }
    return ok;
}

/* One denoising step on the device: out[N][in_ch]. 0: not taken (the CPU runs it). */
static int qic_forward(Dit *d, const Prefix *p, DitStep *s, const float *lat, float t, float *out) {
    if (g_qic_on <= 0 || g_qic.failed || vkc_lost()) return 0;
    { const char *se = getenv("COLI_VK_QI_STEP"); if (se && !strcmp(se, "cpu")) return 0; }   /* a debug switch: the steps on the CPU, from the host's copy of the prefix */
    if (!g_qic.ok && !qic_setup(d)) return 0;
    int N = s->N, L = p->L, D = d->dim, H = d->heads, hd = d->hd, M = d->mlp, C = d->in_ch;
    if (hd > 128 || D > 4096 || hd % 2) { qic_off("a head or a row its ops do not take"); return 0; }
    if ((N != g_qic.N || L != g_qic.L) && !qic_buffers(d, N, L)) return 0;
    g_qic.N = N; g_qic.L = L;
    if (g_qic.prefix_gen != p->gen && !qic_prefix(d, p)) return 0;
    if (g_qic.step_gen != s->gen) {   /* the image rows' rotations and attention ranges */
        float *cs = vkc_ptr(g_qic.cs); int32_t *rg = vkc_ptr(g_qic.rng);
        for (int r = 0; r < N; r++) {
            for (int j = 0; j < hd / 2; j++) {
                cs[(size_t)r * hd + 2 * j] = s->cs[(size_t)r * (hd / 2) + j];
                cs[(size_t)r * hd + 2 * j + 1] = s->sn[(size_t)r * (hd / 2) + j];
            }
            rg[2 * r] = 0; rg[2 * r + 1] = L + N - 1;
        }
        g_qic.step_gen = s->gen;
    }
    double t0 = g_prof ? now_s() : 0;
    float *mod = fmalloc(4 * (size_t)D), *outs = fmalloc(D), *mv = vkc_ptr(g_qic.mod);
    dit_modulation(d, t, mod, outs);
    for (int i = 0; i < D; i++) {   /* the CPU's own factors: (1 + scale), tanhf(gate) */
        mv[i] = 1.f + mod[i]; mv[D + i] = tanhf(mod[D + i]);
        mv[2 * D + i] = 1.f + mod[2 * D + i]; mv[3 * D + i] = tanhf(mod[3 * D + i]);
        mv[4 * D + i] = 1.f + outs[i];
    }
    free(mod); free(outs);
    size_t KO = (size_t)N * D, VO = KO + (size_t)(L + N) * D;
    VkcEncNorm n1 = {0, N, D, 0, D, 0, 0, 0, D, 0, -1, 0, d->eps}, n2 = n1, no = n1;
    n2.w_off = 2 * D; no.w_off = 4 * D;
    VkcEw g1 = {VKC_EW_GATE_ADD, N * D, D, 1, 0, 0, 0, 0, 0, 0, D, 1.f}, g2 = g1;
    g2.e_off = 3 * D;
    VkcEw sw = {VKC_EW_SWIGLU, N * M, M, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    VkcMlaRow rq = {N * H, H, hd, hd, VKC_ROPE_INTERLEAVED, 0, D, hd, 0, D, hd, 0, hd, 0, 0, 0, 0.f}, rk = rq;
    rk.x_off = rk.y_off = (int)(KO + (size_t)L * D);
    VkcEncAttn at = {5, N, H, hd, 0, (int)KO, (int)VO, D, 0, D, 0, 0, 0, 0, 0, 1.f / sqrtf((float)hd), 0};
    int ok = vkc_begin() && vkc_write(g_qic.lat, 0, lat, (size_t)N * C * 4) &&
             vkc_matmul(qic_tensor(&d->img_in), g_qic.lat, 0, g_qic.x, 0, N);
    for (int l = 0; ok && l < d->layers; l++) {
        DitBlock *B = &d->B[l];
        if (l >= g_qic.resident && !qic_stream(d, l)) { ok = 0; break; }
        VkcNorm nq = {N * H, hd, H, 0, D, hd, 0, D, hd, l * 2 * hd, 0, 0, d->eps, 1.f}, nk = nq;
        nk.x_off = nk.y_off = (int)(KO + (size_t)L * D); nk.w_off = l * 2 * hd + hd;
        ok = vkc_enc_norm(g_qic.x, NULL, g_qic.mod, g_qic.h, &n1) &&
             vkc_matmul(qic_tensor(&B->q), g_qic.h, 0, g_qic.qkv, 0, N) &&
             vkc_matmul(qic_tensor(&B->k), g_qic.h, 0, g_qic.qkv, KO + (size_t)L * D, N) &&
             vkc_matmul(qic_tensor(&B->v), g_qic.h, 0, g_qic.qkv, VO + (size_t)L * D, N) &&
             vkc_norm(g_qic.qkv, g_qic.prm, g_qic.qkv, &nq) && vkc_norm(g_qic.qkv, g_qic.prm, g_qic.qkv, &nk) &&
             vkc_mla_rope(g_qic.qkv, g_qic.cs, g_qic.qkv, &rq) && vkc_mla_rope(g_qic.qkv, g_qic.cs, g_qic.qkv, &rk) &&
             vkc_copy(g_qic.qkv, KO, g_qic.pk[l], 0, (size_t)L * D) && vkc_copy(g_qic.qkv, VO, g_qic.pv[l], 0, (size_t)L * D) &&
             qic_attn(&at, N, L) &&
             vkc_matmul(qic_tensor(&B->o), g_qic.a, 0, g_qic.h, 0, N) &&
             vkc_ew(g_qic.x, g_qic.x, g_qic.h, NULL, g_qic.mod, &g1) &&
             vkc_enc_norm(g_qic.x, NULL, g_qic.mod, g_qic.h, &n2) &&
             vkc_matmul(qic_tensor(&B->gate), g_qic.h, 0, g_qic.g, 0, N) &&
             vkc_matmul(qic_tensor(&B->proj), g_qic.h, 0, g_qic.u, 0, N) &&
             vkc_ew(g_qic.g, g_qic.g, g_qic.u, NULL, NULL, &sw) &&
             vkc_matmul(qic_tensor(&B->out), g_qic.g, 0, g_qic.h, 0, N) &&
             vkc_ew(g_qic.x, g_qic.x, g_qic.h, NULL, g_qic.mod, &g2) &&
             vkc_submit(0);   /* a submission a block: no single one runs for seconds */
        if (ok && l >= g_qic.resident) g_qic.ser[l & 1] = vkc_serial();
        ok = ok && vkc_begin();
    }
    ok = ok && vkc_enc_norm(g_qic.x, NULL, g_qic.mod, g_qic.h, &no) &&
         vkc_matmul(qic_tensor(&d->proj_out), g_qic.h, 0, g_qic.pred, 0, N) &&
         vkc_copy(g_qic.predd, 0, g_qic.pred, 0, (size_t)N * C) && vkc_submit(1);
    if (g_qic.streamed) {   /* every frame is through: the streamed blocks' places are free */
        if (!ok && !vkc_lost()) vkc_finish();
        qic_unstream(d, 0); qic_unstream(d, 1);
    }
    if (!ok) {
        if (!vkc_lost()) { vkc_finish(); coli_vk_mark_lost_dev(0); }
        qic_off("a frame failed (the device was lost); this step runs again on the CPU");
        return 0;
    }
    memcpy(out, vkc_ptr(g_qic.predd), (size_t)N * C * 4);
    g_qic.steps++;
    if (g_prof) g_t_lin += now_s() - t0;   /* the whole step: the device does not split its time */
    return 1;
}

/* ---- the prompt's prefix on the device ------------------------------------------------------------------ */

/* The prefix's own buffers, made for a prefix and freed after it (the keys and values it leaves are the per-block ones, g_qic.pk and pv). */
typedef struct { VkcBuf *x, *h, *a, *g, *u, *qkv, *cs, *rng; } QiPfx;
static QiPfx g_qip;
static void qic_pfx_free(void) {
    VkcBuf **b[8] = {&g_qip.x, &g_qip.h, &g_qip.a, &g_qip.g, &g_qip.u, &g_qip.qkv, &g_qip.cs, &g_qip.rng};
    for (int i = 0; i < 8; i++) if (*b[i]) { vkc_free(*b[i]); *b[i] = NULL; }
}

/* Rows [s, s + n) of the prefix's attention, every row over keys 0 .. T-1 (one range): flash attention, or the matrix-unit or f32
 * kernels the steps would take. 0: no kernel takes it (nothing was recorded). */
static int qic_pattn(const Dit *d, int L, int s, int n, int T) {
    int D = d->dim, H = d->heads, hd = d->hd;
    int flash = g_qic.flash_attn && vkc_attn_full_flash_ready(hd);
    int coop = !flash && g_qic.coop_attn && vkc_attn_full_coop_ready(hd);
    int full = (hd == 32 || hd == 64 || hd == 128) && vkc_attn_full_ready();
    if (!flash && !coop && !full) return 0;
    int rr = vkc_attn_full_slice(n, T, H, hd), ok = 1;
    for (int r0 = 0; ok && r0 < n; r0 += rr) {
        int m = n - r0 < rr ? n - r0 : rr;
        VkcAttnFull f = {m, T, H, hd, (s + r0) * D, D, L * D, 2 * L * D, D, (s + r0) * D, D, 1.f / sqrtf((float)hd)};
        ok = (flash && vkc_attn_full_flash(g_qip.qkv, g_qip.a, &f)) || (coop && vkc_attn_full_coop(g_qip.qkv, g_qip.a, &f)) ||
             (full && vkc_attn_full(g_qip.qkv, g_qip.a, &f));
        ok = ok && (r0 + rr >= n || (vkc_submit(0) && vkc_begin()));
    }
    return ok;
}

/* dit_prefix_run's blocks on the device: x[L][D] the embedded rows (the CPU's), cs/sn their rotations [L][hd/2], qlim each row's count
 * of visible keys (NULL: causal). On success p->K[l], p->V[l] hold every block's keys (the CPU's order) and values, the device holds
 * the same for the steps, and 1 is returned; 0: not taken, p->K and p->V empty (the CPU runs the blocks). */
static int qic_prefix_run(Dit *d, const float *x, int L, const int *qlim, const float *cs, const float *sn, Prefix *p) {
    const char *pe = getenv("COLI_VK_QI_PREFIX");
    if ((pe && !strcmp(pe, "cpu")) || g_qic_on <= 0 || g_qic.failed || g_qic.streamed || vkc_lost()) return 0;
    if (!g_qic.ok && !qic_setup(d)) return 0;
    int D = d->dim, H = d->heads, hd = d->hd, M = d->mlp, half = hd / 2, nl = d->layers;
    if (hd > 128 || D > 4096 || hd % 2 || L < 1) return 0;
    /* the ranges: rows in a run of two or more with the same limit are one flash call over that many keys; every other row is causal
     * (its own range 0 .. limit - 1) and goes through the per-row-range kernel, which leaves the flash rows' ranges empty */
    int *lim = malloc((size_t)L * sizeof(int)), nseg = 0, ncausal = 0;
    int (*seg)[3] = malloc(sizeof(int[3]) * (size_t)L);   /* start, rows, keys */
    if (!lim || !seg) { free(lim); free(seg); return 0; }
    for (int t = 0; t < L; t++) lim[t] = qlim ? qlim[t] : t + 1;
    for (int t = 0, e; t < L; t = e) {
        for (e = t + 1; e < L && lim[e] == lim[t]; e++) ;
        if (e - t >= 2) { seg[nseg][0] = t; seg[nseg][1] = e - t; seg[nseg][2] = lim[t]; nseg++; }
        else ncausal++;
    }
    int ok = (ncausal == 0 || vkc_enc_ready());
    size_t Ld = (size_t)L * D, KO = Ld, VO = 2 * Ld;
    ok = ok && vkc_reserve(&g_qip.x, Ld * 4, VKC_DEV) && vkc_reserve(&g_qip.h, Ld * 4, VKC_DEV) && vkc_reserve(&g_qip.a, Ld * 4, VKC_DEV) &&
         vkc_reserve(&g_qip.g, (size_t)L * M * 4, VKC_DEV) && vkc_reserve(&g_qip.u, (size_t)L * M * 4, VKC_DEV) &&
         vkc_reserve(&g_qip.qkv, 3 * Ld * 4, VKC_DEV) && vkc_reserve(&g_qip.cs, (size_t)L * hd * 4, VKC_UP) &&
         vkc_reserve(&g_qip.rng, (size_t)L * 2 * 4, VKC_UP);
    for (int l = 0; ok && l < nl; l++) ok = vkc_reserve(&g_qic.pk[l], Ld * 4, VKC_DEV) && vkc_reserve(&g_qic.pv[l], Ld * 4, VKC_DEV);
    if (!ok) { qic_pfx_free(); free(lim); free(seg); return 0; }
    {
        float *c = vkc_ptr(g_qip.cs); int32_t *rg = vkc_ptr(g_qip.rng);
        for (int r = 0; r < L; r++) {
            for (int j = 0; j < half; j++) { c[(size_t)r * hd + 2 * j] = cs[(size_t)r * half + j]; c[(size_t)r * hd + 2 * j + 1] = sn[(size_t)r * half + j]; }
            rg[2 * r] = 0; rg[2 * r + 1] = lim[r] - 1;
        }
        for (int i = 0; i < nseg; i++)
            for (int r = seg[i][0]; r < seg[i][0] + seg[i][1]; r++) { rg[2 * r] = 1; rg[2 * r + 1] = 0; }
    }
    float *mod = fmalloc(4 * (size_t)D), *outs = fmalloc(D), *mv = vkc_ptr(g_qic.mod);
    dit_modulation(d, 0.f, mod, outs);
    for (int i = 0; i < D; i++) {
        mv[i] = 1.f + mod[i]; mv[D + i] = tanhf(mod[D + i]);
        mv[2 * D + i] = 1.f + mod[2 * D + i]; mv[3 * D + i] = tanhf(mod[3 * D + i]);
        mv[4 * D + i] = 1.f + outs[i];
    }
    free(mod); free(outs);
    VkcEncNorm n1 = {0, L, D, 0, D, 0, 0, 0, D, 0, -1, 0, d->eps}, n2 = n1;
    n2.w_off = 2 * D;
    VkcEw g1 = {VKC_EW_GATE_ADD, L * D, D, 1, 0, 0, 0, 0, 0, 0, D, 1.f}, g2 = g1;
    g2.e_off = 3 * D;
    VkcEw sw = {VKC_EW_SWIGLU, L * M, M, 1, 0, 0, 0, 0, 0, 0, 0, 1.f};
    VkcMlaRow rq = {L * H, H, hd, hd, VKC_ROPE_INTERLEAVED, 0, D, hd, 0, D, hd, 0, hd, 0, 0, 0, 0.f}, rk = rq;
    rk.x_off = rk.y_off = (int)KO;
    VkcEncAttn at = {5, L, H, hd, 0, (int)KO, (int)VO, D, 0, D, 0, 0, 0, 0, 0, 1.f / sqrtf((float)hd), 0};
    ok = vkc_begin() && vkc_write(g_qip.x, 0, x, Ld * 4);
    for (int l = 0; ok && l < nl; l++) {
        DitBlock *B = &d->B[l];
        VkcNorm nq = {L * H, hd, H, 0, D, hd, 0, D, hd, l * 2 * hd, 0, 0, d->eps, 1.f}, nk = nq;
        nk.x_off = nk.y_off = (int)KO; nk.w_off = l * 2 * hd + hd;
        ok = vkc_enc_norm(g_qip.x, NULL, g_qic.mod, g_qip.h, &n1) &&
             vkc_matmul(qic_tensor(&B->q), g_qip.h, 0, g_qip.qkv, 0, L) &&
             vkc_matmul(qic_tensor(&B->k), g_qip.h, 0, g_qip.qkv, KO, L) &&
             vkc_matmul(qic_tensor(&B->v), g_qip.h, 0, g_qip.qkv, VO, L) &&
             vkc_norm(g_qip.qkv, g_qic.prm, g_qip.qkv, &nq) && vkc_norm(g_qip.qkv, g_qic.prm, g_qip.qkv, &nk) &&
             vkc_mla_rope(g_qip.qkv, g_qip.cs, g_qip.qkv, &rq) && vkc_mla_rope(g_qip.qkv, g_qip.cs, g_qip.qkv, &rk) &&
             vkc_copy(g_qic.pk[l], 0, g_qip.qkv, KO, Ld) && vkc_copy(g_qic.pv[l], 0, g_qip.qkv, VO, Ld);
        if (ok && l + 1 < nl) {   /* the last block's output is never read: only its keys and values are */
            ok = (ncausal == 0 || vkc_enc_attn(g_qip.qkv, NULL, NULL, g_qip.a, g_qip.rng, NULL, NULL, &at));
            for (int i = 0; ok && i < nseg; i++) ok = qic_pattn(d, L, seg[i][0], seg[i][1], seg[i][2]);
            ok = ok &&
                 vkc_matmul(qic_tensor(&B->o), g_qip.a, 0, g_qip.h, 0, L) &&
                 vkc_ew(g_qip.x, g_qip.x, g_qip.h, NULL, g_qic.mod, &g1) &&
                 vkc_enc_norm(g_qip.x, NULL, g_qic.mod, g_qip.h, &n2) &&
                 vkc_matmul(qic_tensor(&B->gate), g_qip.h, 0, g_qip.g, 0, L) &&
                 vkc_matmul(qic_tensor(&B->proj), g_qip.h, 0, g_qip.u, 0, L) &&
                 vkc_ew(g_qip.g, g_qip.g, g_qip.u, NULL, NULL, &sw) &&
                 vkc_matmul(qic_tensor(&B->out), g_qip.g, 0, g_qip.h, 0, L) &&
                 vkc_ew(g_qip.x, g_qip.x, g_qip.h, NULL, g_qic.mod, &g2);
        }
        ok = ok && vkc_submit(l + 1 == nl);   /* a submission a block: no single one runs for seconds */
        ok = ok && (l + 1 == nl || vkc_begin());
    }
    free(lim); free(seg);
    if (!ok) {
        if (!vkc_lost()) { vkc_finish(); coli_vk_mark_lost_dev(0); }
        qic_pfx_free();
        qic_off("a frame of the prompt's prefix failed (the device was lost); the prefix runs again on the CPU");
        return 0;
    }
    /* the keys and values back for the host (the CPU step and the oracle read them): the keys in the CPU's rotary order */
    float *tmp = malloc(Ld * sizeof(float));
    for (int l = 0; ok && tmp && l < nl; l++) {
        p->K[l] = fmalloc(Ld); p->V[l] = fmalloc(Ld);
        ok = vkc_read(g_qic.pk[l], 0, tmp, Ld * 4) && vkc_read(g_qic.pv[l], 0, p->V[l], Ld * 4);
        if (!ok) break;
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < L; r++)
            for (int h = 0; h < H; h++) {
                const float *src = tmp + (size_t)r * D + (size_t)h * hd;
                float *dst = p->K[l] + (size_t)r * D + (size_t)h * hd;
                for (int j = 0; j < half; j++) { dst[2 * j] = src[j]; dst[2 * j + 1] = src[j + half]; }
            }
    }
    free(tmp);
    qic_pfx_free();
    if (!ok || !tmp) {
        for (int l = 0; l < nl; l++) { free(p->K[l]); free(p->V[l]); p->K[l] = p->V[l] = NULL; }
        qic_off("the device failed reading the prompt's keys and values back");
        return 0;
    }
    g_qic.prefix_gen = p->gen;
    return 1;
}

static void qic_report(void) {
    if (!g_qic.ok || !g_qic.steps) return;
    VkcStats st; vkc_stats(&st);
    fprintf(stderr, "[VK] qwenimage chain: %llu steps, %llu frames (%llu ops, %llu matmuls, %llu tiled GEMM), "
                    "%.1f ms waiting for the device, %.1f MiB on the device\n",
            g_qic.steps, st.frames, st.ops, st.matmuls, st.gemms, st.wait_ms, st.dev_bytes / 1048576.0);
    if (g_qic.streamed)
        fprintf(stderr, "[VK] qwenimage chain: %d blocks streamed, %.1f MiB uploaded\n", g_qic.streamed,
                g_qic.stream_bytes / 1048576.0);
    vkc_prof_print();
}
