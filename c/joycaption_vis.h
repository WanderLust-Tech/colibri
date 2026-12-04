/* joycaption_vis.h -- the SigLIP tower and the projector on the Vulkan device (vk_chain.h), a picture at a time.
 * Included by joycaption.c in a COLI_VULKAN build after joycaption_chain.h, whose plan and tensor helpers it uses; vision_encode
 * calls jct_encode first and runs its own CPU code when this declines.
 *
 * The CPU's tower takes a second a picture (26 layers of 729 tokens, f32). Here the whole picture is one chain, the way the
 * decision engines' encoders run (chain_enc.comp, vkc_enc_*): the patches go up as the rows of the patch convolution's matrix, then
 * for each layer a LayerNorm with its weight and bias (vkc_enc_norm), q, k and v (the matmuls and vkc_enc_bias), the full attention
 * of every row over every row (vkc_enc_attn mode 5 with the range [0, P - 1]; 16 heads of 72, the shader takes up to 128), the
 * output projection and the residual, the second LayerNorm, the MLP (fc1, bias and GELU(tanh) in one vkc_enc_bias, fc2) and the
 * residual; then the projector (a matmul, bias and exact GELU, a matmul, bias). Only the patches go up and the projected rows come
 * down. f32 weights as on the CPU, so the rows differ from the CPU's by the order of the sums only.
 *
 * Declines (the CPU's tower runs): the chain off or failed, a matrix that did not reach the device, no room for a buffer. */

typedef struct {
    int ok, failed;
    ColiVkTensor **t;                   /* [vrun][6]: q k v o fc1 fc2 */
    ColiVkTensor *patch, *p1, *p2;
    VkcBuf *prm, *pos, *rg;
    VkcBuf *xu, *x, *h, *qkv, *ctx, *f, *t1, *out, *outd, *trd;
    size_t per, g0;                     /* floats of one layer's vectors in prm; where the patch and projector biases start */
    unsigned long long pics;
    double wait_s;
} JcVis;
static JcVis g_jv;

static void jct_off(const char *why){
    if (!g_jv.failed) fprintf(stderr, "[VK] joycaption tower: %s; the tower runs on the CPU\n", why);
    g_jv.failed = 1;
}

static int jct_setup(Model *m){
    if (g_jv.ok) return 1;
    const Cfg *c = &m->c; const int vD = c->vD, vI = c->vI, P = c->vP, nl = c->vrun, Dt = c->D;
    g_jv.t = (ColiVkTensor **)calloc((size_t)(nl ? nl : 1) * 6, sizeof(ColiVkTensor *));
    g_jv.per = (size_t)9 * vD + vI;
    g_jv.g0 = (size_t)nl * g_jv.per;
    const size_t total = g_jv.g0 + vD + 2 * (size_t)Dt;
    float *arena = (float *)calloc(total, sizeof(float));
    if (!g_jv.t || !arena) { free(arena); jct_off("out of memory"); return 0; }
    for (int l = 0; l < nl; l++) {
        VLayer *y = &m->VL[l];
        Lin *mats[6] = { &y->q, &y->k, &y->v, &y->o, &y->fc1, &y->fc2 };
        for (int i = 0; i < 6; i++) {
            g_jv.t[(size_t)l * 6 + i] = jcc_tensor(mats[i]);
            if (!g_jv.t[(size_t)l * 6 + i]) { free(arena); jct_off("a matrix did not reach the device"); return 0; }
        }
        float *a = arena + (size_t)l * g_jv.per;
        memcpy(a, y->l1w, (size_t)vD * 4); memcpy(a + vD, y->l1b, (size_t)vD * 4);
        memcpy(a + 2 * (size_t)vD, y->l2w, (size_t)vD * 4); memcpy(a + 3 * (size_t)vD, y->l2b, (size_t)vD * 4);
        memcpy(a + 4 * (size_t)vD, y->q.bias, (size_t)vD * 4); memcpy(a + 5 * (size_t)vD, y->k.bias, (size_t)vD * 4);
        memcpy(a + 6 * (size_t)vD, y->v.bias, (size_t)vD * 4); memcpy(a + 7 * (size_t)vD, y->o.bias, (size_t)vD * 4);
        memcpy(a + 8 * (size_t)vD, y->fc1.bias, (size_t)vI * 4); memcpy(a + 8 * (size_t)vD + vI, y->fc2.bias, (size_t)vD * 4);
    }
    memcpy(arena + g_jv.g0, m->patch.bias, (size_t)vD * 4);
    if (c->proj_bias) {
        memcpy(arena + g_jv.g0 + vD, m->p1.bias, (size_t)Dt * 4);
        memcpy(arena + g_jv.g0 + vD + Dt, m->p2.bias, (size_t)Dt * 4);
    }
    g_jv.patch = jcc_tensor(&m->patch); g_jv.p1 = jcc_tensor(&m->p1); g_jv.p2 = jcc_tensor(&m->p2);
    if (!g_jv.patch || !g_jv.p1 || !g_jv.p2) { free(arena); jct_off("a matrix did not reach the device"); return 0; }
    g_jv.prm = vkc_buf(total * 4, VKC_DEV);
    g_jv.pos = vkc_buf((size_t)P * vD * 4, VKC_DEV);
    g_jv.rg = vkc_buf((size_t)P * 8, VKC_UP);
    int ok = g_jv.prm && g_jv.pos && g_jv.rg && vkc_enc_ready() && vkc_begin() && vkc_write(g_jv.prm, 0, arena, total * 4) &&
             vkc_write(g_jv.pos, 0, m->pos, (size_t)P * vD * 4) && vkc_submit(1);
    free(arena);
    if (ok) { int32_t *r = (int32_t *)vkc_ptr(g_jv.rg); for (int i = 0; i < P; i++) { r[2 * i] = 0; r[2 * i + 1] = P - 1; } }
    const int kp = 3 * c->vpatch * c->vpatch;
    ok = ok && (g_jv.xu = vkc_buf((size_t)P * kp * 4, VKC_UP)) && (g_jv.x = vkc_buf((size_t)P * vD * 4, VKC_DEV)) &&
         (g_jv.h = vkc_buf((size_t)P * vD * 4, VKC_DEV)) && (g_jv.qkv = vkc_buf((size_t)3 * P * vD * 4, VKC_DEV)) &&
         (g_jv.ctx = vkc_buf((size_t)P * vD * 4, VKC_DEV)) && (g_jv.f = vkc_buf((size_t)P * vI * 4, VKC_DEV)) &&
         (g_jv.t1 = vkc_buf((size_t)P * Dt * 4, VKC_DEV)) && (g_jv.out = vkc_buf((size_t)P * Dt * 4, VKC_DEV)) &&
         (g_jv.outd = vkc_buf((size_t)P * Dt * 4, VKC_DOWN)) && (g_jv.trd = vkc_buf((size_t)3 * P * vD * 4, VKC_DOWN));
    if (!ok) { jct_off("the device refused the tower's buffers"); return 0; }
    g_jv.ok = 1;
    fprintf(stderr, "[VK] joycaption tower: %d layers and the projector on the device\n", nl);
    return 1;
}

/* patches[P][3 * patch * patch] (the patch convolution's rows) -> the language model's input rows [n_img][D] (malloc), or NULL when
 * the CPU must run the tower. trace as vision_encode's. */
static float *jct_encode(Model *m, const float *patches, float **trace){
    if (g_jv.failed || !jcc_plan(m) || g_jc.failed) return NULL;
    if (!jct_setup(m)) return NULL;
    if (vkc_lost()) { jct_off("the device was lost"); return NULL; }
    const Cfg *c = &m->c; const int P = c->vP, vD = c->vD, vI = c->vI, Dt = c->D, nl = c->vrun, H = c->vnh, hd = vD / c->vnh;
    const int first = c->drop_first ? 1 : 0, n = P - first, kp = 3 * c->vpatch * c->vpatch;
    const size_t KO = (size_t)P * vD, VO = 2 * KO;
    const float scale = 1.f / sqrtf((float)hd);
    double t0 = now_s();
    memcpy(vkc_ptr(g_jv.xu), patches, (size_t)P * kp * 4);
    VkcEw add = {VKC_EW_ADD, P * vD, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    int ok = vkc_begin() && vkc_matmul(g_jv.patch, g_jv.xu, 0, g_jv.x, 0, P);
    {   VkcEncBias b = {1, P * vD, vD, 0, vD, (int)g_jv.g0, 0};
        ok = ok && vkc_enc_bias(g_jv.x, g_jv.prm, &b) && vkc_ew(g_jv.x, g_jv.x, g_jv.pos, NULL, NULL, &add); }
    if (ok && trace && trace[0]) ok = vkc_copy(g_jv.trd, 0, g_jv.x, 0, (size_t)P * vD);
    for (int l = 0; l < nl && ok; l++) {
        ColiVkTensor **t = g_jv.t + (size_t)l * 6;
        const int wb = (int)(l * g_jv.per);
        VkcEncNorm n1 = {0, P, vD, 0, vD, 0, 0, 0, vD, wb, wb + vD, 0, c->veps}, n2 = n1;
        n2.w_off = wb + 2 * vD; n2.bias_off = wb + 3 * vD;
        VkcEncBias bq = {1, P * vD, vD, 0, vD, wb + 4 * vD, 0}, bk = bq, bv = bq, bo = bq, f2 = bq;
        bk.y_off = (int)KO; bk.b_off = wb + 5 * vD; bv.y_off = (int)VO; bv.b_off = wb + 6 * vD; bo.b_off = wb + 7 * vD;
        VkcEncBias f1 = {1, P * vI, vI, 0, vI, wb + 8 * vD, VKC_ENC_ACT_GELU_TANH};
        f2.b_off = wb + 8 * vD + vI;
        VkcEncAttn at = {5, P, H, hd, 0, (int)KO, (int)VO, vD, 0, vD, 0, 0, 0, 0, 0, scale, 0};
        ok = vkc_enc_norm(g_jv.x, NULL, g_jv.prm, g_jv.h, &n1) &&
             vkc_matmul(t[0], g_jv.h, 0, g_jv.qkv, 0, P) && vkc_enc_bias(g_jv.qkv, g_jv.prm, &bq) &&
             vkc_matmul(t[1], g_jv.h, 0, g_jv.qkv, KO, P) && vkc_enc_bias(g_jv.qkv, g_jv.prm, &bk) &&
             vkc_matmul(t[2], g_jv.h, 0, g_jv.qkv, VO, P) && vkc_enc_bias(g_jv.qkv, g_jv.prm, &bv) &&
             vkc_enc_attn(g_jv.qkv, NULL, NULL, g_jv.ctx, g_jv.rg, NULL, NULL, &at) &&
             vkc_matmul(t[3], g_jv.ctx, 0, g_jv.h, 0, P) && vkc_enc_bias(g_jv.h, g_jv.prm, &bo) && vkc_ew(g_jv.x, g_jv.x, g_jv.h, NULL, NULL, &add) &&
             vkc_enc_norm(g_jv.x, NULL, g_jv.prm, g_jv.h, &n2) &&
             vkc_matmul(t[4], g_jv.h, 0, g_jv.f, 0, P) && vkc_enc_bias(g_jv.f, g_jv.prm, &f1) &&
             vkc_matmul(t[5], g_jv.f, 0, g_jv.h, 0, P) && vkc_enc_bias(g_jv.h, g_jv.prm, &f2) && vkc_ew(g_jv.x, g_jv.x, g_jv.h, NULL, NULL, &add);
        if (ok && l == 0 && trace && trace[1]) ok = vkc_copy(g_jv.trd, KO, g_jv.x, 0, (size_t)P * vD);
        if (ok) ok = vkc_submit(0) && vkc_begin();
    }
    if (ok && trace && trace[2]) ok = vkc_copy(g_jv.trd, VO, g_jv.x, 0, (size_t)P * vD);
    if (ok) {
        VkcEncBias b1 = {1, n * Dt, Dt, 0, Dt, c->proj_bias ? (int)(g_jv.g0 + vD) : -1, VKC_ENC_ACT_GELU};
        VkcEncBias b2 = {1, n * Dt, Dt, 0, Dt, c->proj_bias ? (int)(g_jv.g0 + vD + Dt) : -1, 0};
        ok = vkc_matmul(g_jv.p1, g_jv.x, (size_t)first * vD, g_jv.t1, 0, n) && vkc_enc_bias(g_jv.t1, g_jv.prm, &b1) &&
             vkc_matmul(g_jv.p2, g_jv.t1, 0, g_jv.out, 0, n) && vkc_enc_bias(g_jv.out, g_jv.prm, &b2) &&
             vkc_copy(g_jv.outd, 0, g_jv.out, 0, (size_t)n * Dt);
    }
    ok = ok && vkc_submit(1);
    if (!ok) { jct_off(vkc_lost() ? "the device was lost" : "a step failed (the device's memory, or a shape its ops do not take)"); return NULL; }
    if (trace) {
        const float *td = (const float *)vkc_ptr(g_jv.trd);
        if (trace[0]) memcpy(trace[0], td, (size_t)P * vD * 4);
        if (trace[1]) memcpy(trace[1], td + KO, (size_t)P * vD * 4);
        if (trace[2]) memcpy(trace[2], td + VO, (size_t)P * vD * 4);
        if (trace[3]) memcpy(trace[3], vkc_ptr(g_jv.outd), (size_t)n * Dt * 4);
    }
    float *out = fmalloc((size_t)n * Dt);
    memcpy(out, vkc_ptr(g_jv.outd), (size_t)n * Dt * 4);
    g_jv.pics++;
    g_jv.wait_s += now_s() - t0;
    return out;
}

static void jct_report(void){
    if (!g_jv.ok || !g_jv.pics) return;
    fprintf(stderr, "[VK] joycaption tower: %llu pictures on the device (%.2f s)\n", g_jv.pics, g_jv.wait_s);
}
