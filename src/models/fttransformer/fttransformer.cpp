#include "fttransformer.h"
#include "gguf.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <vector>

// ─── Helpers ──────────────────────────────────────────────────────────────────

static struct ggml_tensor * ln(struct ggml_context * ctx,
                                struct ggml_tensor * x,
                                struct ggml_tensor * w,
                                struct ggml_tensor * b) {
    x = ggml_norm(ctx, x, 1e-5f);
    x = ggml_mul(ctx, x, w);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

static struct ggml_tensor * fc(struct ggml_context * ctx,
                                struct ggml_tensor * x,
                                struct ggml_tensor * w,
                                struct ggml_tensor * b) {
    x = ggml_mul_mat(ctx, w, x);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

// Multi-head attention for FT-Transformer.
// q: [d_token, n_q]   kv: [d_token, n_kv]
static struct ggml_tensor * ftt_mha(struct ggml_context * ctx,
                                     const ftt_layer & L,
                                     struct ggml_tensor * q_in,
                                     struct ggml_tensor * kv_in,
                                     int n_heads, int d_token) {
    int n_q  = (int)q_in->ne[1];
    int n_kv = (int)kv_in->ne[1];
    int d_h  = d_token / n_heads;

    struct ggml_tensor * q = fc(ctx, q_in,  L.q_w, L.q_b);
    struct ggml_tensor * k = fc(ctx, kv_in, L.k_w, L.k_b);
    struct ggml_tensor * v = fc(ctx, kv_in, L.v_w, L.v_b);

    // Reshape to [d_h, n_heads, seq]
    q = ggml_reshape_3d(ctx, q, d_h, n_heads, n_q);
    k = ggml_reshape_3d(ctx, k, d_h, n_heads, n_kv);
    v = ggml_reshape_3d(ctx, v, d_h, n_heads, n_kv);

    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [d_h, n_q,  n_heads]
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));  // [d_h, n_kv, n_heads]
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [n_kv, d_h, n_heads]

    struct ggml_tensor * scores = ggml_mul_mat(ctx, k, q);  // [n_kv, n_q, n_heads]
    scores = ggml_scale(ctx, scores, 1.0f / std::sqrt((float)d_h));
    scores = ggml_soft_max(ctx, scores);

    struct ggml_tensor * out = ggml_mul_mat(ctx, v, scores); // [d_h, n_q, n_heads]
    out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
    out = ggml_reshape_2d(ctx, out, d_token, n_q);
    return fc(ctx, out, L.o_w, L.o_b);
}

// ─── FT-Transformer forward ───────────────────────────────────────────────────

float * ftt_predict(const ftt_model & m,
                     const float * X_num, const float * X_cat,
                     int n_rows, int n_threads) {
    const auto & hp = m.hparams;
    const int D  = hp.d_token;
    const int NH = hp.n_heads;
    const int NF = hp.n_num_features + hp.n_cat_features;
    const int seq_len = NF + 1;  // features + CLS

    const size_t mem = 256ULL * 1024 * 1024 + (size_t)n_rows * seq_len * D * 4 * 10;
    struct ggml_init_params ip = { mem, nullptr, false };
    struct ggml_context * ctx  = ggml_init(ip);

    // ── Feature tokenization ──────────────────────────────────────────────────
    // Numeric: token_i = x_i * W_num[i] + b_num[i]
    // W_num: [n_num, D], b_num: [n_num, D]
    // Build [D, n_num, n_rows] and then reorganize

    // Process row by row (simple but correct)
    // tokens: [D, seq_len, n_rows]
    struct ggml_tensor * tokens = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, seq_len, n_rows);

    // Fill via CPU (no ggml graph needed for tokenization — it's just gather + scale)
    float * tok_data = (float *)tokens->data;
    const float * num_w = m.num_weight ? (float *)m.num_weight->data : nullptr;
    const float * num_b = m.num_bias   ? (float *)m.num_bias->data   : nullptr;

    for (int row = 0; row < n_rows; row++) {
        float * row_ptr = tok_data + (int64_t)row * seq_len * D;

        // CLS token at position 0
        if (m.cls_token) {
            memcpy(row_ptr, (float *)m.cls_token->data, D * sizeof(float));
        } else {
            memset(row_ptr, 0, D * sizeof(float));
        }
        row_ptr += D;

        // Numeric features
        for (int f = 0; f < hp.n_num_features; f++) {
            float x = X_num ? X_num[(int64_t)row * hp.n_num_features + f] : 0.0f;
            const float * w = num_w + (int64_t)f * D;
            const float * b = num_b ? num_b + (int64_t)f * D : nullptr;
            for (int d = 0; d < D; d++) {
                row_ptr[d] = x * w[d] + (b ? b[d] : 0.0f);
            }
            row_ptr += D;
        }

        // Categorical features
        for (int f = 0; f < hp.n_cat_features; f++) {
            int idx = X_cat ? (int)X_cat[(int64_t)row * hp.n_cat_features + f] : 0;
            const float * emb = (float *)m.cat_embeds[f]->data + (int64_t)idx * D;
            memcpy(row_ptr, emb, D * sizeof(float));
            row_ptr += D;
        }
    }

    // Reshape to [D, seq_len * n_rows] for batch transformer
    struct ggml_tensor * h = ggml_reshape_2d(ctx, tokens, D, seq_len * n_rows);

    // ── Transformer layers ────────────────────────────────────────────────────
    // Process all rows simultaneously; each row is an independent context
    // We process all seq_len positions across all rows as one big 2D matrix
    // then reshape back — this works because attention is within-row only.

    // For simplicity: process each row separately
    // (a batched implementation would reshape to [D, seq_len, n_rows] and batch)

    std::vector<float> all_cls(n_rows * D);

    for (int row = 0; row < n_rows; row++) {
        // h_row: [D, seq_len]
        struct ggml_tensor * h_row = ggml_view_2d(ctx, tokens, D, seq_len,
                                                   tokens->nb[1],
                                                   (int64_t)row * seq_len * tokens->nb[1]);

        // Standard transformer (full attention within the seq_len tokens)
        struct ggml_tensor * x = h_row;
        for (const auto & L : m.layers) {
            struct ggml_tensor * res = x;
            struct ggml_tensor * xn  = ln(ctx, x, L.ln1_w, L.ln1_b);
            if (hp.last_layer_query_only && (&L == &m.layers.back())) {
                // Last-layer: only compute CLS query output
                struct ggml_tensor * cls_q = ggml_view_2d(ctx, xn, D, 1, xn->nb[1], 0);
                struct ggml_tensor * attn  = ftt_mha(ctx, L, cls_q, xn, NH, D);
                // residual only on CLS
                struct ggml_tensor * cls_res = ggml_view_2d(ctx, res, D, 1, res->nb[1], 0);
                x = ggml_add(ctx, attn, cls_res);
            } else {
                x = ggml_add(ctx, ftt_mha(ctx, L, xn, xn, NH, D), res);
                res = x;
                xn  = ln(ctx, x, L.ln2_w, L.ln2_b);
                struct ggml_tensor * ffn = fc(ctx, xn, L.ffn1_w, L.ffn1_b);
                ffn = ggml_gelu(ctx, ffn);
                ffn = fc(ctx, ffn, L.ffn2_w, L.ffn2_b);
                x = ggml_add(ctx, ffn, res);
            }
        }

        // CLS output: position 0
        struct ggml_tensor * cls_out = ggml_view_2d(ctx, x, D, 1, x->nb[1], 0);
        cls_out = ggml_cont(ctx, cls_out);
        cls_out = ln(ctx, cls_out, m.head_ln_w, m.head_ln_b);

        struct ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, cls_out);
        ggml_graph_compute_with_ctx(ctx, g, n_threads);

        memcpy(all_cls.data() + (int64_t)row * D, (float *)cls_out->data, D * sizeof(float));
    }

    // ── Head ─────────────────────────────────────────────────────────────────
    // head_w: [n_classes, d_token]
    const float * hw = (const float *)m.head_w->data;
    const float * hb = m.head_b ? (const float *)m.head_b->data : nullptr;
    int n_out = hp.n_classes;

    float * out = new float[(int64_t)n_rows * n_out]();
    for (int row = 0; row < n_rows; row++) {
        const float * cls = all_cls.data() + (int64_t)row * D;
        float       * o   = out            + (int64_t)row * n_out;
        for (int c = 0; c < n_out; c++) {
            float val = hb ? hb[c] : 0.0f;
            const float * wc = hw + (int64_t)c * D;
            for (int d = 0; d < D; d++) val += cls[d] * wc[d];
            o[c] = val;
        }
        // Softmax for classification
        if (n_out > 1) {
            float mx = *std::max_element(o, o + n_out);
            float sum = 0.0f;
            for (int c = 0; c < n_out; c++) { o[c] = std::exp(o[c] - mx); sum += o[c]; }
            for (int c = 0; c < n_out; c++) o[c] /= sum;
        }
    }

    ggml_free(ctx);
    return out;
}

// ─── Model loading ────────────────────────────────────────────────────────────

bool ftt_model_load(const char * path, ftt_model & m, int n_gpu_layers) {
    struct gguf_init_params p = { true, &m.ctx_weights };
    struct gguf_context * gguf = gguf_init_from_file(path, p);
    if (!gguf) { fprintf(stderr, "[tabular.cpp] cannot open: %s\n", path); return false; }

    auto & hp = m.hparams;
    auto gi = [&](const char * k, int32_t def) {
        int i = gguf_find_key(gguf, k); return i >= 0 ? gguf_get_val_i32(gguf, i) : def; };
    auto gb = [&](const char * k, bool def) {
        int i = gguf_find_key(gguf, k); return i >= 0 ? gguf_get_val_bool(gguf, i) : def; };

    hp.n_num_features       = gi("tb.n_num_features",  0);
    hp.n_cat_features       = gi("tb.n_cat_features",  0);
    hp.d_token              = gi("tb.d_token",         192);
    hp.n_heads              = gi("tb.n_heads",         8);
    hp.n_layers             = gi("tb.n_layers",        3);
    hp.n_classes            = gi("tb.n_classes",       1);
    hp.last_layer_query_only= gb("tb.last_layer_query_only", true);

    m.backend     = ggml_backend_cpu_init();
    m.buf_weights = ggml_backend_alloc_ctx_tensors(m.ctx_weights, m.backend);

    m.num_weight = ggml_get_tensor(m.ctx_weights, "tokenizer.num_tokenizer.weight");
    m.num_bias   = ggml_get_tensor(m.ctx_weights, "tokenizer.num_tokenizer.bias");
    m.cls_token  = ggml_get_tensor(m.ctx_weights, "cls_token");

    // Categorical embeddings
    m.cat_embeds.resize(hp.n_cat_features);
    char buf[256];
    for (int f = 0; f < hp.n_cat_features; f++) {
        snprintf(buf, sizeof(buf), "tokenizer.cat_tokenizer.embeddings.%d.weight", f);
        m.cat_embeds[f] = ggml_get_tensor(m.ctx_weights, buf);
    }

    // Transformer layers
    m.layers.resize(hp.n_layers);
    for (int i = 0; i < hp.n_layers; i++) {
        auto & L = m.layers[i];
        auto g = [&](const char * suf) {
            snprintf(buf, sizeof(buf), "transformer.layers.%d.%s", i, suf);
            return ggml_get_tensor(m.ctx_weights, buf);
        };
        L.ln1_w = g("norm1.weight");   L.ln1_b = g("norm1.bias");
        L.q_w   = g("attention.q_proj.weight"); L.q_b = g("attention.q_proj.bias");
        L.k_w   = g("attention.k_proj.weight"); L.k_b = g("attention.k_proj.bias");
        L.v_w   = g("attention.v_proj.weight"); L.v_b = g("attention.v_proj.bias");
        L.o_w   = g("attention.out_proj.weight");L.o_b= g("attention.out_proj.bias");
        L.ln2_w = g("norm2.weight");   L.ln2_b = g("norm2.bias");
        L.ffn1_w= g("ffn.fc1.weight"); L.ffn1_b= g("ffn.fc1.bias");
        L.ffn2_w= g("ffn.fc2.weight"); L.ffn2_b= g("ffn.fc2.bias");
    }

    m.head_ln_w = ggml_get_tensor(m.ctx_weights, "head.norm.weight");
    m.head_ln_b = ggml_get_tensor(m.ctx_weights, "head.norm.bias");
    m.head_w    = ggml_get_tensor(m.ctx_weights, "head.linear.weight");
    m.head_b    = ggml_get_tensor(m.ctx_weights, "head.linear.bias");

    gguf_free(gguf);
    fprintf(stderr, "[tabular.cpp] FT-Transformer loaded (d=%d, L=%d, num=%d, cat=%d)\n",
            hp.d_token, hp.n_layers, hp.n_num_features, hp.n_cat_features);
    return true;
}

void ftt_model_free(ftt_model & m) {
    if (m.buf_weights) ggml_backend_buffer_free(m.buf_weights);
    if (m.backend)     ggml_backend_free(m.backend);
    if (m.ctx_weights) ggml_free(m.ctx_weights);
}
