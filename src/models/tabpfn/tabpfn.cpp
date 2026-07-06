#include "tabpfn.h"
#include "gguf.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <vector>

// ─── Transformer building blocks ──────────────────────────────────────────────

static struct ggml_tensor * layer_norm(struct ggml_context * ctx,
                                        struct ggml_tensor * x,
                                        struct ggml_tensor * w,
                                        struct ggml_tensor * b) {
    x = ggml_norm(ctx, x, 1e-5f);
    x = ggml_mul(ctx, x, w);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

static struct ggml_tensor * linear(struct ggml_context * ctx,
                                    struct ggml_tensor * x,
                                    struct ggml_tensor * w,
                                    struct ggml_tensor * b) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

// Multi-head self-attention (causal mask NOT applied — TabPFN is non-causal)
// x: [d_model, seq_len]
static struct ggml_tensor * mha(struct ggml_context * ctx,
                                  const tabpfn_attn_layer & L,
                                  struct ggml_tensor * x,
                                  int n_heads, int d_model) {
    int seq_len = (int)x->ne[1];
    int d_head  = d_model / n_heads;

    struct ggml_tensor * q = linear(ctx, x, L.q_w, L.q_b);  // [d_model, seq_len]
    struct ggml_tensor * k = linear(ctx, x, L.k_w, L.k_b);
    struct ggml_tensor * v = linear(ctx, x, L.v_w, L.v_b);

    // Reshape to [d_head, n_heads, seq_len]
    q = ggml_reshape_3d(ctx, q, d_head, n_heads, seq_len);
    k = ggml_reshape_3d(ctx, k, d_head, n_heads, seq_len);
    v = ggml_reshape_3d(ctx, v, d_head, n_heads, seq_len);

    // Permute: [d_head, seq_len, n_heads] for batch matmul
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [seq_len, d_head, n_heads]

    // Attention scores: [seq_len, seq_len, n_heads]
    struct ggml_tensor * scores = ggml_mul_mat(ctx, k, q);
    scores = ggml_scale(ctx, scores, 1.0f / std::sqrt((float)d_head));
    scores = ggml_soft_max(ctx, scores);

    // Weighted values: [d_head, seq_len, n_heads]
    struct ggml_tensor * attn = ggml_mul_mat(ctx, v, scores);

    // Merge heads: [d_model, seq_len]
    attn = ggml_cont(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3));
    attn = ggml_reshape_2d(ctx, attn, d_model, seq_len);

    return linear(ctx, attn, L.o_w, L.o_b);
}

// Full transformer layer (Pre-LN)
static struct ggml_tensor * transformer_layer(struct ggml_context * ctx,
                                               const tabpfn_attn_layer & L,
                                               struct ggml_tensor * x,
                                               int n_heads, int d_model) {
    // Self-attention
    struct ggml_tensor * res = x;
    x = layer_norm(ctx, x, L.ln1_w, L.ln1_b);
    x = mha(ctx, L, x, n_heads, d_model);
    x = ggml_add(ctx, x, res);

    // FFN
    res = x;
    x = layer_norm(ctx, x, L.ln2_w, L.ln2_b);
    x = linear(ctx, x, L.ffn1_w, L.ffn1_b);
    x = ggml_gelu(ctx, x);
    x = linear(ctx, x, L.ffn2_w, L.ffn2_b);
    x = ggml_add(ctx, x, res);

    return x;
}

// ─── Feature normalisation (quantile or z-score) ──────────────────────────────
// Applied per-feature across training set before embedding.
// Simple z-score: (x - mean) / std, computed on the fly from X_train.

static void normalize_features(const float * X_train, int n_train,
                                 const float * X_test,  int n_test,
                                 int n_features,
                                 std::vector<float> & X_train_norm,
                                 std::vector<float> & X_test_norm) {
    std::vector<float> mean(n_features, 0.0f), std_dev(n_features, 1.0f);

    for (int f = 0; f < n_features; f++) {
        float s = 0.0f, s2 = 0.0f;
        for (int i = 0; i < n_train; i++) {
            float v = X_train[i * n_features + f];
            s += v; s2 += v * v;
        }
        mean[f] = s / n_train;
        float var = s2 / n_train - mean[f] * mean[f];
        std_dev[f] = std::sqrt(std::max(var, 1e-8f));
    }

    auto norm = [&](const float * src, float * dst, int n) {
        for (int i = 0; i < n; i++) {
            for (int f = 0; f < n_features; f++) {
                dst[i * n_features + f] =
                    (src[i * n_features + f] - mean[f]) / std_dev[f];
            }
        }
    };

    X_train_norm.resize((int64_t)n_train * n_features);
    X_test_norm .resize((int64_t)n_test  * n_features);
    norm(X_train, X_train_norm.data(), n_train);
    norm(X_test,  X_test_norm.data(),  n_test);
}

// ─── TabPFN forward ──────────────────────────────────────────────────────────

float * tabpfn_predict(const tabpfn_model & m,
                        const float * X_train, const float * y_train, int n_train,
                        const float * X_test,  int n_test,
                        int n_features, int n_classes, int n_threads) {
    const auto & hp = m.hparams;
    const int D  = hp.d_model;
    const int NH = hp.n_heads;

    // Clamp context to max supported
    n_train = std::min(n_train, hp.max_context - n_test);
    n_features = std::min(n_features, hp.max_features);
    n_classes  = std::min(n_classes,  hp.max_classes);

    int seq_len = n_train + n_test;

    // Normalise features
    std::vector<float> Xtr_n, Xte_n;
    normalize_features(X_train, n_train, X_test, n_test, n_features, Xtr_n, Xte_n);

    // Allocate ggml context
    const size_t mem = 512ULL * 1024 * 1024 + (size_t)seq_len * D * 4 * 20;
    struct ggml_init_params ip = { mem, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);

    // ── Build token embeddings ───────────────────────────────────────────────
    // Each position: project n_features values → d_model via feat_embed_w
    // For training samples: also add label embedding
    // For test samples: label embedding = zero (unknown)

    // feat_embed_w: [d_model, max_features]
    // We embed each sample: h = X[i, :n_features] @ feat_embed_w[:n_features, :].T + feat_embed_b

    // Build [n_features, seq_len] input matrix
    struct ggml_tensor * X_seq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_features, seq_len);
    {
        float * ptr = (float *)X_seq->data;
        memcpy(ptr,                    Xtr_n.data(), (int64_t)n_train * n_features * sizeof(float));
        memcpy(ptr + (int64_t)n_train * n_features, Xte_n.data(),  (int64_t)n_test  * n_features * sizeof(float));
    }

    // Feature embedding: [d_model, seq_len]
    // feat_embed_w: [d_model, max_features]; take first n_features cols
    struct ggml_tensor * feat_w_slice = ggml_view_2d(ctx, m.feat_embed_w,
                                                      n_features, D,
                                                      m.feat_embed_w->nb[1], 0);
    struct ggml_tensor * h = ggml_mul_mat(ctx, feat_w_slice, X_seq);
    // h: [d_model, seq_len]
    if (m.feat_embed_b) {
        struct ggml_tensor * b2 = ggml_reshape_2d(ctx, m.feat_embed_b, D, 1);
        h = ggml_add(ctx, h, b2);
    }

    // Label embedding for training samples
    // label_embed_w: [d_model, max_classes]
    // For each training sample i: h[:, i] += label_embed_w[:, y_train[i]]
    // Implement via gather: build [d_model, n_train] matrix from label embeddings
    std::vector<float> label_emb((int64_t)n_train * D, 0.0f);
    {
        const float * lew = (const float *)m.label_embed_w->data;
        int lew_stride = D;  // [max_classes, D] stored row-major → each class is D floats
        for (int i = 0; i < n_train; i++) {
            int cls = std::min((int)y_train[i], n_classes - 1);
            const float * row = lew + cls * lew_stride;
            float * dst = label_emb.data() + (int64_t)i * D;
            memcpy(dst, row, D * sizeof(float));
        }
    }
    // Inject into first n_train columns of h
    struct ggml_tensor * le_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, seq_len);
    {
        float * ptr = (float *)le_t->data;
        memcpy(ptr, label_emb.data(), (int64_t)n_train * D * sizeof(float));
        memset(ptr + (int64_t)n_train * D, 0, (int64_t)n_test * D * sizeof(float));
    }
    h = ggml_add(ctx, h, ggml_cont(ctx, ggml_transpose(ctx, le_t)));

    // ── Transformer layers ────────────────────────────────────────────────────
    for (const auto & layer : m.layers) {
        h = transformer_layer(ctx, layer, h, NH, D);
    }

    // ── Output head (applied only to test positions) ──────────────────────────
    // Slice test positions: [d_model, n_test]
    struct ggml_tensor * h_test = ggml_view_2d(ctx, h, D, n_test,
                                                h->nb[1],
                                                (int64_t)n_train * h->nb[1]);
    h_test = layer_norm(ctx, h_test, m.head_ln_w, m.head_ln_b);
    // head_w: [n_classes, d_model]
    struct ggml_tensor * logits = ggml_mul_mat(ctx, m.head_w, h_test);
    if (m.head_b) logits = ggml_add(ctx, logits, m.head_b);
    // logits: [n_classes, n_test]
    logits = ggml_soft_max(ctx, logits);  // per-sample softmax

    // Compute graph
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, logits);
    ggml_graph_compute_with_ctx(ctx, graph, n_threads);

    // Copy output [n_test, n_classes]  (logits is [n_classes, n_test], transpose)
    float * out = new float[(int64_t)n_test * n_classes];
    const float * src = (const float *)logits->data;
    for (int i = 0; i < n_test; i++) {
        for (int c = 0; c < n_classes; c++) {
            out[i * n_classes + c] = src[c * n_test + i];
        }
    }

    ggml_free(ctx);
    return out;
}

// ─── Model loading ────────────────────────────────────────────────────────────

static struct ggml_tensor * req(struct ggml_context * ctx, const char * name) {
    auto * t = ggml_get_tensor(ctx, name);
    if (!t) fprintf(stderr, "[tabular.cpp] missing tensor: %s\n", name);
    return t;
}
static struct ggml_tensor * opt(struct ggml_context * ctx, const char * name) {
    return ggml_get_tensor(ctx, name);
}

bool tabpfn_model_load(const char * path, tabpfn_model & m, int n_gpu_layers) {
    struct gguf_init_params p = { true, &m.ctx_weights };
    struct gguf_context * gguf = gguf_init_from_file(path, p);
    if (!gguf) { fprintf(stderr, "[tabular.cpp] cannot open: %s\n", path); return false; }

    auto & hp = m.hparams;
    auto gi = [&](const char * k, int32_t def) -> int32_t {
        int idx = gguf_find_key(gguf, k); return idx >= 0 ? gguf_get_val_i32(gguf, idx) : def; };

    hp.d_model      = gi("tb.d_model",      512);
    hp.n_heads      = gi("tb.n_heads",      4);
    hp.n_layers     = gi("tb.n_layers",     12);
    hp.d_ffn        = gi("tb.d_ffn",        1024);
    hp.max_features = gi("tb.max_features", 100);
    hp.max_classes  = gi("tb.max_classes",  10);
    hp.max_context  = gi("tb.max_context",  1024);

    m.backend     = ggml_backend_cpu_init();
    m.buf_weights = ggml_backend_alloc_ctx_tensors(m.ctx_weights, m.backend);

    m.feat_embed_w  = req(m.ctx_weights, "model.encoder.feature_embedding.weight");
    m.feat_embed_b  = opt(m.ctx_weights, "model.encoder.feature_embedding.bias");
    m.label_embed_w = req(m.ctx_weights, "model.encoder.label_embedding.weight");

    char buf[256];
    m.layers.resize(hp.n_layers);
    for (int i = 0; i < hp.n_layers; i++) {
        auto & L = m.layers[i];
        auto g = [&](const char * name) -> struct ggml_tensor * {
            snprintf(buf, sizeof(buf), "model.transformer.layers.%d.%s", i, name);
            return req(m.ctx_weights, buf);
        };
        auto go = [&](const char * name) -> struct ggml_tensor * {
            snprintf(buf, sizeof(buf), "model.transformer.layers.%d.%s", i, name);
            return opt(m.ctx_weights, buf);
        };
        L.q_w = g("self_attn.q_proj.weight"); L.q_b = go("self_attn.q_proj.bias");
        L.k_w = g("self_attn.k_proj.weight"); L.k_b = go("self_attn.k_proj.bias");
        L.v_w = g("self_attn.v_proj.weight"); L.v_b = go("self_attn.v_proj.bias");
        L.o_w = g("self_attn.out_proj.weight");L.o_b = go("self_attn.out_proj.bias");
        L.ln1_w = g("norm1.weight"); L.ln1_b = go("norm1.bias");
        L.ln2_w = g("norm2.weight"); L.ln2_b = go("norm2.bias");
        L.ffn1_w= g("linear1.weight");L.ffn1_b= go("linear1.bias");
        L.ffn2_w= g("linear2.weight");L.ffn2_b= go("linear2.bias");
    }

    m.head_ln_w = req(m.ctx_weights, "model.decoder.norm.weight");
    m.head_ln_b = opt(m.ctx_weights, "model.decoder.norm.bias");
    m.head_w    = req(m.ctx_weights, "model.decoder.head.weight");
    m.head_b    = opt(m.ctx_weights, "model.decoder.head.bias");

    gguf_free(gguf);
    fprintf(stderr, "[tabular.cpp] TabPFN loaded (d=%d, L=%d, max_feat=%d)\n",
            hp.d_model, hp.n_layers, hp.max_features);
    return true;
}

void tabpfn_model_free(tabpfn_model & m) {
    if (m.buf_weights) ggml_backend_buffer_free(m.buf_weights);
    if (m.backend)     ggml_backend_free(m.backend);
    if (m.ctx_weights) ggml_free(m.ctx_weights);
}
