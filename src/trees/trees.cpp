#include "trees.h"
#include "gguf.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <cassert>

// ─── Single-tree traversal ────────────────────────────────────────────────────
// Hot path: purely integer comparisons + float compare, no branches on types.

static float traverse(const tree_ensemble & e, int root,
                       const float * x, int n_features) {
    int node = root;
    while (e.feature[node] >= 0) {
        int   feat = e.feature[node];
        float val  = (feat < n_features) ? x[feat] : 0.0f;
        // NaN check: if missing, follow default direction
        bool go_left;
        if (val != val) {  // NaN
            go_left = e.default_left[node];
        } else {
            go_left = val < e.threshold[node];
        }
        node = go_left ? e.left_child[node] : e.right_child[node];
    }
    return e.leaf_value[node];
}

// ─── Objective transforms ──────────────────────────────────────────────────────

static inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void softmax_inplace(float * x, int n) {
    float mx = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

// ─── Batch prediction ─────────────────────────────────────────────────────────

float * tree_ensemble_predict(const tree_ensemble & e,
                               const float * X, int n_rows,
                               bool output_proba) {
    const int K = e.n_classes;
    const int n_out = (e.objective == TREE_OBJ_MULTICLASS) ? K : 1;

    float * out = new float[(int64_t)n_rows * n_out]();

    for (int row = 0; row < n_rows; row++) {
        const float * x  = X + (int64_t)row * e.n_features;
        float       * o  = out + (int64_t)row * n_out;

        if (e.objective == TREE_OBJ_MULTICLASS) {
            // n_trees = n_rounds * K; tree t belongs to class t % K
            for (int t = 0; t < e.n_trees; t++) {
                int cls = t % K;
                o[cls] += traverse(e, e.tree_roots[t], x, e.n_features);
            }
            // Add base score to each class
            for (int c = 0; c < K; c++) o[c] += e.base_score;
            if (output_proba) softmax_inplace(o, K);
        } else {
            // Regression or binary: single accumulator
            float pred = e.base_score;
            for (int t = 0; t < e.n_trees; t++) {
                pred += traverse(e, e.tree_roots[t], x, e.n_features);
            }
            if (output_proba && e.objective == TREE_OBJ_BINARY) {
                o[0] = sigmoid(pred);
            } else {
                o[0] = pred;
            }
        }
    }

    return out;
}

// ─── GGUF loading ─────────────────────────────────────────────────────────────

bool tree_ensemble_load(const char * path, tree_ensemble & e) {
    struct ggml_context * ctx_unused = nullptr;
    struct gguf_init_params p = { true, &ctx_unused };
    struct gguf_context * gguf = gguf_init_from_file(path, p);
    if (!gguf) { fprintf(stderr, "[tabular.cpp] cannot open: %s\n", path); return false; }

    auto gi32 = [&](const char * k, int32_t def) -> int32_t {
        int idx = gguf_find_key(gguf, k);
        return idx >= 0 ? gguf_get_val_i32(gguf, idx) : def;
    };
    auto gf32 = [&](const char * k, float def) -> float {
        int idx = gguf_find_key(gguf, k);
        return idx >= 0 ? gguf_get_val_f32(gguf, idx) : def;
    };
    auto gstr = [&](const char * k) -> std::string {
        int idx = gguf_find_key(gguf, k);
        return idx >= 0 ? std::string(gguf_get_val_str(gguf, idx)) : "";
    };

    e.n_trees      = gi32("tb.n_trees",      0);
    e.n_features   = gi32("tb.n_features",   0);
    e.n_classes    = gi32("tb.n_classes",    1);
    e.n_rounds     = gi32("tb.n_rounds",     e.n_trees);
    e.base_score   = gf32("tb.base_score",   0.5f);
    e.learning_rate= gf32("tb.learning_rate",1.0f);

    std::string obj = gstr("tb.objective");
    if      (obj == "binary")    e.objective = TREE_OBJ_BINARY;
    else if (obj == "multiclass")e.objective = TREE_OBJ_MULTICLASS;
    else if (obj == "ranking")   e.objective = TREE_OBJ_RANKING;
    else                         e.objective = TREE_OBJ_REGRESSION;

    int32_t n_nodes = gi32("tb.n_nodes", 0);

    auto load_i32 = [&](const char * name, std::vector<int32_t> & v, int n) {
        v.resize(n, 0);
        struct ggml_tensor * t = ggml_get_tensor(ctx_unused, name);
        if (t) memcpy(v.data(), t->data, n * sizeof(int32_t));
    };
    auto load_f32 = [&](const char * name, std::vector<float> & v, int n) {
        v.resize(n, 0.0f);
        struct ggml_tensor * t = ggml_get_tensor(ctx_unused, name);
        if (t) memcpy(v.data(), t->data, n * sizeof(float));
    };
    auto load_i8 = [&](const char * name, std::vector<int8_t> & v, int n) {
        v.resize(n, 0);
        struct ggml_tensor * t = ggml_get_tensor(ctx_unused, name);
        if (t) memcpy(v.data(), t->data, n * sizeof(int8_t));
    };

    load_i32("trees.feature",     e.feature,     n_nodes);
    load_f32("trees.threshold",   e.threshold,   n_nodes);
    load_i32("trees.left_child",  e.left_child,  n_nodes);
    load_i32("trees.right_child", e.right_child, n_nodes);
    load_i8 ("trees.default_left",e.default_left,n_nodes);
    load_f32("trees.leaf_value",  e.leaf_value,  n_nodes);
    load_i32("trees.roots",       e.tree_roots,  e.n_trees);

    if (ctx_unused) ggml_free(ctx_unused);
    gguf_free(gguf);

    fprintf(stderr, "[tabular.cpp] loaded %d trees, %d features, obj=%s\n",
            e.n_trees, e.n_features, obj.c_str());
    return true;
}
