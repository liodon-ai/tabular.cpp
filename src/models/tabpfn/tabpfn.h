#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <vector>

// TabPFN: Prior-data Fitted Networks for tabular classification
// Frank et al. 2023 (Prior Labs). In-context learning — no training required.
// Pass (X_train, y_train) + X_test as context; get predictions in one forward pass.
//
// Architecture: feature tokenizer → transformer encoder → output head
// Context window: up to 1024 training samples, up to 100 features

struct tabpfn_hparams {
    int32_t d_model         = 512;
    int32_t n_heads         = 4;
    int32_t n_layers        = 12;
    int32_t d_ffn           = 1024;
    int32_t max_features    = 100;
    int32_t max_classes     = 10;
    int32_t max_context     = 1024;
    float   attn_dropout    = 0.0f;   // 0 at inference
    float   ffn_dropout     = 0.0f;
};

struct tabpfn_attn_layer {
    struct ggml_tensor * q_w, * q_b;
    struct ggml_tensor * k_w, * k_b;
    struct ggml_tensor * v_w, * v_b;
    struct ggml_tensor * o_w, * o_b;
    struct ggml_tensor * ln1_w, * ln1_b;
    struct ggml_tensor * ln2_w, * ln2_b;
    struct ggml_tensor * ffn1_w, * ffn1_b;
    struct ggml_tensor * ffn2_w, * ffn2_b;
};

struct tabpfn_model {
    tabpfn_hparams hparams;

    // Feature tokenizer: x_i → d_model embedding
    // Each feature gets its own weight + bias
    struct ggml_tensor * feat_embed_w;   // [max_features, d_model]
    struct ggml_tensor * feat_embed_b;   // [d_model]

    // Label embedding: y → d_model (for training samples)
    struct ggml_tensor * label_embed_w;  // [max_classes, d_model]

    // Transformer layers
    std::vector<tabpfn_attn_layer> layers;

    // Output head: [d_model] → [max_classes] logits
    struct ggml_tensor * head_ln_w, * head_ln_b;
    struct ggml_tensor * head_w, * head_b;

    struct ggml_context * ctx_weights = nullptr;
    ggml_backend_t        backend     = nullptr;
    ggml_backend_buffer_t buf_weights = nullptr;
};

bool tabpfn_model_load(const char * path, tabpfn_model & m, int n_gpu_layers);
void tabpfn_model_free(tabpfn_model & m);

// In-context prediction:
// X_train: [n_train, n_features]   y_train: [n_train] (class indices as float)
// X_test:  [n_test,  n_features]
// Returns: [n_test, n_classes] softmax probabilities (caller frees)
float * tabpfn_predict(const tabpfn_model & m,
                        const float * X_train, const float * y_train, int n_train,
                        const float * X_test,  int n_test,
                        int n_features, int n_classes, int n_threads);
