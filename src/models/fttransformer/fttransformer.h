#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <vector>

// FT-Transformer: Feature Tokenizer + Transformer
// Gorishniy et al. 2021 "Revisiting Deep Learning Models for Tabular Data"
//
// Key idea: each feature (numeric or categorical) is projected to a d-dim token.
// A CLS token is prepended; the transformer reads all feature tokens;
// the CLS output drives the prediction head.

struct ftt_hparams {
    int32_t n_features       = 0;     // filled from model
    int32_t n_num_features   = 0;     // continuous features
    int32_t n_cat_features   = 0;     // categorical features
    int32_t d_token          = 192;
    int32_t n_heads          = 8;
    int32_t n_layers         = 3;
    int32_t d_ffn_factor      = 4;    // d_ffn = d_token * factor
    int32_t n_classes        = 1;     // 1 for regression, K for classification
    bool    last_layer_query_only = true;  // efficient variant
};

struct ftt_layer {
    struct ggml_tensor * ln1_w, * ln1_b;
    struct ggml_tensor * q_w, * q_b;
    struct ggml_tensor * k_w, * k_b;
    struct ggml_tensor * v_w, * v_b;
    struct ggml_tensor * o_w, * o_b;
    struct ggml_tensor * ln2_w, * ln2_b;
    struct ggml_tensor * ffn1_w, * ffn1_b;
    struct ggml_tensor * ffn2_w, * ffn2_b;
};

struct ftt_model {
    ftt_hparams hparams;

    // Feature tokenizer
    // Numeric: x_i * W_num[i] + b_num[i]
    struct ggml_tensor * num_weight;  // [n_num_features, d_token]
    struct ggml_tensor * num_bias;    // [n_num_features, d_token]

    // Categorical: embedding lookup per feature
    std::vector<struct ggml_tensor *> cat_embeds;  // [cat_vocab_sizes[i], d_token]

    // CLS token
    struct ggml_tensor * cls_token;   // [d_token]

    // Transformer layers
    std::vector<ftt_layer> layers;

    // Head
    struct ggml_tensor * head_ln_w, * head_ln_b;
    struct ggml_tensor * head_w,    * head_b;

    struct ggml_context * ctx_weights = nullptr;
    ggml_backend_t        backend     = nullptr;
    ggml_backend_buffer_t buf_weights = nullptr;
};

bool ftt_model_load(const char * path, ftt_model & m, int n_gpu_layers);
void ftt_model_free(ftt_model & m);

// X_num:   [n_rows, n_num_features]  continuous features
// X_cat:   [n_rows, n_cat_features]  categorical (int indices, cast to float)
// Returns: [n_rows, n_out]  where n_out=1 for regression, n_classes for classification
float * ftt_predict(const ftt_model & m,
                     const float * X_num, const float * X_cat,
                     int n_rows, int n_threads);
