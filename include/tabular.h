#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// tabular.cpp — C++ inference for tabular ML models
// Models: XGBoost, LightGBM (tree ensembles), TabPFN (in-context learning),
//         FT-Transformer (feature tokenizer transformer)
// All weights stored in GGUF format.

#define TB_VERSION_MAJOR 0
#define TB_VERSION_MINOR 1

// ─── Model types ─────────────────────────────────────────────────────────────

enum tb_model_type {
    TB_MODEL_UNKNOWN        = 0,
    TB_MODEL_XGBOOST        = 1,   // gradient boosted trees (XGBoost)
    TB_MODEL_LIGHTGBM       = 2,   // gradient boosted trees (LightGBM)
    TB_MODEL_TABPFN         = 3,   // TabPFN in-context learning transformer
    TB_MODEL_FT_TRANSFORMER = 4,   // Feature Tokenizer Transformer
};

// ─── Objectives ───────────────────────────────────────────────────────────────

enum tb_objective {
    TB_OBJ_REGRESSION       = 0,
    TB_OBJ_BINARY           = 1,
    TB_OBJ_MULTICLASS       = 2,
    TB_OBJ_RANKING          = 3,
};

// ─── Context (shared across model types) ─────────────────────────────────────

struct tb_context;

struct tb_params {
    int  n_threads;
    bool use_gpu;
    int  gpu_layers;
    bool missing_nan;   // treat NaN as missing (default: true)
};

struct tb_params tb_default_params(void);

struct tb_context * tb_init(const char * model_path, struct tb_params params);
void tb_free(struct tb_context * ctx);

enum tb_model_type tb_model_type_of(const struct tb_context * ctx);
int tb_n_features   (const struct tb_context * ctx);
int tb_n_classes    (const struct tb_context * ctx);
enum tb_objective tb_objective_of(const struct tb_context * ctx);

// ─── Prediction (tree ensembles + FT-Transformer) ────────────────────────────

// X:       [n_rows, n_features] row-major float32
// Returns: [n_rows, n_out] probabilities or regression values (caller frees)
//   n_out = 1 for regression / binary, n_classes for multiclass
float * tb_predict(struct tb_context * ctx,
                   const float * X, int n_rows,
                   int * n_out_cols);

// Predict single row — convenience wrapper
float * tb_predict_row(struct tb_context * ctx, const float * x, int * n_out);

// ─── In-context prediction (TabPFN) ──────────────────────────────────────────

// X_train: [n_train, n_features]  row-major
// y_train: [n_train]              class labels (int, cast to float)
// X_test:  [n_test,  n_features]  row-major
// Returns: [n_test, n_classes] softmax probabilities (caller frees)
float * tb_predict_pfn(struct tb_context * ctx,
                       const float * X_train, const float * y_train, int n_train,
                       const float * X_test,  int n_test,
                       int n_features, int n_classes);

// ─── CSV I/O helpers ──────────────────────────────────────────────────────────

// Load CSV (no header) → float matrix; caller frees
// n_rows_out, n_cols_out filled on success
float * tb_csv_load(const char * path, int * n_rows_out, int * n_cols_out);

// Load CSV with header; fills col_names (array of strings, caller frees each + array)
float * tb_csv_load_with_header(const char * path,
                                 int * n_rows_out, int * n_cols_out,
                                 char *** col_names_out);

// Save predictions as CSV
bool tb_csv_save_predictions(const char * path,
                              const float * preds, int n_rows, int n_cols);

// ─── Logging ─────────────────────────────────────────────────────────────────

typedef void (*tb_log_callback)(const char * text, void * user_data);
void tb_set_log_callback(tb_log_callback cb, void * user_data);

#ifdef __cplusplus
}
#endif
