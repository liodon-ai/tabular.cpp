#include "../include/tabular.h"
#include "trees/trees.h"
#include "models/tabpfn/tabpfn.h"
#include "models/fttransformer/fttransformer.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <fstream>

// ─── Context ─────────────────────────────────────────────────────────────────

struct tb_context {
    tb_model_type   model_type;
    tb_params       params;

    // Active model (only one is valid, selected by model_type)
    tree_ensemble   trees;
    tabpfn_model    pfn;
    ftt_model       ftt;
};

// ─── Logging ─────────────────────────────────────────────────────────────────

static tb_log_callback g_log_cb   = nullptr;
static void          * g_log_data = nullptr;
void tb_set_log_callback(tb_log_callback cb, void * d) { g_log_cb = cb; g_log_data = d; }

// ─── Model type detection ─────────────────────────────────────────────────────

static tb_model_type detect_type(const char * path) {
    struct gguf_init_params p = { false, nullptr };
    struct gguf_context * gguf = gguf_init_from_file(path, p);
    if (!gguf) return TB_MODEL_UNKNOWN;
    int k = gguf_find_key(gguf, "tb.model_type");
    tb_model_type t = k >= 0 ? (tb_model_type)gguf_get_val_i32(gguf, k) : TB_MODEL_UNKNOWN;
    gguf_free(gguf);
    return t;
}

// ─── Public API ───────────────────────────────────────────────────────────────

struct tb_params tb_default_params(void) {
    return { 4, false, 0, true };
}

struct tb_context * tb_init(const char * model_path, struct tb_params params) {
    auto * ctx = new tb_context();
    ctx->params     = params;
    ctx->model_type = detect_type(model_path);

    bool ok = false;
    switch (ctx->model_type) {
        case TB_MODEL_XGBOOST:
        case TB_MODEL_LIGHTGBM:
            ok = tree_ensemble_load(model_path, ctx->trees);
            break;
        case TB_MODEL_TABPFN:
            ok = tabpfn_model_load(model_path, ctx->pfn, params.gpu_layers);
            break;
        case TB_MODEL_FT_TRANSFORMER:
            ok = ftt_model_load(model_path, ctx->ftt, params.gpu_layers);
            break;
        default:
            fprintf(stderr, "[tabular.cpp] unknown model type in: %s\n", model_path);
    }

    if (!ok) { delete ctx; return nullptr; }
    return ctx;
}

void tb_free(struct tb_context * ctx) {
    if (!ctx) return;
    if (ctx->model_type == TB_MODEL_TABPFN)        tabpfn_model_free(ctx->pfn);
    if (ctx->model_type == TB_MODEL_FT_TRANSFORMER) ftt_model_free(ctx->ftt);
    delete ctx;
}

enum tb_model_type tb_model_type_of(const struct tb_context * ctx) { return ctx ? ctx->model_type : TB_MODEL_UNKNOWN; }
int tb_n_features   (const struct tb_context * ctx) {
    if (!ctx) return 0;
    switch (ctx->model_type) {
        case TB_MODEL_XGBOOST:
        case TB_MODEL_LIGHTGBM:    return ctx->trees.n_features;
        case TB_MODEL_TABPFN:      return ctx->pfn.hparams.max_features;
        case TB_MODEL_FT_TRANSFORMER: return ctx->ftt.hparams.n_num_features + ctx->ftt.hparams.n_cat_features;
        default: return 0;
    }
}
int tb_n_classes(const struct tb_context * ctx) {
    if (!ctx) return 0;
    switch (ctx->model_type) {
        case TB_MODEL_XGBOOST:
        case TB_MODEL_LIGHTGBM:    return ctx->trees.n_classes;
        case TB_MODEL_TABPFN:      return ctx->pfn.hparams.max_classes;
        case TB_MODEL_FT_TRANSFORMER: return ctx->ftt.hparams.n_classes;
        default: return 0;
    }
}
enum tb_objective tb_objective_of(const struct tb_context * ctx) {
    if (!ctx) return TB_OBJ_REGRESSION;
    if (ctx->model_type == TB_MODEL_XGBOOST || ctx->model_type == TB_MODEL_LIGHTGBM)
        return (tb_objective)ctx->trees.objective;
    return ctx->ftt.hparams.n_classes > 1 ? TB_OBJ_MULTICLASS : TB_OBJ_REGRESSION;
}

float * tb_predict(struct tb_context * ctx, const float * X, int n_rows, int * n_out_cols) {
    if (!ctx) return nullptr;
    float * out = nullptr;
    switch (ctx->model_type) {
        case TB_MODEL_XGBOOST:
        case TB_MODEL_LIGHTGBM: {
            int n_out = (ctx->trees.objective == TREE_OBJ_MULTICLASS) ? ctx->trees.n_classes : 1;
            *n_out_cols = n_out;
            out = tree_ensemble_predict(ctx->trees, X, n_rows, true);
            break;
        }
        case TB_MODEL_FT_TRANSFORMER: {
            *n_out_cols = ctx->ftt.hparams.n_classes > 1 ? ctx->ftt.hparams.n_classes : 1;
            out = ftt_predict(ctx->ftt, X, nullptr, n_rows, ctx->params.n_threads);
            break;
        }
        default:
            fprintf(stderr, "[tabular.cpp] tb_predict: use tb_predict_pfn for TabPFN\n");
            *n_out_cols = 0;
    }
    return out;
}

float * tb_predict_row(struct tb_context * ctx, const float * x, int * n_out) {
    return tb_predict(ctx, x, 1, n_out);
}

float * tb_predict_pfn(struct tb_context * ctx,
                        const float * X_train, const float * y_train, int n_train,
                        const float * X_test,  int n_test,
                        int n_features, int n_classes) {
    if (!ctx || ctx->model_type != TB_MODEL_TABPFN) {
        fprintf(stderr, "[tabular.cpp] tb_predict_pfn: requires TabPFN model\n");
        return nullptr;
    }
    return tabpfn_predict(ctx->pfn, X_train, y_train, n_train,
                           X_test, n_test, n_features, n_classes,
                           ctx->params.n_threads);
}

// ─── CSV I/O ─────────────────────────────────────────────────────────────────

float * tb_csv_load(const char * path, int * n_rows_out, int * n_cols_out) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "[tabular.cpp] cannot open CSV: %s\n", path); return nullptr; }

    std::vector<std::vector<float>> rows;
    std::string line;
    int n_cols = 0;

    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<float> row;
        std::stringstream ss(line);
        std::string token;
        while (std::getline(ss, token, ',')) {
            try { row.push_back(std::stof(token)); }
            catch (...) { row.push_back(std::nanf("")); }
        }
        if (n_cols == 0) n_cols = (int)row.size();
        if ((int)row.size() == n_cols) rows.push_back(std::move(row));
    }

    *n_rows_out = (int)rows.size();
    *n_cols_out = n_cols;
    float * out = new float[(int64_t)rows.size() * n_cols];
    for (int i = 0; i < (int)rows.size(); i++)
        memcpy(out + (int64_t)i * n_cols, rows[i].data(), n_cols * sizeof(float));
    return out;
}

float * tb_csv_load_with_header(const char * path,
                                 int * n_rows_out, int * n_cols_out,
                                 char *** col_names_out) {
    std::ifstream f(path);
    if (!f) return nullptr;

    // Parse header line
    std::string header;
    std::getline(f, header);
    std::vector<std::string> cols;
    std::stringstream hs(header);
    std::string tok;
    while (std::getline(hs, tok, ',')) cols.push_back(tok);

    if (col_names_out) {
        *col_names_out = new char *[cols.size()];
        for (int i = 0; i < (int)cols.size(); i++) {
            (*col_names_out)[i] = new char[cols[i].size() + 1];
            memcpy((*col_names_out)[i], cols[i].c_str(), cols[i].size() + 1);
        }
    }

    // Rewind to after header and load body
    // Write rest to temp buffer and parse
    std::vector<std::vector<float>> rows;
    std::string line;
    int n_cols = (int)cols.size();

    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<float> row;
        std::stringstream ss(line);
        std::string t;
        while (std::getline(ss, t, ',')) {
            try { row.push_back(std::stof(t)); }
            catch (...) { row.push_back(std::nanf("")); }
        }
        while ((int)row.size() < n_cols) row.push_back(std::nanf(""));
        row.resize(n_cols);
        rows.push_back(std::move(row));
    }

    *n_rows_out = (int)rows.size();
    *n_cols_out = n_cols;
    float * out = new float[(int64_t)rows.size() * n_cols];
    for (int i = 0; i < (int)rows.size(); i++)
        memcpy(out + (int64_t)i * n_cols, rows[i].data(), n_cols * sizeof(float));
    return out;
}

bool tb_csv_save_predictions(const char * path,
                              const float * preds, int n_rows, int n_cols) {
    FILE * f = fopen(path, "w");
    if (!f) return false;
    // Header
    for (int c = 0; c < n_cols; c++) {
        fprintf(f, "%spred_%d", c > 0 ? "," : "", c);
    }
    fprintf(f, "\n");
    for (int r = 0; r < n_rows; r++) {
        for (int c = 0; c < n_cols; c++) {
            fprintf(f, "%s%.6f", c > 0 ? "," : "", preds[(int64_t)r * n_cols + c]);
        }
        fprintf(f, "\n");
    }
    fclose(f);
    return true;
}
