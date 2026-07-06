#include "../include/tabular.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

static void usage(const char * prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  -m MODEL        GGUF model (XGBoost, LightGBM, TabPFN, FT-Transformer)\n"
        "  -i INPUT.csv    Feature matrix (no header, float values)\n"
        "  -o OUTPUT.csv   Predictions output\n"
        "  -j THREADS      CPU threads (default: 4)\n"
        "  --proba         Output probabilities (default for classification)\n"
        "  --label-col N   Column index to use as label (stripped before predict)\n"
        "  --info          Print model info and exit\n"
        "\n"
        "TabPFN (in-context) mode:\n"
        "  --train TRAIN.csv  Training set (required for TabPFN)\n"
        "  --label-col N      Label column in TRAIN.csv\n",
        prog);
}

int main(int argc, char ** argv) {
    const char * model_path  = nullptr;
    const char * input_path  = nullptr;
    const char * output_path = nullptr;
    const char * train_path  = nullptr;
    int n_threads  = 4;
    int label_col  = -1;
    bool info_only = false;
    bool proba     = true;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "-m") && i+1 < argc) model_path  = argv[++i];
        else if (!strcmp(argv[i], "-i") && i+1 < argc) input_path  = argv[++i];
        else if (!strcmp(argv[i], "-o") && i+1 < argc) output_path = argv[++i];
        else if (!strcmp(argv[i], "-j") && i+1 < argc) n_threads   = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--train") && i+1 < argc) train_path = argv[++i];
        else if (!strcmp(argv[i], "--label-col") && i+1 < argc) label_col = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--proba"))   proba     = true;
        else if (!strcmp(argv[i], "--info"))    info_only = true;
        else { fprintf(stderr, "Unknown: %s\n", argv[i]); usage(argv[0]); return 1; }
    }

    if (!model_path) { fprintf(stderr, "-m MODEL required\n"); usage(argv[0]); return 1; }

    struct tb_params params = tb_default_params();
    params.n_threads = n_threads;

    struct tb_context * ctx = tb_init(model_path, params);
    if (!ctx) { fprintf(stderr, "Failed to load model: %s\n", model_path); return 1; }

    const char * type_names[] = {"unknown","XGBoost","LightGBM","TabPFN","FT-Transformer"};
    int mt = (int)tb_model_type_of(ctx);

    if (info_only) {
        fprintf(stdout,
            "Model:    %s\n"
            "Type:     %s\n"
            "Features: %d\n"
            "Classes:  %d\n",
            model_path, type_names[mt], tb_n_features(ctx), tb_n_classes(ctx));
        tb_free(ctx); return 0;
    }

    if (!input_path) { fprintf(stderr, "-i INPUT required\n"); return 1; }

    int n_rows, n_cols;
    float * X = tb_csv_load(input_path, &n_rows, &n_cols);
    if (!X) { fprintf(stderr, "Cannot load: %s\n", input_path); return 1; }

    fprintf(stdout, "Input: %s (%d rows × %d cols)\n", input_path, n_rows, n_cols);

    // Strip label column if specified
    std::vector<float> y_labels;
    std::vector<float> X_feats;
    int n_feat_cols = n_cols;

    if (label_col >= 0 && label_col < n_cols) {
        n_feat_cols = n_cols - 1;
        X_feats.resize((int64_t)n_rows * n_feat_cols);
        y_labels.resize(n_rows);
        for (int r = 0; r < n_rows; r++) {
            int dst = 0;
            for (int c = 0; c < n_cols; c++) {
                float v = X[(int64_t)r * n_cols + c];
                if (c == label_col) y_labels[r] = v;
                else X_feats[(int64_t)r * n_feat_cols + dst++] = v;
            }
        }
    } else {
        X_feats.assign(X, X + (int64_t)n_rows * n_cols);
    }
    delete[] X;
    const float * feat_ptr = X_feats.data();

    float * preds = nullptr;
    int n_out_cols = 0;

    if (mt == TB_MODEL_TABPFN) {
        // In-context: need training data
        if (!train_path) { fprintf(stderr, "--train required for TabPFN\n"); return 1; }
        int tr_rows, tr_cols;
        float * X_train_raw = tb_csv_load(train_path, &tr_rows, &tr_cols);
        if (!X_train_raw) { fprintf(stderr, "Cannot load train: %s\n", train_path); return 1; }

        int y_col = (label_col >= 0) ? label_col : (tr_cols - 1);
        std::vector<float> X_tr((int64_t)tr_rows * (tr_cols - 1));
        std::vector<float> y_tr(tr_rows);
        for (int r = 0; r < tr_rows; r++) {
            int dst = 0;
            for (int c = 0; c < tr_cols; c++) {
                float v = X_train_raw[(int64_t)r * tr_cols + c];
                if (c == y_col) y_tr[r] = v;
                else X_tr[(int64_t)r * (tr_cols - 1) + dst++] = v;
            }
        }
        delete[] X_train_raw;
        int n_classes = tb_n_classes(ctx);
        n_out_cols = n_classes;
        preds = tb_predict_pfn(ctx, X_tr.data(), y_tr.data(), tr_rows,
                               feat_ptr, n_rows, n_feat_cols, n_classes);
    } else {
        preds = tb_predict(ctx, feat_ptr, n_rows, &n_out_cols);
    }

    if (!preds) { fprintf(stderr, "Prediction failed\n"); return 1; }

    // Print first few predictions
    int show = std::min(n_rows, 5);
    fprintf(stdout, "First %d predictions:\n", show);
    for (int r = 0; r < show; r++) {
        fprintf(stdout, "  row %d: ", r);
        for (int c = 0; c < n_out_cols; c++)
            fprintf(stdout, "%.4f%s", preds[(int64_t)r * n_out_cols + c], c < n_out_cols-1 ? " " : "");
        fprintf(stdout, "\n");
    }

    // Save
    const char * out = output_path ? output_path : "predictions.csv";
    if (tb_csv_save_predictions(out, preds, n_rows, n_out_cols)) {
        fprintf(stdout, "Saved: %s (%d rows × %d cols)\n", out, n_rows, n_out_cols);
    }

    delete[] preds;
    tb_free(ctx);
    return 0;
}
