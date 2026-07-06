#pragma once
#include <vector>
#include <string>
#include <cstdint>

// Flat-array tree ensemble representation.
// Cache-friendly: all nodes stored in contiguous int32/float32 arrays.
// Supports XGBoost V1/V2 and LightGBM (both converted to same format).

enum tree_objective {
    TREE_OBJ_REGRESSION = 0,
    TREE_OBJ_BINARY     = 1,
    TREE_OBJ_MULTICLASS = 2,
    TREE_OBJ_RANKING    = 3,
};

struct tree_ensemble {
    int32_t n_trees;
    int32_t n_features;
    int32_t n_classes;      // 1 for regression/binary, K for multiclass
    int32_t n_rounds;       // boosting rounds = n_trees / n_classes
    float   base_score;     // XGBoost initial prediction
    float   learning_rate;  // shrinkage (usually 1.0 if already baked in)
    tree_objective objective;

    // Flat node arrays (length = total nodes across all trees)
    std::vector<int32_t> feature;      // split feature index; -1 = leaf
    std::vector<float>   threshold;    // split value (or leaf value if leaf)
    std::vector<int32_t> left_child;   // node index of left child
    std::vector<int32_t> right_child;  // node index of right child
    std::vector<int8_t>  default_left; // 1 = NaN goes left, 0 = right
    std::vector<float>   leaf_value;   // prediction at leaf (non-leaves: 0)

    // Per-tree offsets into the flat arrays
    std::vector<int32_t> tree_roots;   // root node index for each tree
};

bool tree_ensemble_load(const char * path, tree_ensemble & ens);

// Predict n_rows samples. Returns [n_rows, n_out] where n_out=1 or n_classes.
// Caller frees the returned array.
float * tree_ensemble_predict(const tree_ensemble & ens,
                               const float * X, int n_rows,
                               bool output_proba);
