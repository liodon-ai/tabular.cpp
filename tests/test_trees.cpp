#include "../src/trees/trees.h"
#include <cstdio>
#include <cmath>
#include <cassert>

static int ok = 0, total = 0;
#define CHECK(cond, msg) do { total++; \
    if (cond) { ok++; printf("  PASS: %s\n", msg); } \
    else printf("  FAIL: %s\n", msg); } while(0)

// Build a minimal 2-tree ensemble by hand and test traversal
static tree_ensemble make_test_ensemble() {
    tree_ensemble e;
    e.n_trees    = 2;
    e.n_features = 2;
    e.n_classes  = 1;
    e.n_rounds   = 2;
    e.base_score = 0.0f;
    e.learning_rate = 1.0f;
    e.objective  = TREE_OBJ_REGRESSION;

    // Tree 0: if x[0] < 0.5 → -1.0 else +1.0
    // Tree 1: if x[1] < 0.5 → -0.5 else +0.5
    // Flat layout: Tree0 root=0, Tree1 root=3
    //   node 0: split on feat 0, thresh 0.5, left=1, right=2
    //   node 1: leaf -1.0
    //   node 2: leaf +1.0
    //   node 3: split on feat 1, thresh 0.5, left=4, right=5
    //   node 4: leaf -0.5
    //   node 5: leaf +0.5

    e.feature      = {0, -1, -1, 1, -1, -1};
    e.threshold    = {0.5f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f};
    e.left_child   = {1, -1, -1, 4, -1, -1};
    e.right_child  = {2, -1, -1, 5, -1, -1};
    e.default_left = {0, 0, 0, 0, 0, 0};
    e.leaf_value   = {0.0f, -1.0f, 1.0f, 0.0f, -0.5f, 0.5f};
    e.tree_roots   = {0, 3};
    return e;
}

static void test_traverse() {
    auto e = make_test_ensemble();
    // x = [0.0, 0.0] → tree0: x[0]=0.0 < 0.5 → leaf -1.0; tree1: x[1]=0.0 < 0.5 → -0.5
    // sum = -1.5
    float x1[2] = {0.0f, 0.0f};
    float * p = tree_ensemble_predict(e, x1, 1, false);
    CHECK(std::abs(p[0] - (-1.5f)) < 1e-5f, "low-low prediction = -1.5");
    delete[] p;

    // x = [1.0, 1.0] → tree0: +1.0; tree1: +0.5 → sum = 1.5
    float x2[2] = {1.0f, 1.0f};
    p = tree_ensemble_predict(e, x2, 1, false);
    CHECK(std::abs(p[0] - 1.5f) < 1e-5f, "high-high prediction = 1.5");
    delete[] p;

    // x = [1.0, 0.0] → +1.0 + (-0.5) = 0.5
    float x3[2] = {1.0f, 0.0f};
    p = tree_ensemble_predict(e, x3, 1, false);
    CHECK(std::abs(p[0] - 0.5f) < 1e-5f, "high-low prediction = 0.5");
    delete[] p;
}

static void test_batch() {
    auto e = make_test_ensemble();
    float X[6] = {0.0f, 0.0f,  1.0f, 1.0f,  0.0f, 1.0f};  // 3 rows × 2 features
    float * p = tree_ensemble_predict(e, X, 3, false);
    CHECK(std::abs(p[0] - (-1.5f)) < 1e-5f, "batch row 0 = -1.5");
    CHECK(std::abs(p[1] - 1.5f)   < 1e-5f, "batch row 1 = +1.5");
    CHECK(std::abs(p[2] - (-0.5f))< 1e-5f, "batch row 2 = -0.5");
    delete[] p;
}

static void test_binary_sigmoid() {
    tree_ensemble e;
    e.n_trees = 1; e.n_features = 1; e.n_classes = 1; e.n_rounds = 1;
    e.base_score = 0.0f; e.learning_rate = 1.0f;
    e.objective = TREE_OBJ_BINARY;
    // Single-node tree (stump): always predict logit 2.0
    e.feature = {-1}; e.threshold = {0.0f}; e.left_child = {-1}; e.right_child = {-1};
    e.default_left = {0}; e.leaf_value = {2.0f}; e.tree_roots = {0};

    float x[1] = {0.5f};
    float * p = tree_ensemble_predict(e, x, 1, true);
    float expected = 1.0f / (1.0f + std::exp(-2.0f));
    CHECK(std::abs(p[0] - expected) < 1e-5f, "binary sigmoid output");
    delete[] p;
}

static void test_missing_nan() {
    auto e = make_test_ensemble();
    // x[0] = NaN → should follow default_left=0 → go right → leaf +1.0
    // x[1] = 0.0 → go left → -0.5; total = +1.0 + (-0.5) = 0.5
    float x[2] = {__builtin_nanf(""), 0.0f};
    float * p = tree_ensemble_predict(e, x, 1, false);
    CHECK(std::abs(p[0] - 0.5f) < 1e-5f, "NaN → default_left=0 → right branch");
    delete[] p;
}

int main() {
    printf("=== test_trees ===\n");
    test_traverse();
    test_batch();
    test_binary_sigmoid();
    test_missing_nan();
    printf("\n%d/%d passed\n", ok, total);
    return ok == total ? 0 : 1;
}
