"""
Convert XGBoost model to GGUF for tabular.cpp

Supports:
  - XGBoost JSON/UBJ model format (save_model('model.json'))
  - Objectives: reg:squarederror, binary:logistic, multi:softmax, multi:softprob
  - Missing value handling: default_left direction per split node

Usage:
  python convert_xgboost.py --model model.json --output model.gguf [--dtype f32]
"""

import argparse
import json
import struct
import numpy as np
from pathlib import Path

GGUF_MAGIC   = 0x46554747
GGUF_VERSION = 3
GGML_TYPE_I8  = 16
GGML_TYPE_I32 = 18
GGML_TYPE_F32 = 0

def _ps(s): b = s.encode(); return struct.pack("<Q", len(b)) + b

class GGUFWriter:
    ALIGN = 32
    def __init__(self, path):
        self.path = path; self.kvs = b""; self.n_kv = 0
        self.tinfos = []; self.tdata = []
    def add_str (self, k, v): self.kvs += _ps(k) + struct.pack("<I", 9) + _ps(v);     self.n_kv += 1
    def add_i32 (self, k, v): self.kvs += _ps(k) + struct.pack("<Ii", 6, v);          self.n_kv += 1
    def add_f32 (self, k, v): self.kvs += _ps(k) + struct.pack("<If", 7, v);          self.n_kv += 1
    def add_tensor(self, name, arr):
        raw = arr.tobytes(); pad = (self.ALIGN - len(raw) % self.ALIGN) % self.ALIGN
        gt = {np.float32: 0, np.int32: 18, np.int8: 16}[arr.dtype.type]
        self.tinfos.append((name, list(arr.shape), gt, len(raw)))
        self.tdata.append(raw + b"\x00" * pad)
    def write(self):
        hdr = struct.pack("<IQQI", GGUF_MAGIC, GGUF_VERSION, len(self.tinfos), self.n_kv)
        ti = b""; off = 0
        for name, shape, gt, nb in self.tinfos:
            ti += _ps(name) + struct.pack("<I", len(shape))
            for d in shape: ti += struct.pack("<Q", d)
            ti += struct.pack("<IQ", gt, off); off += nb + (self.ALIGN - nb % self.ALIGN) % self.ALIGN
        raw = hdr + self.kvs + ti
        pad = (self.ALIGN - len(raw) % self.ALIGN) % self.ALIGN; raw += b"\x00" * pad
        for td in self.tdata: raw += td
        Path(self.path).write_bytes(raw)
        print(f"Wrote {self.path} ({len(raw)/1e6:.2f} MB, {len(self.tinfos)} tensors)")


def parse_xgb_json(model_path):
    """Parse XGBoost JSON dump into flat node arrays."""
    with open(model_path) as f:
        data = json.load(f)

    learner   = data["learner"]
    objective = learner["objective"]["name"]
    n_features= int(learner["learner_model_param"]["num_feature"])
    n_classes = int(learner.get("learner_model_param", {}).get("num_class", "1")) or 1
    base_score= float(learner["learner_model_param"].get("base_score", 0.5))

    trees_data = learner["gradient_booster"]["model"]["trees"]
    n_trees    = len(trees_data)

    # Map objective to enum string
    if "binary" in objective:   obj_str = "binary"
    elif "multi" in objective:  obj_str = "multiclass"
    elif "rank" in objective:   obj_str = "ranking"
    else:                        obj_str = "regression"

    feature_arr    = []
    threshold_arr  = []
    left_arr       = []
    right_arr      = []
    default_arr    = []
    leaf_arr       = []
    root_arr       = []

    for tree in trees_data:
        root_idx = len(feature_arr)  # this tree's root is at this flat offset
        root_arr.append(root_idx)

        # XGBoost tree is stored as parallel arrays
        nodes    = tree["tree_param"]
        n_nodes  = int(nodes["num_nodes"])
        feats    = tree["split_indices"]         # feature index per node (-1 for leaf)
        conds    = tree["split_conditions"]      # threshold (or leaf value)
        lefts    = tree["left_children"]         # left child node id
        rights   = tree["right_children"]        # right child node id
        defaults = tree.get("default_left", [0] * n_nodes)

        for i in range(n_nodes):
            is_leaf = (int(lefts[i]) == -1)
            feature_arr.append(-1 if is_leaf else int(feats[i]))
            threshold_arr.append(float(conds[i]) if not is_leaf else 0.0)
            left_arr.append(int(lefts[i]) + root_idx if not is_leaf else -1)
            right_arr.append(int(rights[i]) + root_idx if not is_leaf else -1)
            default_arr.append(1 if defaults[i] else 0)
            leaf_arr.append(float(conds[i]) if is_leaf else 0.0)

    return {
        "objective":  obj_str,
        "n_trees":    n_trees,
        "n_features": n_features,
        "n_classes":  n_classes,
        "base_score": base_score,
        "n_nodes":    len(feature_arr),
        "feature":    np.array(feature_arr,   dtype=np.int32),
        "threshold":  np.array(threshold_arr, dtype=np.float32),
        "left":       np.array(left_arr,      dtype=np.int32),
        "right":      np.array(right_arr,     dtype=np.int32),
        "default":    np.array(default_arr,   dtype=np.int8),
        "leaf":       np.array(leaf_arr,      dtype=np.float32),
        "roots":      np.array(root_arr,      dtype=np.int32),
    }


def convert(model_path, output):
    # Try loading as xgboost model directly
    try:
        import xgboost as xgb
        bst = xgb.Booster()
        bst.load_model(model_path)
        import tempfile, os
        tmp = tempfile.mktemp(suffix=".json")
        bst.save_model(tmp)
        d = parse_xgb_json(tmp)
        os.unlink(tmp)
    except ImportError:
        # Fall back to parsing JSON directly
        d = parse_xgb_json(model_path)

    print(f"Trees: {d['n_trees']}, features: {d['n_features']}, "
          f"nodes: {d['n_nodes']}, objective: {d['objective']}")

    wr = GGUFWriter(output)
    wr.add_str("tb.arch",       "xgboost")
    wr.add_i32("tb.model_type", 1)
    wr.add_str("tb.objective",  d["objective"])
    wr.add_i32("tb.n_trees",    d["n_trees"])
    wr.add_i32("tb.n_features", d["n_features"])
    wr.add_i32("tb.n_classes",  d["n_classes"])
    wr.add_i32("tb.n_rounds",   d["n_trees"] // max(d["n_classes"], 1))
    wr.add_i32("tb.n_nodes",    d["n_nodes"])
    wr.add_f32("tb.base_score", d["base_score"])
    wr.add_f32("tb.learning_rate", 1.0)

    wr.add_tensor("trees.feature",     d["feature"])
    wr.add_tensor("trees.threshold",   d["threshold"])
    wr.add_tensor("trees.left_child",  d["left"])
    wr.add_tensor("trees.right_child", d["right"])
    wr.add_tensor("trees.default_left",d["default"])
    wr.add_tensor("trees.leaf_value",  d["leaf"])
    wr.add_tensor("trees.roots",       d["roots"])
    wr.write()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  required=True, help="XGBoost model file (.json or .ubj or .model)")
    p.add_argument("--output", default="xgboost.gguf")
    args = p.parse_args()
    convert(args.model, args.output)

if __name__ == "__main__":
    main()
