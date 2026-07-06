"""
Convert LightGBM model to GGUF for tabular.cpp

Supports:
  - LightGBM text model format (booster.save_model('model.txt'))
  - Objectives: regression, binary, multiclass
  - Leaf-wise tree structure (same flat-array format as XGBoost)

Usage:
  python convert_lightgbm.py --model model.txt --output model.gguf
"""

import argparse
import struct
import re
import numpy as np
from pathlib import Path

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3

def _ps(s): b = s.encode(); return struct.pack("<Q", len(b)) + b

class GGUFWriter:
    ALIGN = 32
    def __init__(self, path):
        self.path = path; self.kvs = b""; self.n_kv = 0; self.tinfos = []; self.tdata = []
    def add_str (self, k, v): self.kvs += _ps(k) + struct.pack("<I", 9) + _ps(v); self.n_kv += 1
    def add_i32 (self, k, v): self.kvs += _ps(k) + struct.pack("<Ii", 6, v);      self.n_kv += 1
    def add_f32 (self, k, v): self.kvs += _ps(k) + struct.pack("<If", 7, v);      self.n_kv += 1
    def add_tensor(self, name, arr):
        raw = arr.tobytes(); pad = (self.ALIGN - len(raw) % self.ALIGN) % self.ALIGN
        gt = {np.float32: 0, np.int32: 18, np.int8: 16}[arr.dtype.type]
        self.tinfos.append((name, list(arr.shape), gt, len(raw))); self.tdata.append(raw + b"\x00" * pad)
    def write(self):
        hdr = struct.pack("<IQQI", GGUF_MAGIC, GGUF_VERSION, len(self.tinfos), self.n_kv)
        ti = b""; off = 0
        for name, shape, gt, nb in self.tinfos:
            ti += _ps(name) + struct.pack("<I", len(shape))
            for d in shape: ti += struct.pack("<Q", d)
            ti += struct.pack("<IQ", gt, off); off += nb + (self.ALIGN - nb % self.ALIGN) % self.ALIGN
        raw = hdr + self.kvs + ti; pad = (self.ALIGN - len(raw) % self.ALIGN) % self.ALIGN; raw += b"\x00" * pad
        for td in self.tdata: raw += td
        Path(self.path).write_bytes(raw); print(f"Wrote {self.path} ({len(raw)/1e6:.2f} MB)")


def parse_lgbm_txt(model_path):
    """Parse LightGBM text model format into flat node arrays."""
    text = Path(model_path).read_text()

    # Extract header info
    objective = "regression"
    n_classes  = 1
    n_features = 0
    avg_output = False

    for line in text.split("\n")[:50]:
        if line.startswith("[objective:"):
            obj = line.split(":")[1].strip().rstrip("]")
            if "binary" in obj:   objective = "binary"
            elif "multiclass" in obj: objective = "multiclass"
        if line.startswith("[num_class:"):
            n_classes = int(line.split(":")[1].strip().rstrip("]")) or 1
        if line.startswith("[max_feature_idx:"):
            n_features = int(line.split(":")[1].strip().rstrip("]")) + 1
        if line.startswith("[average_output:"):
            avg_output = line.split(":")[1].strip().rstrip("]") == "1"

    # Split into tree blocks
    tree_blocks = re.split(r"\nTree=\d+\n", text)
    tree_blocks = [b for b in tree_blocks if "num_leaves=" in b]

    feature_arr   = []
    threshold_arr = []
    left_arr      = []
    right_arr     = []
    default_arr   = []
    leaf_arr      = []
    root_arr      = []

    def get_field(block, name):
        m = re.search(rf"^{name}=(.+)$", block, re.MULTILINE)
        return m.group(1).strip() if m else ""

    def parse_ints(s):   return [int(x) for x in s.split()] if s else []
    def parse_floats(s): return [float(x) for x in s.split()] if s else []

    for block in tree_blocks:
        num_leaves    = int(get_field(block, "num_leaves") or 0)
        num_cat       = int(get_field(block, "num_cat") or 0)
        split_feature = parse_ints(get_field(block, "split_feature"))
        threshold     = get_field(block, "threshold").split()  # may mix float and int
        left_child    = parse_ints(get_field(block, "left_child"))
        right_child   = parse_ints(get_field(block, "right_child"))
        default_bins  = parse_ints(get_field(block, "default_bins") or "0 " * len(split_feature))
        leaf_value    = parse_floats(get_field(block, "leaf_value"))

        n_internal = len(split_feature)
        n_nodes    = n_internal + num_leaves

        root_offset = len(feature_arr)
        root_arr.append(root_offset)  # root is node 0 in LightGBM

        # Internal nodes: indices 0..n_internal-1
        # Leaf nodes:    negative indices in left/right → map to n_internal + abs(idx) - 1
        def resolve(idx):
            if idx < 0:
                return root_offset + n_internal + (-idx - 1)
            return root_offset + idx

        for i in range(n_internal):
            feature_arr.append(split_feature[i])
            try:
                thr = float(threshold[i])
            except ValueError:
                thr = float(threshold[i].split("||")[0])  # categorical split: take first
            threshold_arr.append(thr)
            left_arr.append(resolve(left_child[i]))
            right_arr.append(resolve(right_child[i]))
            default_arr.append(1 if default_bins[i] == 0 else 0)
            leaf_arr.append(0.0)

        for i in range(num_leaves):
            feature_arr.append(-1)
            threshold_arr.append(0.0)
            left_arr.append(-1)
            right_arr.append(-1)
            default_arr.append(0)
            leaf_arr.append(leaf_value[i] if i < len(leaf_value) else 0.0)

    return {
        "objective":  objective,
        "n_trees":    len(tree_blocks),
        "n_features": n_features,
        "n_classes":  n_classes,
        "base_score": 0.0,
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
    d = parse_lgbm_txt(model_path)
    print(f"Trees: {d['n_trees']}, features: {d['n_features']}, nodes: {d['n_nodes']}")

    wr = GGUFWriter(output)
    wr.add_str("tb.arch",        "lightgbm")
    wr.add_i32("tb.model_type",  2)
    wr.add_str("tb.objective",   d["objective"])
    wr.add_i32("tb.n_trees",     d["n_trees"])
    wr.add_i32("tb.n_features",  d["n_features"])
    wr.add_i32("tb.n_classes",   d["n_classes"])
    wr.add_i32("tb.n_rounds",    d["n_trees"] // max(d["n_classes"], 1))
    wr.add_i32("tb.n_nodes",     d["n_nodes"])
    wr.add_f32("tb.base_score",  d["base_score"])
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
    p.add_argument("--model",  required=True, help="LightGBM model .txt file")
    p.add_argument("--output", default="lightgbm.gguf")
    args = p.parse_args()
    convert(args.model, args.output)

if __name__ == "__main__":
    main()
