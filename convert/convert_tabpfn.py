"""
Convert TabPFN v2 checkpoint to GGUF for tabular.cpp

TabPFN: Prior-data Fitted Networks (Prior Labs, 2024)
  priorlabs/tabpfn-v2  — official HuggingFace release

Usage:
  python convert_tabpfn.py \
      --model priorlabs/tabpfn-v2 \
      --output tabpfn-v2.gguf \
      [--dtype f16]
"""

import argparse
import struct
import numpy as np
from pathlib import Path

GGUF_MAGIC = 0x46554747; GGUF_VERSION = 3

def _ps(s): b = s.encode(); return struct.pack("<Q", len(b)) + b

class GGUFWriter:
    ALIGN = 32
    def __init__(self, p): self.path=p; self.kvs=b""; self.n_kv=0; self.tinfos=[]; self.tdata=[]
    def add_str (self,k,v): self.kvs+=_ps(k)+struct.pack("<I",9)+_ps(v);   self.n_kv+=1
    def add_i32 (self,k,v): self.kvs+=_ps(k)+struct.pack("<Ii",6,v);       self.n_kv+=1
    def add_tensor(self,name,data,dtype="f16"):
        arr=data.astype(np.float16 if dtype=="f16" else np.float32)
        gt=1 if dtype=="f16" else 0
        raw=arr.tobytes(); pad=(self.ALIGN-len(raw)%self.ALIGN)%self.ALIGN
        self.tinfos.append((name,list(arr.shape),gt,len(raw))); self.tdata.append(raw+b"\x00"*pad)
    def write(self):
        hdr=struct.pack("<IQQI",GGUF_MAGIC,GGUF_VERSION,len(self.tinfos),self.n_kv)
        ti=b""; off=0
        for name,shape,gt,nb in self.tinfos:
            ti+=_ps(name)+struct.pack("<I",len(shape))
            for d in shape: ti+=struct.pack("<Q",d)
            ti+=struct.pack("<IQ",gt,off); off+=nb+(self.ALIGN-nb%self.ALIGN)%self.ALIGN
        raw=hdr+self.kvs+ti; pad=(self.ALIGN-len(raw)%self.ALIGN)%self.ALIGN; raw+=b"\x00"*pad
        for td in self.tdata: raw+=td
        Path(self.path).write_bytes(raw); print(f"Wrote {self.path} ({len(raw)/1e6:.1f} MB)")


def convert(model_id, output, dtype):
    try:
        import torch
        from tabpfn import TabPFNClassifier
    except ImportError:
        print("pip install tabpfn torch"); return

    print(f"Loading {model_id} ...")
    clf = TabPFNClassifier(device="cpu")
    # Access internal model state dict
    model = clf.model_
    sd = model.state_dict()

    # Introspect architecture
    d_model = None; n_layers = None; n_heads = None; max_features = 100

    for k, v in sd.items():
        if "encoder.feature_embedding.weight" in k:
            max_features, d_model = v.shape
        if "transformer.layers.0.self_attn.q_proj.weight" in k:
            d_model = v.shape[1]
        if k.startswith("transformer.layers.") and k.endswith(".self_attn.q_proj.weight"):
            layer_num = int(k.split(".")[2])
            n_layers = max(n_layers or 0, layer_num + 1)

    if d_model is None: d_model = 512
    if n_layers is None: n_layers = 12
    n_heads = d_model // 64

    wr = GGUFWriter(output)
    wr.add_str("tb.arch",        "tabpfn")
    wr.add_i32("tb.model_type",  3)
    wr.add_i32("tb.d_model",     d_model)
    wr.add_i32("tb.n_heads",     n_heads)
    wr.add_i32("tb.n_layers",    n_layers)
    wr.add_i32("tb.d_ffn",       d_model * 2)
    wr.add_i32("tb.max_features",max_features)
    wr.add_i32("tb.max_classes", 10)
    wr.add_i32("tb.max_context", 1024)

    for name, param in sd.items():
        arr = param.detach().float().numpy()
        wr.add_tensor(f"model.{name}", arr, dtype)

    wr.write()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  default="priorlabs/tabpfn-v2")
    p.add_argument("--output", default="tabpfn-v2.gguf")
    p.add_argument("--dtype",  default="f16", choices=["f16", "f32"])
    args = p.parse_args()
    convert(args.model, args.output, args.dtype)

if __name__ == "__main__":
    main()
