"""
Convert a llama2.c fp32 checkpoint into an int8 (group-quantized) file.
Usage:  python quantize.py stories15M.bin stories15M_q8.bin

File layout (all little-endian):
  4 bytes   magic "LLQ8"
  int32     version (1)
  7 x int32 dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size (negative = separate
            classifier matrix), seq_len
  int32     group size GS
  float32   rms_att [L*dim], rms_ffn [L*dim], rms_final [dim]       (kept in fp32, tiny)
  then for each of  tok_emb, wq, wk, wv, wo, w1, w2, w3, (wcls if separate):
      int8    q[n]
      float32 scales[n / GS]
"""
import os
import struct
import sys

import numpy as np

GS = 32


def load_fp32(path):
    with open(path, "rb") as f:
        dim, hidden, L, H, KV, vocab, seq = struct.unpack("7i", f.read(28))
        data = np.fromfile(f, dtype=np.float32)
    shared = vocab > 0
    vocab = abs(vocab)
    hs = dim // H
    kv = KV * hs
    off = 0

    def take(*shape):
        nonlocal off
        n = int(np.prod(shape))
        a = data[off:off + n].reshape(shape)
        off += n
        return a

    w = dict(
        tok_emb=take(vocab, dim), rms_att=take(L, dim), wq=take(L, dim, dim),
        wk=take(L, kv, dim), wv=take(L, kv, dim), wo=take(L, dim, dim),
        rms_ffn=take(L, dim), w1=take(L, hidden, dim), w2=take(L, dim, hidden),
        w3=take(L, hidden, dim), rms_final=take(dim),
    )
    off += seq * (hs // 2) * 2  # skip legacy RoPE tables
    if not shared:
        w["wcls"] = take(vocab, dim)
    assert off == data.size, "unexpected checkpoint layout"
    cfg = (dim, hidden, L, H, KV, vocab if shared else -vocab, seq)
    return cfg, w


def quantize(arr):
    flat = arr.reshape(-1, GS)
    scale = np.abs(flat).max(axis=1) / 127.0
    scale[scale == 0] = 1.0  # all-zero group: avoid dividing by zero
    q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
    return q.reshape(-1), scale.astype(np.float32)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    cfg, w = load_fp32(src)
    dim, hidden = cfg[0], cfg[1]
    for n in (dim, hidden, (cfg[4] * (dim // cfg[3]))):
        assert n % GS == 0, f"{n} is not divisible by group size {GS}"

    names = ["tok_emb", "wq", "wk", "wv", "wo", "w1", "w2", "w3"]
    if "wcls" in w:
        names.append("wcls")

    with open(dst, "wb") as f:
        f.write(b"LLQ8")
        f.write(struct.pack("i", 1))
        f.write(struct.pack("7i", *cfg))
        f.write(struct.pack("i", GS))
        for k in ("rms_att", "rms_ffn", "rms_final"):
            f.write(w[k].astype(np.float32).tobytes())
        for k in names:
            q, s = quantize(w[k])
            f.write(q.tobytes())
            f.write(s.tobytes())
            deq = (q.reshape(-1, GS).astype(np.float32) * s[:, None]).reshape(w[k].shape)
            err = np.abs(deq - w[k]).max()
            print(f"{k:8s} shape={str(w[k].shape):18s} max abs error={err:.5f}", file=sys.stderr)

    a, b = os.path.getsize(src), os.path.getsize(dst)
    print(f"{src}: {a/1e6:.1f} MB  ->  {dst}: {b/1e6:.1f} MB  ({b/a:.0%})", file=sys.stderr)


if __name__ == "__main__":
    main()