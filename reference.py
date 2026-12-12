"""
Phase 1: NumPy reference implementation of a Llama-architecture forward pass.
Usage: python reference.py stories15M.bin tokenizer.bin "Once upon a time" 80
"""
import math, os, re, struct, sys
import numpy as np


# ---------------------------------------------------------------- checkpoint
def load_checkpoint(path):
    with open(path, "rb") as f:
        dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len = struct.unpack(
            "7i", f.read(28))
        data = np.fromfile(f, dtype=np.float32)

    shared = vocab > 0  # negative vocab_size means a separate classifier matrix
    vocab = abs(vocab)
    head_size = dim // n_heads
    kv_dim = n_kv_heads * head_size
    cfg = dict(dim=dim, hidden=hidden, n_layers=n_layers, n_heads=n_heads,
               n_kv_heads=n_kv_heads, vocab=vocab, seq_len=seq_len,
               head_size=head_size, kv_dim=kv_dim)

    off = 0
    def take(*shape):
        nonlocal off
        n = int(np.prod(shape))
        arr = data[off:off + n].reshape(shape)
        off += n
        return arr

    w = {}
    w["tok_emb"] = take(vocab, dim)
    w["rms_att"] = take(n_layers, dim)
    w["wq"] = take(n_layers, dim, dim)
    w["wk"] = take(n_layers, kv_dim, dim)
    w["wv"] = take(n_layers, kv_dim, dim)
    w["wo"] = take(n_layers, dim, dim)
    w["rms_ffn"] = take(n_layers, dim)
    w["w1"] = take(n_layers, hidden, dim)
    w["w2"] = take(n_layers, dim, hidden)
    w["w3"] = take(n_layers, hidden, dim)
    w["rms_final"] = take(dim)
    off += seq_len * (head_size // 2) * 2  # skip legacy freq_cis_real/imag tables
    w["wcls"] = w["tok_emb"] if shared else take(vocab, dim)

    assert off == data.size, f"file layout mismatch: used {off} of {data.size} floats"
    return cfg, w


# ----------------------------------------------------------------- tokenizer
class Tokenizer:
    def __init__(self, path, vocab_size):
        self.vocab, self.scores = [], []
        with open(path, "rb") as f:
            self.max_len = struct.unpack("i", f.read(4))[0]
            for _ in range(vocab_size):
                score = struct.unpack("f", f.read(4))[0]
                n = struct.unpack("i", f.read(4))[0]
                self.vocab.append(f.read(n))
                self.scores.append(score)
        self.index = {t: i for i, t in enumerate(self.vocab)}

    def encode(self, text, bos=True):
        toks = [1] if bos else []
        if text:
            toks.append(self.index[b" "])  # sentencepiece "dummy prefix" space
        for ch in text:
            b = ch.encode("utf-8")
            if b in self.index:
                toks.append(self.index[b])
            else:  # byte fallback: ids 3..258 are the raw bytes 0..255
                toks.extend(x + 3 for x in b)
        # repeatedly merge the adjacent pair whose merged token has the best score
        while True:
            best_score, best_i, best_id = -1e30, -1, -1
            for i in range(len(toks) - 1):
                j = self.index.get(self.vocab[toks[i]] + self.vocab[toks[i + 1]])
                if j is not None and self.scores[j] > best_score:
                    best_score, best_i, best_id = self.scores[j], i, j
            if best_i == -1:
                break
            toks[best_i:best_i + 2] = [best_id]
        return toks

    def piece(self, prev, tok):
        p = self.vocab[tok]
        if prev == 1 and p.startswith(b" "):  # strip the dummy-prefix space after BOS
            p = p[1:]
        if re.fullmatch(rb"<0x[0-9A-Fa-f]{2}>", p):
            p = bytes([int(p[3:5], 16)])
        return p


# --------------------------------------------------------------------- model
def rmsnorm(x, w):
    return w * (x / np.sqrt(np.mean(x * x) + 1e-5))

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def rope(vec, pos, head_size):
    """Rotate consecutive (even, odd) pairs inside every head."""
    v = vec.reshape(-1, head_size // 2, 2)
    freqs = 1.0 / (10000.0 ** (np.arange(0, head_size, 2) / head_size))
    ang = pos * freqs
    c, s = np.cos(ang), np.sin(ang)
    a, b = v[..., 0].copy(), v[..., 1].copy()
    v[..., 0] = a * c - b * s
    v[..., 1] = a * s + b * c
    return v.reshape(-1)

def forward(cfg, w, kcache, vcache, token, pos, dbg=None):
    dim, hs = cfg["dim"], cfg["head_size"]
    group = cfg["n_heads"] // cfg["n_kv_heads"]

    x = w["tok_emb"][token].copy()
    if dbg is not None:
        dbg["embed"] = x.copy()

    for l in range(cfg["n_layers"]):
        # ---- attention block
        xb = rmsnorm(x, w["rms_att"][l])
        q = w["wq"][l] @ xb
        k = w["wk"][l] @ xb
        v = w["wv"][l] @ xb
        q = rope(q, pos, hs)
        k = rope(k, pos, hs)
        kcache[l, pos] = k
        vcache[l, pos] = v

        out = np.zeros(dim, dtype=np.float32)
        for h in range(cfg["n_heads"]):
            kvh = h // group
            qh = q[h * hs:(h + 1) * hs]
            K = kcache[l, :pos + 1, kvh * hs:(kvh + 1) * hs]
            V = vcache[l, :pos + 1, kvh * hs:(kvh + 1) * hs]
            att = softmax(K @ qh / math.sqrt(hs))
            out[h * hs:(h + 1) * hs] = att @ V
        x = x + w["wo"][l] @ out
        if dbg is not None and l == 0:
            dbg["l0_after_attn"] = x.copy()

        # ---- feed-forward block (SwiGLU)
        xb = rmsnorm(x, w["rms_ffn"][l])
        h1 = w["w1"][l] @ xb
        h3 = w["w3"][l] @ xb
        h1 = h1 * (1.0 / (1.0 + np.exp(-h1)))  # silu
        x = x + w["w2"][l] @ (h1 * h3)
        if dbg is not None and l == 0:
            dbg["l0_after_ffn"] = x.copy()

    x = rmsnorm(x, w["rms_final"])
    return (w["wcls"] @ x).astype(np.float32)


# ---------------------------------------------------------------------- main
def main():
    ckpt, tokp = sys.argv[1], sys.argv[2]
    prompt = sys.argv[3] if len(sys.argv) > 3 else "Once upon a time"
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 80

    cfg, w = load_checkpoint(ckpt)
    print(cfg, file=sys.stderr)
    tok = Tokenizer(tokp, cfg["vocab"])
    prompt_toks = tok.encode(prompt)
    print("prompt tokens:", prompt_toks, file=sys.stderr)

    steps = min(steps, cfg["seq_len"])
    kcache = np.zeros((cfg["n_layers"], cfg["seq_len"], cfg["kv_dim"]), np.float32)
    vcache = np.zeros_like(kcache)

    os.makedirs("golden", exist_ok=True)
    generated = []
    token = prompt_toks[0]
    for pos in range(steps):
        dbg = {} if pos == 0 else None
        logits = forward(cfg, w, kcache, vcache, token, pos, dbg)

        if pos < 8:  # golden files: raw float32, easy to read from C++
            logits.tofile(f"golden/logits_pos{pos}.bin")
        if dbg:
            for name, arr in dbg.items():
                arr.astype(np.float32).tofile(f"golden/pos0_{name}.bin")

        nxt = prompt_toks[pos + 1] if pos + 1 < len(prompt_toks) else int(np.argmax(logits))
        generated.append(nxt)
        if nxt == 1:
            break
        sys.stdout.buffer.write(tok.piece(token, nxt))
        sys.stdout.buffer.flush()
        token = nxt

    print()
    with open("golden/tokens.txt", "w") as f:
        f.write(" ".join(map(str, prompt_toks)) + "\n")
        f.write(" ".join(map(str, generated)) + "\n")
    print("\nwrote golden/ files", file=sys.stderr)


if __name__ == "__main__":
    main()