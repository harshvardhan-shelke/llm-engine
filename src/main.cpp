// llm-engine v0: naive, single-threaded, fp32 Llama inference.
// Goal of this phase: match the NumPy reference (golden/ files) exactly. Speed comes later.
#include <cmath>
#include<chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <omp.h>
bool g_verify = false;  // only compare against golden files in test mode

// ------------------------------------------------------------------ model
struct Config {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
};

struct Weights {
    const float *tok_emb, *rms_att, *wq, *wk, *wv, *wo, *rms_ffn, *w1, *w2, *w3, *rms_final, *wcls;
};

struct Model {
    Config c;
    Weights w;
    int head_size, kv_dim;
    void* map;
    size_t file_size;
};

// Maps the checkpoint into memory and points each weight at its place in the file.
// Same order as load_checkpoint() in reference.py.
bool load_model(const char* path, Model& m) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return false; }
    struct stat st;
    fstat(fd, &st);
    m.file_size = st.st_size;
    m.map = mmap(nullptr, m.file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m.map == MAP_FAILED) { perror("mmap"); return false; }

    const int32_t* h = (const int32_t*)m.map;
    Config& c = m.c;
    c.dim = h[0]; c.hidden_dim = h[1]; c.n_layers = h[2]; c.n_heads = h[3];
    c.n_kv_heads = h[4];
    bool shared = h[5] > 0;
    c.vocab_size = std::abs(h[5]);
    c.seq_len = h[6];
    m.head_size = c.dim / c.n_heads;
    m.kv_dim = c.n_kv_heads * m.head_size;

    const float* p = (const float*)((const char*)m.map + 7 * sizeof(int32_t));
    size_t L = c.n_layers, D = c.dim, H = c.hidden_dim, V = c.vocab_size, KV = m.kv_dim;
    Weights& w = m.w;
    w.tok_emb = p;   p += V * D;
    w.rms_att = p;   p += L * D;
    w.wq = p;        p += L * D * D;
    w.wk = p;        p += L * KV * D;
    w.wv = p;        p += L * KV * D;
    w.wo = p;        p += L * D * D;
    w.rms_ffn = p;   p += L * D;
    w.w1 = p;        p += L * H * D;
    w.w2 = p;        p += L * D * H;
    w.w3 = p;        p += L * H * D;
    w.rms_final = p; p += D;
    p += (size_t)c.seq_len * (m.head_size / 2) * 2;  // skip legacy RoPE tables
    w.wcls = shared ? w.tok_emb : p;
    if (!shared) p += V * D;

    size_t used = (const char*)p - (const char*)m.map;
    if (used != m.file_size) {
        fprintf(stderr, "layout mismatch: parsed %zu bytes, file has %zu\n", used, m.file_size);
        return false;
    }
    return true;
}

// ---------------------------------------------------------- golden checker
std::vector<float> read_bin(const std::string& path) {
    std::vector<float> v;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return v;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    v.resize(n / sizeof(float));
    if (fread(v.data(), sizeof(float), v.size(), f) != v.size()) v.clear();
    fclose(f);
    return v;
}

// Compares `got` to golden/<name>.bin and prints PASS/FAIL with the max absolute difference.
bool check(const char* name, const float* got, float tol = 1e-3f) {
    std::vector<float> ref = read_bin(std::string("golden/") + name + ".bin");
    if (ref.empty()) { printf("[SKIP] %s (no golden file)\n", name); return false; }
    float maxd = 0;
    for (size_t i = 0; i < ref.size(); i++) maxd = std::fmax(maxd, std::fabs(got[i] - ref[i]));
    bool ok = maxd < tol;
    printf("[%s] %-22s max|diff| = %g\n", ok ? "PASS" : "FAIL", name, maxd);
    return ok;
}

// -------------------------------------------------------------- run state
struct RunState {
    std::vector<float> x, xb, xb2, q, k, v, att, hb, hb2, logits, kcache, vcache;
    RunState(const Model& m) {
        const Config& c = m.c;
        x.resize(c.dim); xb.resize(c.dim); xb2.resize(c.dim); q.resize(c.dim);
        k.resize(m.kv_dim); v.resize(m.kv_dim);
        att.resize(c.seq_len);
        hb.resize(c.hidden_dim); hb2.resize(c.hidden_dim);
        logits.resize(c.vocab_size);
        kcache.assign((size_t)c.n_layers * c.seq_len * m.kv_dim, 0.f);
        vcache.assign((size_t)c.n_layers * c.seq_len * m.kv_dim, 0.f);
    }
};

// ------------------------------------------------------------------- ops
// o = w * (x / sqrt(mean(x^2) + 1e-5)).  Must also work when o == x (in place).
void rmsnorm(float* o, const float* x, const float* w, int n) {
    float ss =0.0f;
    for(int i = 0; i<n; i++){
        ss+= x[i]*x[i];
    }
    float inv = 1.0f / sqrtf(ss/n + 1e-5f);
    for(int i = 0; i<n; i++){
        o[i] = w[i] * x[i] * inv;
    }
}

// out[i] = dot(W[i, :], x) for i in [0, d).  W is row-major (d x n).
void matvec(float* out, const float* x, const float* W, int n, int d) {
    #pragma omp parallel for
    for (int i = 0; i < d; i++) {
    float sum = 0.0f;
    for (int j = 0; j < n; j++) {
        sum += W[(size_t)i * n + j] * x[j];
    }
    out[i] = sum;
    }
}

// softmax in place over x[0..n). Subtract the max first for numerical stability.
void softmax(float* x, int n) {
    float mx = x[0];
for (int i = 1; i < n; i++) {
    if (x[i] > mx) mx = x[i];
}
float sum = 0.0f;
for (int i = 0; i < n; i++) {
    x[i] = expf(x[i] - mx);
    sum += x[i];
}
for (int i = 0; i < n; i++) {
    x[i] /= sum;
}
}

// Rotate consecutive pairs (v[i], v[i+1]) for i = 0,2,4,... inside every head.
//   head_dim = i % head_size;  freq = 1 / 10000^(head_dim / head_size);  angle = pos * freq
//   v[i]   = v0*cos - v1*sin
//   v[i+1] = v0*sin + v1*cos
void rope(float* vec, int len, int pos, int head_size) {
    for (int i = 0; i < len; i += 2) {
    int head_dim = i % head_size;
    float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
    float val = pos * freq;
    float fcr = cosf(val), fci = sinf(val);
    float v0 = vec[i], v1 = vec[i + 1];
    vec[i]     = v0 * fcr - v1 * fci;
    vec[i + 1] = v0 * fci + v1 * fcr;
}
}

// ---------------------------------------------------------------- forward
float* forward(const Model& m, RunState& s, int token, int pos) {
    const Config& c = m.c;
    const Weights& w = m.w;
    const int dim = c.dim, hs = m.head_size, kv_dim = m.kv_dim, hidden = c.hidden_dim;
    const int group = c.n_heads / c.n_kv_heads;

    memcpy(s.x.data(), w.tok_emb + (size_t)token * dim, dim * sizeof(float));
    if (g_verify && pos == 0) check("pos0_embed", s.x.data());

    for (int l = 0; l < c.n_layers; l++) {
        const float* rms_att = w.rms_att + (size_t)l * dim;
        const float* wq = w.wq + (size_t)l * dim * dim;
        const float* wk = w.wk + (size_t)l * kv_dim * dim;
        const float* wv = w.wv + (size_t)l * kv_dim * dim;
        const float* wo = w.wo + (size_t)l * dim * dim;
        const float* rms_ffn = w.rms_ffn + (size_t)l * dim;
        const float* w1 = w.w1 + (size_t)l * hidden * dim;
        const float* w2 = w.w2 + (size_t)l * dim * hidden;
        const float* w3 = w.w3 + (size_t)l * hidden * dim;
        float* kc = s.kcache.data() + (size_t)l * c.seq_len * kv_dim;  // [pos][kv_dim]
        float* vc = s.vcache.data() + (size_t)l * c.seq_len * kv_dim;

        // TODO 5: xb = rmsnorm(x, rms_att)
        rmsnorm(s.xb.data(), s.x.data(), rms_att, dim);
        // TODO 6: q = wq @ xb,  k = wk @ xb,  v = wv @ xb
        matvec(s.q.data(), s.xb.data(), wq, dim, dim);
        matvec(s.k.data(), s.xb.data(), wk, dim, kv_dim);
        matvec(s.v.data(), s.xb.data(), wv, dim, kv_dim);
        // TODO 7: rope(q), rope(k)
        rope(s.q.data(), dim, pos, hs);
        rope(s.k.data(), kv_dim, pos, hs);
        // TODO 8: copy k and v into kc/vc at row `pos`
        memcpy(kc + (size_t)pos * kv_dim, s.k.data(), kv_dim * sizeof(float));
        memcpy(vc + (size_t)pos * kv_dim, s.v.data(), kv_dim * sizeof(float));
        // TODO 9: attention. For each head h (kv head = h / group):
        //           scores[t] = dot(q_h, K[t]) / sqrt(hs)  for t in 0..pos
        //           softmax(scores);  out_h = sum_t scores[t] * V[t]  -> into s.xb2
        for (int h = 0; h < c.n_heads; h++) {
    int kvh = h / group;
    const float* qh = s.q.data() + h * hs;

    // scores against every cached key, positions 0..pos
    for (int t = 0; t <= pos; t++) {
        const float* kt = kc + (size_t)t * kv_dim + kvh * hs;
        float score = 0.0f;
        for (int i = 0; i < hs; i++) {
            score += qh[i] * kt[i];
        }
        s.att[t] = score / sqrtf((float)hs);
    }

    softmax(s.att.data(), pos + 1);

    // weighted sum of the cached values
    float* oh = s.xb2.data() + h * hs;
    for (int i = 0; i < hs; i++) {
        oh[i] = 0.0f;
    }
    for (int t = 0; t <= pos; t++) {
        const float* vt = vc + (size_t)t * kv_dim + kvh * hs;
        for (int i = 0; i < hs; i++) {
            oh[i] += s.att[t] * vt[i];
        }
    }
}
        // TODO 10: x += wo @ xb2
        matvec(s.xb.data(), s.xb2.data(), wo, dim, dim);
        for (int i = 0; i < dim; i++) {
            s.x[i] += s.xb[i];
        }
        if (g_verify && pos == 0 && l == 0) check("pos0_l0_after_attn", s.x.data());
        // TODO 11: xb = rmsnorm(x, rms_ffn)
        rmsnorm(s.xb.data(), s.x.data(), rms_ffn, dim);
        // TODO 12: hb = w1 @ xb;  hb2 = w3 @ xb;  hb = silu(hb) * hb2     (silu(a) = a / (1 + e^-a))
        matvec(s.hb.data(),  s.xb.data(), w1, dim, hidden);
        matvec(s.hb2.data(), s.xb.data(), w3, dim, hidden);
        for (int i = 0; i < hidden; i++) {
            float a = s.hb[i];
            s.hb[i] = (a / (1.0f + expf(-a))) * s.hb2[i];
        }
        // TODO 13: x += w2 @ hb
        matvec(s.xb.data(), s.hb.data(), w2, hidden, dim);
        for (int i = 0; i < dim; i++) {
            s.x[i] += s.xb[i];
        }
        if (g_verify && pos == 0 && l == 0) check("pos0_l0_after_ffn", s.x.data());
    }

    // TODO 14: x = rmsnorm(x, rms_final);  logits = wcls @ x
    rmsnorm(s.x.data(), s.x.data(), w.rms_final, dim);
    matvec(s.logits.data(), s.x.data(), w.wcls, dim, c.vocab_size);
    return s.logits.data();
}

// ------------------------------------------------------------------- main
// ------------------------------------------------------------- tokenizer
struct Tokenizer {
    std::vector<std::string> vocab;
    std::vector<float> scores;
    std::unordered_map<std::string, int> index;
};

bool load_tokenizer(const char* path, int vocab_size, Tokenizer& t) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror("tokenizer"); return false; }
    int max_len;
    if (fread(&max_len, sizeof(int), 1, f) != 1) return false;
    for (int i = 0; i < vocab_size; i++) {
        float score;
        int len;
        if (fread(&score, sizeof(float), 1, f) != 1) return false;
        if (fread(&len, sizeof(int), 1, f) != 1) return false;
        std::string piece(len, '\0');
        if (len > 0 && fread(&piece[0], 1, len, f) != (size_t)len) return false;
        t.vocab.push_back(piece);
        t.scores.push_back(score);
        t.index[piece] = i;
    }
    fclose(f);
    return true;
}

// number of bytes in the UTF-8 character that starts with byte c
int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xE) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

// Turn a token id into the text to print.
std::string decode_piece(const Tokenizer& t, int prev, int tok) {
    std::string p = t.vocab[tok];
    if (prev == 1 && !p.empty() && p[0] == ' ') p = p.substr(1);
unsigned int byte;
if (p.size() == 6 && sscanf(p.c_str(), "<0x%02X>", &byte) == 1) p = std::string(1, (char)byte);
    return p;
}

// Turn text into token ids (same algorithm as Tokenizer.encode in reference.py)
std::vector<int> encode(const Tokenizer& t, const std::string& text, bool bos) {
    if (ptoks.empty()) { fprintf(stderr, "encode() returned no tokens\n"); return 1; }
    std::vector<int> toks;
    if (bos) toks.push_back(1);
if (!text.empty()) toks.push_back(t.index.at(" "));

// split the text into characters and look each one up
for (size_t i = 0; i < text.size();) {
    int len = utf8_len((unsigned char)text[i]);
    std::string ch = text.substr(i, len);
    auto it = t.index.find(ch);
    if (it != t.index.end()) toks.push_back(it->second);
    else for (unsigned char b : ch) toks.push_back(b + 3);   // byte fallback
    i += len;
}

// repeatedly merge the best-scoring adjacent pair
while (true) {
    float best_score = -1e10f;
    int best_i = -1, best_id = -1;
    for (size_t i = 0; i + 1 < toks.size(); i++) {
        auto it = t.index.find(t.vocab[toks[i]] + t.vocab[toks[i + 1]]);
        if (it != t.index.end() && t.scores[it->second] > best_score) {
            best_score = t.scores[it->second];
            best_i = (int)i;
            best_id = it->second;
        }
    }
    if (best_i == -1) break;
    toks[best_i] = best_id;
    toks.erase(toks.begin() + best_i + 1);
}
    return toks;
}
std::vector<int> read_line_ints(FILE* f) {
    std::vector<int> v;
    char buf[1 << 16];
    if (!fgets(buf, sizeof buf, f)) return v;
    char* p = buf;
    char* end;
    for (long x = strtol(p, &end, 10); end != p; x = strtol(p, &end, 10)) { v.push_back((int)x); p = end; }
    return v;
}

int main(int argc, char** argv) {
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(4);
    if (argc < 2) { fprintf(stderr, "usage: %s model.bin\n", argv[0]); return 1; }
    Model m;
    if (!load_model(argv[1], m)) return 1;
    printf("dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d\n", m.c.dim,
           m.c.hidden_dim, m.c.n_layers, m.c.n_heads, m.c.n_kv_heads, m.c.vocab_size, m.c.seq_len);
        // text mode:  ./engine model.bin tokenizer.bin "prompt" [steps]
    if (argc >= 4) {
        Tokenizer tok;
        if (!load_tokenizer(argv[2], m.c.vocab_size, tok)) return 1;
        std::vector<int> ptoks = encode(tok, argv[3], true);
        int steps = argc > 4 ? atoi(argv[4]) : 100;
        if (steps > m.c.seq_len) steps = m.c.seq_len;
        RunState g(m);
        int token = ptoks[0];
        auto t0 = std::chrono::steady_clock::now();
        int done = 0;
        for (int pos = 0; pos < steps; pos++) {
            float* logits = forward(m, g, token, pos);
            int next;
            if (pos + 1 < (int)ptoks.size()) {
                next = ptoks[pos + 1];
            } else {
                next = 0;
                for (int i = 1; i < m.c.vocab_size; i++)
                    if (logits[i] > logits[next]) next = i;
            }
            done++;
            if (next == 1) break;
            std::string piece = decode_piece(tok, token, next);
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
            token = next;
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("\n\n[%d tokens in %.3fs = %.1f tok/s]\n", done, secs, done / secs);
        return 0;
    }

    g_verify = true;
    
    FILE* f = fopen("golden/tokens.txt", "r");
    if (!f) { fprintf(stderr, "run reference.py first (golden/tokens.txt missing)\n"); return 1; }
    std::vector<int> prompt = read_line_ints(f), gen = read_line_ints(f);
    fclose(f);
    // token fed at pos 0 is the BOS; at pos p it is the token generated at pos p-1
    std::vector<int> input = {prompt[0]};
    input.insert(input.end(), gen.begin(), gen.end());

    RunState s(m);
    int fails = 0, n_test = 8;
    for (int pos = 0; pos < n_test && pos < (int)input.size(); pos++) {
        float* logits = forward(m, s, input[pos], pos);
        char name[32];
        snprintf(name, sizeof name, "logits_pos%d", pos);
        if (!check(name, logits)) fails++;
    }
    // greedy generation: token ids must match what reference.py generated
{
    RunState g(m);
    int token = prompt[0], mismatches = 0, steps = (int)gen.size();
    if (steps > m.c.seq_len) steps = m.c.seq_len;
    auto t0 = std::chrono::steady_clock::now();
    for (int pos = 0; pos < steps; pos++) {
        float* logits = forward(m, g, token, pos);
        int next;
        if (pos + 1 < (int)prompt.size()) {
            next = prompt[pos + 1];          // still feeding the prompt
        } else {
            next = 0;                        // argmax over the logits
            for (int i = 1; i < m.c.vocab_size; i++)
                if (logits[i] > logits[next]) next = i;
        }
        if (next != gen[pos]) mismatches++;
        token = next;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("generated %d tokens in %.3fs = %.1f tok/s, %d mismatches vs golden\n",
           steps, secs, steps / secs, mismatches);
    if (mismatches) fails++;
}
    printf(fails ? "\n%d check(s) failed\n" : "\nALL GOOD: matches the NumPy reference\n", fails);
    return fails != 0;
}