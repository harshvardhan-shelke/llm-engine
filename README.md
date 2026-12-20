# llm-engine

A Llama-architecture LLM inference engine written from scratch in C++.

## Status

- [x] NumPy reference forward pass
- [x] C++ fp32 forward pass, matches reference
- [x] Greedy generation + tokens/sec timer
- [x] OpenMP multithreading
- [ ] C++ tokenizer
- [ ] AVX2 SIMD (hand-written)
- [ ] int8 quantization
- [ ] Bigger model (TinyLlama / Qwen)
- [ ] Benchmark vs llama.cpp

## Benchmarks

Model: stories15M, fp32. Machine: Ryzen 5 5600H laptop, WSL2.
Median of 3 warm runs, 100 tokens.

| Version | tok/s |
|---|---|
| Baseline, -O2, 1 thread | 79 |
| -O3 -march=native | 83.5 |
| + -ffast-math | 372 |
| + OpenMP (4 threads) | 637 |

Note: `-ffast-math` lets the compiler reorder floating-point math (this is what allows SIMD
on the dot products). It trades strict floating-point accuracy and special-value handling
for speed. Output was verified to match the NumPy reference (logits diff < 1e-3) and
generate identical tokens (0 mismatches).

### Thread scaling (stories15M)

| Threads | tok/s |
|---|---|
| 1 | 365 |
| 2 | 548 |
| 4 | 637 |
| 6 | 585 |
| 12 | 301 |

Scaling flattens at about 4 threads (memory bandwidth) and drops at 12, where thread
start-up and synchronization costs outweigh the work in the model's small matrix multiplies.