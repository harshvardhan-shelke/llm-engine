# llm-engine

A Llama-architecture LLM inference engine written from scratch in C++.

## Status

- [x] NumPy reference forward pass
- [x] C++ fp32 forward pass, matches reference
- [x] Greedy generation + tokens/sec timer
- [ ] C++ tokenizer
- [ ] OpenMP multithreading
- [ ] AVX2 SIMD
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
| + -ffast-math | ? |