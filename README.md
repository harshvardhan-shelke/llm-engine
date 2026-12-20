# llm-engine

A Llama-architecture LLM inference engine written from scratch in C++.

## Usage

```bash
cmake -S . -B build && cmake --build build
./build/engine stories15M.bin tokenizer.bin "Once upon a time" 100
```

Models: [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas) (llama2.c format),
tokenizer from [llama2.c](https://github.com/karpathy/llama2.c).

## Status

- [x] NumPy reference forward pass
- [x] C++ fp32 forward pass, matches reference
- [x] Greedy generation + tokens/sec timer
- [x] OpenMP multithreading
- [x] C++ tokenizer (BPE) and text prompt mode
- [x] Larger models (42M, 110M)
- [ ] int8 quantization
- [ ] TinyLlama-1.1B
- [ ] Benchmark vs llama.cpp

## Benchmarks

Model: stories15M, fp32. Machine: Ryzen 5 5600H laptop, WSL2.
Median of 3 warm runs, 100 tokens.

| Version | tok/s |
|---|---|
| Baseline, -O2, 1 thread | 79 |
| -O3 -march=native | 83.5 |
| + -ffast-math | 372 |
| + OpenMP (4 threads) | 661 |

Note: `-ffast-math` lets the compiler reorder floating-point math (this is what allows SIMD
on the dot products). It trades strict floating-point accuracy and special-value handling
for speed. Output was verified to match the NumPy reference (logits diff < 1e-3) and
generate identical tokens (0 mismatches).

### Thread scaling (stories15M)

| Threads | tok/s |
|---|---|
| 1 | 365 |
| 2 | 548 |
| 4 | 661 |
| 6 | 585 |
| 12 | 301 |

Scaling flattens at about 4 threads (memory bandwidth) and drops at 12, where thread
start-up and synchronization costs outweigh the work in the model's small matrix multiplies.

### Model size scaling (fp32)

| Model | Size | 1 thread (tok/s) | 4 threads (tok/s) | Speedup | Weight traffic at 4 threads |
|---|---|---|---|---|---|
| stories15M | 61 MB | 317 | 619 | 1.95x | ~38 GB/s |
| stories42M | 168 MB | 114 | 225 | 1.96x | ~38 GB/s |
| stories110M | 438 MB | 34 | 76 | 2.24x | ~33 GB/s |

Every token reads all the weights once, so tok/s × model size is the memory traffic. At 4 threads
all three models land at roughly 33-38 GB/s, which is about what this laptop's dual-channel DDR4
can deliver. The engine is memory-bandwidth bound, so the next step is reading fewer bytes per
weight: int8 quantization.