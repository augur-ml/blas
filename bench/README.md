# MiniLM matrix multiplication benchmark

MiniLM-L6-v2 has hidden width 384, twelve attention heads of width 32, and a
feed-forward intermediate width of 1536. The benchmark uses those dimensions
at representative sequence lengths. [MiniLM model configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/raw/main/config.json)

Run with the March and Forge builds required by the package.

```sh
# macOS
VECLIB_MAXIMUM_THREADS=1 forge bench minilm_matmul

# Linux
OPENBLAS_NUM_THREADS=1 forge bench minilm_matmul
```

The benchmark reuses the inputs, warms both paths, and runs two timed batches
per path in direct, blocking, blocking, direct order. Each call allocates the
output and reads one value for the checksum. Values are median microseconds
per call with one sequential caller and one backend thread. Compare direct
and blocking within each environment. The Linux run used an ARM64 Docker
container on the same Apple M3 Max host.

| Workload | Shape (m × k × n) | Accelerate direct | Accelerate blocking | OpenBLAS direct | OpenBLAS blocking |
|---|---:|---:|---:|---:|---:|
| Small-call control | 1 × 32 × 32 | 0.067 | 3.84 | 0.183 | 15.4 |
| Projection | 1 × 384 × 384 | 3.05 | 9.6 | 27.7 | 45.9 |
| Attention scores | 32 × 32 × 32 | 0.533 | 6.68 | 0.95 | 18.1 |
| Attention scores | 128 × 32 × 128 | 3.6 | 10.1 | 12.4 | 31.4 |
| Attention values | 128 × 128 × 32 | 2.2 | 8.15 | 12.5 | 28.9 |
| Projection | 32 × 384 × 384 | 8.25 | 14.9 | 136 | 161 |
| Projection | 128 × 384 × 384 | 29.7 | 39.3 | 472 | 498 |
| FFN expansion | 128 × 384 × 1536 | 122 | 140 | 1,540 | 1,640 |

Dispatch overhead is most visible on small calls. For the largest shapes it
is a smaller share of total call time. The CPU tensor library keeps the
blocking path so GEMM can yield the scheduler worker. The benchmark measures
call latency. A direct-call threshold needs measurements of scheduler
responsiveness under concurrent workloads.
