# blas

`Blas.matmul_f32(a, b, m, k, n)` multiplies contiguous row-major
`NativeF32Arr` matrices of shapes `m × k` and `k × n`. It returns a fresh
`m × n` array in `Ok` and reports invalid dimensions or lengths in `Err`.
The native shim borrows the inputs and lets CBLAS write directly into the
March result array.

`Blas.matmul_transposed_lhs_f32` reads the left operand in `k × m` order.
`Blas.matmul_transposed_rhs_f32` reads the right operand in `n × k` order.
`Blas.dimension_fits` checks the CBLAS dimension range, and
`Blas.matrix_extent_fits` proves that two accepted dimensions have a product
that fits in a March `Int`.

The library needs Forge with OS-specific `[[ffi]]` tables and a March toolchain
with the `march_f32_arr_borrow` and `march_f32_arr_alloc` C FFI helpers from
[March PR #1347][ffi]. It uses compiled native FFI and the `Ffi`, `IO.Foreign`,
and `IO.Foreign.Blocking` module capabilities.

[ffi]: https://github.com/march-language/march/pull/1347

Forge selects Accelerate on macOS and OpenBLAS on Linux from the same
manifest. On Ubuntu, install `libopenblas-dev` before running the tests. A
nonstandard OpenBLAS installation may need the include and library flags
from `pkg-config --cflags --libs openblas`.

The same manifest passed the test suite on macOS ARM64 and Ubuntu 24.04 ARM64.

```sh
forge test
```

For a local consumer, add these entries to its `forge.toml`.
This example assumes the application and `blas` are sibling directories.

```toml
[deps]
blas = { path = "../blas", grant = ["IO.Foreign"] }

[[ffi]]
sources = ["../blas/native/blas.c"]

[[ffi]]
os = "macos"
link = ["-framework Accelerate"]

[[ffi]]
os = "linux"
link = ["-lopenblas"]
```

[MiniLM projection and attention benchmarks](bench/README.md) compare direct
and blocking calls on Accelerate and OpenBLAS.
