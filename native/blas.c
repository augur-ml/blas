#include "march_ffi.h"
#include <limits.h>
#include <stdbool.h>
#include <string.h>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

static march_value blas_error(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

static march_value matmul_f32(march_value a, march_value b,
                             int64_t m, int64_t k, int64_t n,
                             bool transposed_lhs, bool transposed_rhs) {
    if (m < 0 || k < 0 || n < 0 || m > INT_MAX || k > INT_MAX || n > INT_MAX) {
        return blas_error("BLAS dimensions must fit in a nonnegative C int");
    }
    march_f32_slice lhs = march_f32_arr_borrow(a);
    march_f32_slice rhs = march_f32_arr_borrow(b);
    if (lhs.len != m * k || rhs.len != k * n) {
        return blas_error("BLAS dimensions do not match the input lengths");
    }

    float *output;
    int64_t len = m * n;
    march_value result = march_f32_arr_alloc(len, &output);
    if (result == 0) return blas_error("BLAS output array is too large");
    if (len == 0) return march_ok(result);
    if (k == 0) {
        memset(output, 0, (size_t)len * sizeof(*output));
    } else {
        cblas_sgemm(CblasRowMajor, transposed_lhs ? CblasTrans : CblasNoTrans,
                    transposed_rhs ? CblasTrans : CblasNoTrans,
                    (int)m, (int)n, (int)k,
                    1.0f, lhs.ptr, (int)(transposed_lhs ? m : k),
                    rhs.ptr, (int)(transposed_rhs ? k : n),
                    0.0f, output, (int)n);
    }
    return march_ok(result);
}

/* Row-major (m by k) × (k by n), producing a fresh (m by n) array. */
march_value march_blas_matmul_f32(march_value a, march_value b,
                                int64_t m, int64_t k, int64_t n) {
    return matmul_f32(a, b, m, k, n, false, false);
}

/* The right operand is stored as an (n by k) matrix. */
march_value march_blas_matmul_transposed_rhs_f32(march_value a, march_value b,
                                               int64_t m, int64_t k, int64_t n) {
    return matmul_f32(a, b, m, k, n, false, true);
}

/* The left operand is stored as a (k by m) matrix. */
march_value march_blas_matmul_transposed_lhs_f32(march_value a, march_value b,
                                               int64_t m, int64_t k, int64_t n) {
    return matmul_f32(a, b, m, k, n, true, false);
}

/* Separate symbol for measuring direct calls to the same kernel. */
march_value march_blas_matmul_f32_direct(march_value a, march_value b,
                                       int64_t m, int64_t k, int64_t n) {
    return march_blas_matmul_f32(a, b, m, k, n);
}
