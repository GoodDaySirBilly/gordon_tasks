#include "mtx.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float *mtx_alloc(int n) {
    // n - side of square matrix
    if (n <= 0) return NULL;
    float *mtx = (float *)calloc((size_t)n * (size_t)n, sizeof(float));
    if (mtx == NULL) perror("calloc failed");
    return mtx;
}

void mtx_free(int n, float *mtx) {
    (void)n;
    free(mtx);
}

void mtx_random(int n, float *mtx) {
    // use before srand((unsigned int)time(NULL)); with #include <time.h>
    if (n <= 0 || mtx == NULL) return;
    size_t total = (size_t)n * (size_t)n;
    for (size_t i = 0; i < total; i++) {
        mtx[i] = (float)rand() / (float)RAND_MAX;
    }
}

// IEEE-754 binary32 on the target x86-64 CPU. Inspect the exponent as
// integer bits so NaN/Inf checks also work under -ffast-math.
_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "IEEE-754 binary32 float required");

static int mtx_is_finite(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

#define MTX_ATOL 1e-5f
#define MTX_RTOL 1e-5f
float mtx_compare(int n, float *src1, float *src2) {
    // -1 - error, 0 - equal, 1 - not equal
    if (n <= 0 || src1 == NULL || src2 == NULL) return -1.f;

    size_t total = (size_t)n * (size_t)n;
    for (size_t i = 0; i < total; i++) {
        const float a = src1[i];
        const float b = src2[i];

        if (!mtx_is_finite(a) || !mtx_is_finite(b)) {
            return 1.f;
        }

        const float tolerance = MTX_ATOL + MTX_RTOL * fmaxf(fabsf(a), fabsf(b));
        if (fabsf(a - b) > tolerance) {
            return 1.f;
        }
    }

    return 0.f;
}

void mtx_mul_ref(
    int n,
    float *restrict res,
    const float *restrict src1,
    const float *restrict src2
) {
    if (n <= 0 || res == NULL || src1 == NULL || src2 == NULL) {
        return;
    }

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) {
                sum += src1[i * n + k] * src2[k * n + j];
            }
            res[i * n + j] = sum;
        }
    }
}

void mtx_mul_fast(
    int n,
    float *restrict res,
    const float *restrict src1,
    const float *restrict src2
) {
    if (n <= 0 || res == NULL || src1 == NULL || src2 == NULL) {
        return;
    }

    memset(res, 0, (size_t)n * (size_t)n * sizeof(float));

    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            float a = src1[i * n + k];
            for (int j = 0; j < n; j++) {
                res[i * n + j] += a * src2[k * n + j];
            }
        }
    }
}

#define BI 32
#define BK 64
#define BJ 256

#define MIN(a, b) ((a) < (b) ? (a) : (b))

void mtx_mul_super_fast(
    int n,
    float *restrict res,
    const float *restrict src1,
    const float *restrict src2
) {
    if (n <= 0 || !res || !src1 || !src2) {
        return;
    }

    memset(res, 0, (size_t)n * n * sizeof(float));

    for (int ii = 0; ii < n; ii += BI) {
        int i_end = MIN(ii + BI, n);

        for (int jj = 0; jj < n; jj += BJ) {
            int j_end = MIN(jj + BJ, n);

            for (int kk = 0; kk < n; kk += BK) {
                int k_end = MIN(kk + BK, n);

                for (int i = ii; i < i_end; i++) {
                    float *c_row = res + (size_t)i * n;
                    const float *a_row = src1 + (size_t)i * n;

                    for (int k = kk; k < k_end; k++) {
                        const float a = a_row[k];
                        const float *b_row =
                            src2 + (size_t)k * n;

                        for (int j = jj; j < j_end; j++) {
                            c_row[j] += a * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
