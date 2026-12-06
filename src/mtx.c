#include "mtx.h"

#include <math.h>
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

#define MTX_FLOAT_DELTA 1e-3f
float mtx_compare(int n, float *src1, float *src2) {
    // -1 - error, 0 - equal, 1 - not equal
    if (n <= 0 || src1 == NULL || src2 == NULL) return -1.f;

    size_t total = (size_t)n * (size_t)n;
    for (size_t i = 0; i < total; i++) {
        if (fabsf(src1[i] - src2[i]) > MTX_FLOAT_DELTA) {
            return 1.f;
        }
    }

    return 0.f;
}

void mtx_mul_ref(int n, float *res, float *src1, float *src2) {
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

void mtx_mul_fast(int n, float *res, float *src1, float *src2) {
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