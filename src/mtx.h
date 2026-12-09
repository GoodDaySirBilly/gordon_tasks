#pragma once

float *mtx_alloc (int n);
void mtx_free (int n, float *mtx);

void mtx_random (int n, float *mtx);

float mtx_compare (int n, float *src1, float *src2);

void mtx_mul_ref (
    int n,
    float *restrict res,
    const float *restrict src1,
    const float *restrict src2
);
void mtx_mul_fast (
    int n,
    float *restrict res,
    const float *restrict src1,
    const float *restrict src2
);
void mtx_mul_super_fast(
    int n,
    float *restrict res,
    const float *restrict src1,
    const float *restrict src2
);