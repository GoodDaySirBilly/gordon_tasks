#define _POSIX_C_SOURCE 199309L

#include "mtx.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef void (*mtx_mul_fn)(int n, float *res, float *src1, float *src2);

typedef struct {
    double mean_ms;
    double std_ms;
} bench_stats_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int run_unit_tests(void) {
    printf("=== Running Unit Tests ===\n");

    if (mtx_alloc(0) != NULL || mtx_alloc(-5) != NULL) {
        fprintf(stderr, "[FAIL] mtx_alloc invalid size check\n");
        return 0;
    }
    if (mtx_compare(0, NULL, NULL) != -1.f) {
        fprintf(stderr, "[FAIL] mtx_compare NULL check\n");
        return 0;
    }

    // A = [1 2; 3 4], B = [5 6; 7 8] => A*B = [19 22; 43 50]
    int n = 2;
    float *a = mtx_alloc(n);
    float *b = mtx_alloc(n);
    float *c_ref = mtx_alloc(n);
    float *c_fast = mtx_alloc(n);
    float *expected = mtx_alloc(n);

    if (!a || !b || !c_ref || !c_fast || !expected) {
        fprintf(stderr, "[FAIL] allocation in unit test\n");
        return 0;
    }

    a[0] = 1.f; a[1] = 2.f; a[2] = 3.f; a[3] = 4.f;
    b[0] = 5.f; b[1] = 6.f; b[2] = 7.f; b[3] = 8.f;
    expected[0] = 19.f; expected[1] = 22.f; expected[2] = 43.f; expected[3] = 50.f;

    mtx_mul_ref(n, c_ref, a, b);
    mtx_mul_fast(n, c_fast, a, b);

    if (mtx_compare(n, c_ref, expected) != 0.f) {
        fprintf(stderr, "[FAIL] mtx_mul_ref 2x2 result mismatch\n");
        return 0;
    }
    if (mtx_compare(n, c_fast, expected) != 0.f) {
        fprintf(stderr, "[FAIL] mtx_mul_fast 2x2 result mismatch\n");
        return 0;
    }

    c_fast[0] += 0.1f;
    if (mtx_compare(n, c_ref, c_fast) != 1.f) {
        fprintf(stderr, "[FAIL] mtx_compare did not detect mismatch\n");
        return 0;
    }

    mtx_free(n, a);
    mtx_free(n, b);
    mtx_free(n, c_ref);
    mtx_free(n, c_fast);
    mtx_free(n, expected);

    printf("[OK] All unit tests passed!\n\n");
    return 1;
}

static bench_stats_t benchmark_fn(
    mtx_mul_fn fn, int n, float *res, float *a, float *b,
    int warmup_runs, int measure_runs
) {
    for (int w = 0; w < warmup_runs; w++) {
        fn(n, res, a, b);
    }

    double *times = malloc((size_t)measure_runs * sizeof(double));
    double sum = 0.0;

    for (int r = 0; r < measure_runs; r++) {
        double t0 = now_ms();
        fn(n, res, a, b);
        double t1 = now_ms();
        times[r] = t1 - t0;
        sum += times[r];
    }

    double mean = sum / measure_runs;

    double sq_diff_sum = 0.0;
    for (int r = 0; r < measure_runs; r++) {
        double diff = times[r] - mean;
        sq_diff_sum += diff * diff;
    }
    double std = (measure_runs > 1) ? sqrt(sq_diff_sum / (measure_runs - 1)) : 0.0;

    free(times);

    bench_stats_t stats = {mean, std};
    return stats;
}

int main(void) {
    srand((unsigned int)time(NULL));

    if (!run_unit_tests()) {
        return 1;
    }

    const int sizes[] = {128, 256, 512, 1024};
    const int num_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    const int warmup_runs = 3;
    const int measure_runs = 10;

    printf("=== Benchmark (warmup = %d, runs = %d) ===\n", warmup_runs, measure_runs);
    printf("+-------+---------------+---------------+---------------+---------------+---------+\n");
    printf("|   N   | Ref Mean (ms) | Ref Std (ms)  | Fast Mean(ms) | Fast Std (ms) | Speedup |\n");
    printf("+-------+---------------+---------------+---------------+---------------+---------+\n");

    for (int s = 0; s < num_sizes; s++) {
        int n = sizes[s];
        float *a = mtx_alloc(n);
        float *b = mtx_alloc(n);
        float *c_ref = mtx_alloc(n);
        float *c_fast = mtx_alloc(n);

        if (!a || !b || !c_ref || !c_fast) {
            fprintf(stderr, "Memory allocation failed for N=%d\n", n);
            mtx_free(n, a);
            mtx_free(n, b);
            mtx_free(n, c_ref);
            mtx_free(n, c_fast);
            return 1;
        }

        mtx_random(n, a);
        mtx_random(n, b);

        bench_stats_t ref_stats = benchmark_fn(mtx_mul_ref, n, c_ref, a, b, warmup_runs, measure_runs);
        bench_stats_t fast_stats = benchmark_fn(mtx_mul_fast, n, c_fast, a, b, warmup_runs, measure_runs);

        if (mtx_compare(n, c_ref, c_fast) != 0.f) {
            printf("| %5d | MISMATCH! Results differ beyond delta!                                  |\n", n);
        } else {
            double speedup = ref_stats.mean_ms / fast_stats.mean_ms;
            printf("| %5d | %13.3f | %13.3f | %13.3f | %13.3f | %6.2fx |\n",
                   n,
                   ref_stats.mean_ms,
                   ref_stats.std_ms,
                   fast_stats.mean_ms,
                   fast_stats.std_ms,
                   speedup);
        }

        mtx_free(n, a);
        mtx_free(n, b);
        mtx_free(n, c_ref);
        mtx_free(n, c_fast);
    }

    printf("+-------+---------------+---------------+---------------+---------------+---------+\n");
    return 0;
}
