#define _POSIX_C_SOURCE 199309L

#include "mtx.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

typedef void (*mtx_mul_fn)(
    int n, float *res, const float *src1, const float *src2
);

typedef struct {
    double mean_ms;
    double std_ms;
} bench_stats_t;

static double now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int test_small(void) {
    float a[] = {1.f, 2.f, 3.f, 4.f};
    float b[] = {5.f, 6.f, 7.f, 8.f};
    float expected[] = {19.f, 22.f, 43.f, 50.f};
    float c[4] = {0};
    const mtx_mul_fn methods[] = {
        mtx_mul_ref, mtx_mul_fast, mtx_mul_super_fast
    };

    const char *names[] = {"Ref", "Fast", "Super"};
    for (size_t i = 0; i < ARRAY_LEN(methods); ++i) {
        // Repeated calls must overwrite, not accumulate, the result.
        for (int repeat = 0; repeat < 2; ++repeat) {
            methods[i](2, c, a, b);
            if (mtx_compare(2, c, expected) != 0.f) {
                fprintf(stderr, "[FAIL] %s 2x2, call %d: got [%g, %g, %g, %g]\n",
                        names[i], repeat + 1, c[0], c[1], c[2], c[3]);
                return 0;
            }
        }
    }

    c[0] += 0.1f;
    if (mtx_compare(2, c, expected) != 1.f) {
        fprintf(stderr, "[FAIL] Comparison: finite mismatch\n");
        return 0;
    }
    c[0] = NAN;
    if (mtx_compare(2, c, expected) != 1.f ||
        mtx_compare(2, expected, c) != 1.f ||
        mtx_compare(2, c, c) != 1.f) {
        fprintf(stderr, "[FAIL] Comparison: NaN not rejected\n");
        return 0;
    }
    c[0] = INFINITY;
    if (mtx_compare(2, c, expected) != 1.f ||
        mtx_compare(2, expected, c) != 1.f ||
        mtx_compare(2, c, c) != 1.f) {
        fprintf(stderr, "[FAIL] Comparison: Inf not rejected\n");
        return 0;
    }
    c[0] = -INFINITY;
    if (mtx_compare(2, c, expected) != 1.f) {
        fprintf(stderr, "[FAIL] Comparison: -Inf not rejected\n");
        return 0;
    }
    return 1;
}

static int test_size(int n) {
    float *a = mtx_alloc(n);
    float *b = mtx_alloc(n);
    float *ref = mtx_alloc(n);
    float *fast = mtx_alloc(n);
    float *super = mtx_alloc(n);
    int ok = 0;

    if (a && b && ref && fast && super) {
        mtx_random(n, a);
        mtx_random(n, b);
        mtx_mul_ref(n, ref, a, b);
        mtx_mul_fast(n, fast, a, b);
        mtx_mul_super_fast(n, super, a, b);
        const int fast_ok = mtx_compare(n, ref, fast) == 0.f;
        const int super_ok = mtx_compare(n, ref, super) == 0.f;
        if (!fast_ok) fprintf(stderr, "[FAIL] Ref vs Fast N=%d\n", n);
        if (!super_ok) fprintf(stderr, "[FAIL] Ref vs Super N=%d\n", n);
        ok = fast_ok && super_ok;
    } else {
        fprintf(stderr, "[FAIL] Allocation in unit test N=%d\n", n);
    }

    mtx_free(n, a);
    mtx_free(n, b);
    mtx_free(n, ref);
    mtx_free(n, fast);
    mtx_free(n, super);
    return ok;
}

static int run_unit_tests(void) {
    printf("=== Running Unit Tests ===\n");

    fflush(stdout);
    if (mtx_alloc(0) != NULL || mtx_alloc(-5) != NULL) {
        fprintf(stderr, "[FAIL] Allocation: invalid size\n");
        return 0;
    }
    if (mtx_compare(0, NULL, NULL) != -1.f) {
        fprintf(stderr, "[FAIL] Comparison: invalid arguments\n");
        return 0;
    }
    if (!test_small()) return 0;

    // Check both sides of tile boundaries (BI=32, BK=64, BJ=256).
    const int sizes[] = {1, 31, 32, 33, 63, 64, 65, 255, 256, 257};
    for (size_t i = 0; i < ARRAY_LEN(sizes); ++i) {
        if (!test_size(sizes[i])) {
            fprintf(stderr, "[FAIL] Matrix test N=%d\n", sizes[i]);
            return 0;
        }
    }

    printf("[OK] All unit tests passed!\n\n");
    return 1;
}

static bench_stats_t benchmark_fn(
    mtx_mul_fn fn, int n, float *res, const float *a, const float *b,
    int warmup_runs, int measure_runs
) {
    for (int w = 0; w < warmup_runs; ++w) {
        fn(n, res, a, b);
    }

    // Welford's algorithm: mean and sample standard deviation.
    double mean = 0.0;
    double m2 = 0.0;
    for (int r = 0; r < measure_runs; ++r) {
        const double t0 = now_ms();
        fn(n, res, a, b);
        const double elapsed = now_ms() - t0;
        const double delta = elapsed - mean;
        mean += delta / (r + 1);
        m2 += delta * (elapsed - mean);
    }

    const double std = measure_runs > 1
        ? sqrt(m2 / (measure_runs - 1)) : 0.0;
    return (bench_stats_t){mean, std};
}

static double gflops(int n, double ms) {
    return 2.0 * n * n * n / (ms * 1e6);
}

// Independent, sampled double-precision check when full Ref is skipped.
static int check_samples(int n, const float *a, const float *b,
                         const float *fast, const float *super) {
    const int samples = 32;
    for (int s = 0; s < samples; ++s) {
        const int i = s * (n - 1) / (samples - 1);
        const int j = ((s * 13) % samples) * (n - 1) / (samples - 1);
        const size_t pos = (size_t)i * n + j;
        double expected = 0.0;
        for (int k = 0; k < n; ++k) {
            expected += (double)a[(size_t)i * n + k] * b[(size_t)k * n + j];
        }
        const double tolerance = 1e-5 + 2e-5 * fabs(expected);
        // The full mtx_compare has already rejected non-finite results.
        if (fabs(fast[pos] - expected) > tolerance ||
            fabs(super[pos] - expected) > tolerance) {
            fprintf(stderr,
                    "[FAIL] Double check N=%d, C[%d,%d]: expected %.9g, "
                    "Fast %.9g, Super %.9g, tolerance %.9g\n",
                    n, i, j, expected, (double)fast[pos], (double)super[pos], tolerance);
            return 0;
        }
    }
    return 1;
}

static int benchmark_size(int n) {
    const int use_ref = n <= 1040;
    const int warmup_runs = n > 2048 ? 1 : 3;
    const int measure_runs = n > 2048 ? 3 : 10;
    // Ref is much slower; use a single measurement above N=512.
    const int ref_runs = n <= 512 ? measure_runs : 1;
    const int ref_warmup = n <= 512 ? warmup_runs : 0;
    float *a = mtx_alloc(n);
    float *b = mtx_alloc(n);
    float *ref = use_ref ? mtx_alloc(n) : NULL;
    float *fast = mtx_alloc(n);
    float *super = mtx_alloc(n);
    int ok = 0;

    if (!a || !b || !fast || !super || (use_ref && !ref)) {
        fprintf(stderr, "[FAIL] Allocation N=%d\n", n);
        goto cleanup;
    }

    mtx_random(n, a);
    mtx_random(n, b);
    bench_stats_t ref_stats = {0.0, 0.0};
    if (use_ref) {
        ref_stats = benchmark_fn(mtx_mul_ref, n, ref, a, b,
                                 ref_warmup, ref_runs);
    }
    const bench_stats_t fast_stats = benchmark_fn(
        mtx_mul_fast, n, fast, a, b, warmup_runs, measure_runs);
    const bench_stats_t super_stats = benchmark_fn(
        mtx_mul_super_fast, n, super, a, b, warmup_runs, measure_runs);

    if (mtx_compare(n, fast, super) != 0.f) {
        fprintf(stderr, "[FAIL] Fast vs Super N=%d\n", n);
        goto cleanup;
    }
    if (use_ref && mtx_compare(n, ref, fast) != 0.f) {
        fprintf(stderr, "[FAIL] Ref vs Fast N=%d\n", n);
        goto cleanup;
    }
    if (use_ref && mtx_compare(n, ref, super) != 0.f) {
        fprintf(stderr, "[FAIL] Ref vs Super N=%d\n", n);
        goto cleanup;
    }
    if (!check_samples(n, a, b, fast, super)) goto cleanup;

    printf("%5d %5d ", n, measure_runs);
    if (use_ref) {
        printf("%11.3f ", ref_stats.mean_ms);
    } else {
        printf("%11s ", "-");
    }
    printf("%11.3f %10.3f %11.3f %10.3f ",
           fast_stats.mean_ms, fast_stats.std_ms,
           super_stats.mean_ms, super_stats.std_ms);
    if (use_ref) {
        printf("%9.2fx %9.2fx ",
               ref_stats.mean_ms / fast_stats.mean_ms,
               ref_stats.mean_ms / super_stats.mean_ms);
    } else {
        printf("%10s %10s ", "-", "-");
    }
    printf("%9.2fx %11.2f %12.2f\n",
           fast_stats.mean_ms / super_stats.mean_ms,
           gflops(n, fast_stats.mean_ms), gflops(n, super_stats.mean_ms));
    fflush(stdout);
    ok = 1;

cleanup:
    mtx_free(n, a);
    mtx_free(n, b);
    mtx_free(n, ref);
    mtx_free(n, fast);
    mtx_free(n, super);
    return ok;
}

int main(int argc, char **argv) {
    int test_only = 0;
    if (argc == 2 && strcmp(argv[1], "--test-only") == 0) {
        test_only = 1;
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [--test-only]\n", argv[0]);
        return EXIT_FAILURE;
    }

    srand(42);
    if (!run_unit_tests()) return EXIT_FAILURE;
    if (test_only) return EXIT_SUCCESS;
    if (freopen("benchmark.txt", "w", stdout) == NULL) {
        perror("benchmark.txt");
        return EXIT_FAILURE;
    }

    srand(42); // Benchmark data independent of unit-test RNG usage.
    const int sizes[] = {128, 256, 512, 1008, 1024, 1040, 1536, 2048, 3072, 4096};
    printf("=== Benchmark ===\n");
    printf("Fast/Super: 3 warmups, 10 runs; N>2048: 1 warmup, 3 runs.\n");
    printf("Ref: same as Fast up to N=512; 1 run up to N=1040; skipped above.\n");
    printf("Validation: Fast/Super, full Ref where enabled, and 32 double samples.\n\n");
    printf("%5s %5s %11s %11s %10s %11s %10s %10s %10s %10s %11s %12s\n",
           "N", "Runs", "Ref(ms)", "Fast(ms)", "FastStd", "Super(ms)", "SuperStd",
           "Fast/Ref", "Super/Ref", "Super/Fast", "Fast GFLOPS", "Super GFLOPS");
    fflush(stdout);

    for (size_t i = 0; i < ARRAY_LEN(sizes); ++i) {
        fprintf(stderr, "[%zu/%zu] Benchmark N = %d\n",
                i + 1, ARRAY_LEN(sizes), sizes[i]);

        if (!benchmark_size(sizes[i]))
            return EXIT_FAILURE;

        fflush(stdout);
    }

    if (fclose(stdout) == EOF) {
        perror("benchmark.txt");
        return EXIT_FAILURE;
    }

    fprintf(stderr, "[OK] Results saved to benchmark.txt\n");

    return EXIT_SUCCESS;
}
