#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../wrappers/mgpu.h"

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void run_demo(void) {
    int32_t has_gpu = mi_MgpuInit();
    int64_t warmup_ns = mi_MgpuWarmup();
    printf("[mgpu] Hardware OpenCL GPU: %d (warmup: %.2f ms)\n", has_gpu, warmup_ns / 1e6);

    float x[] = {1.0f, 4.0f, 9.0f, 16.0f};
    float y[] = {2.0f, 2.0f, 3.0f, 4.0f};
    float out[4] = {0};

    // Pass custom bytecode to GPU: sqrt(x) * 10.0 + 1.0
    int32_t ops[]  = {1, 10, 2, 5, 2, 3}; // PUSH_X, SQRT, PUSH_CONST(10), MUL, PUSH_CONST(1), ADD
    int32_t args[] = {0,  0, 0, 0, 1, 0};
    float consts[] = {10.0f, 1.0f};

    mi_MgpuExecVmF32(
        (int64_t)(uintptr_t)x, (int64_t)(uintptr_t)out, 4,
        (int64_t)(uintptr_t)ops, (int64_t)(uintptr_t)args, 6,
        (int64_t)(uintptr_t)consts, 2
    );

    printf("map(sqrt*10 + 1): [%.1f, %.1f, %.1f, %.1f]\n", out[0], out[1], out[2], out[3]);

    // Built-in SAXPY: y = 2.0 * x + y
    mi_MgpuSaxpyF32((int64_t)(uintptr_t)x, (int64_t)(uintptr_t)y, 4, 2.0f);
    printf("saxpy(2*x + y):   [%.1f, %.1f, %.1f, %.1f]\n", y[0], y[1], y[2], y[3]);

    // Telemetry
    printf("Telemetry -> dispatches: %lld | total elements: %lld\n",
           (long long)mi_MgpuTotalDispatches(), (long long)mi_MgpuTotalElements());

    mi_MgpuFinish();
}

static void run_benchmark(void) {
    const int64_t N = 4000000;
    float *x = (float*)malloc(N * sizeof(float));
    float *out_cpu = (float*)malloc(N * sizeof(float));
    float *out_gpu = (float*)malloc(N * sizeof(float));
    for (int64_t i = 0; i < N; i++) x[i] = (float)(i % 100) + 1.0f;

    double t0 = now_ms();
    for (int64_t i = 0; i < N; i++) {
        out_cpu[i] = sinf(x[i]) * 2.5f + sqrtf(fabsf(x[i])) - tanhf(x[i]);
    }
    double cpu_ms = now_ms() - t0;

    mi_MgpuInit();
    mi_MgpuWarmup();

    int32_t ops[]  = {1, 7, 2, 5, 1, 11, 10, 3, 1, 9, 4};
    int32_t args[] = {0, 0, 0, 0, 0, 0,  0,  0, 0, 0, 0};
    float consts[] = {2.5f};

    double t1 = now_ms();
    mi_MgpuExecVmF32(
        (int64_t)(uintptr_t)x, (int64_t)(uintptr_t)out_gpu, N,
        (int64_t)(uintptr_t)ops, (int64_t)(uintptr_t)args, 11,
        (int64_t)(uintptr_t)consts, 1
    );
    double gpu_ms = now_ms() - t1;

    printf("\n--- Benchmark (%lld items) ---\n", (long long)N);
    printf("Without mgpu (C -O3 F32): %.3f ms\n", cpu_ms);
    printf("With    mgpu (GPU   F32): %.3f ms (kernel: %.3f ms)\n", gpu_ms, mi_MgpuLastKernelNs() / 1e6);

    mi_MgpuFinish();
    free(x); free(out_cpu); free(out_gpu);
}

int main(int argc, char **argv) {
    run_demo();
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        run_benchmark();
    }
    return 0;
}
