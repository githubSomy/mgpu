#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include "../wrappers/mgpu.h"

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

static void run_demo() {
    int32_t has_gpu = mi_MgpuInit();
    int64_t warmup_ns = mi_MgpuWarmup();
    std::cout << "[mgpu] Hardware OpenCL GPU: " << (has_gpu ? "true" : "false")
              << " (warmup: " << warmup_ns / 1e6 << " ms)\n";

    std::vector<float> x = {1.0f, 4.0f, 9.0f, 16.0f};
    std::vector<float> y = {2.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> out(4, 0.0f);

    // Custom bytecode: sqrt(x) * 10.0 + 1.0
    std::vector<int32_t> ops  = {1, 10, 2, 5, 2, 3};
    std::vector<int32_t> args = {0,  0, 0, 0, 1, 0};
    std::vector<float> consts = {10.0f, 1.0f};

    mi_MgpuExecVmF32(
        (int64_t)(uintptr_t)x.data(), (int64_t)(uintptr_t)out.data(), 4,
        (int64_t)(uintptr_t)ops.data(), (int64_t)(uintptr_t)args.data(), (int32_t)ops.size(),
        (int64_t)(uintptr_t)consts.data(), (int32_t)consts.size()
    );

    std::cout << "map(sqrt*10 + 1): [" << out[0] << ", " << out[1] << ", " << out[2] << ", " << out[3] << "]\n";

    // Built-in SAXPY: y = 2.0 * x + y
    mi_MgpuSaxpyF32((int64_t)(uintptr_t)x.data(), (int64_t)(uintptr_t)y.data(), 4, 2.0f);
    std::cout << "saxpy(2*x + y):   [" << y[0] << ", " << y[1] << ", " << y[2] << ", " << y[3] << "]\n";

    std::cout << "Telemetry -> dispatches: " << mi_MgpuTotalDispatches()
              << " | total elements: " << mi_MgpuTotalElements() << "\n";

    mi_MgpuFinish();
}

static void run_benchmark() {
    const size_t N = 4000000;
    std::vector<float> x(N), out_cpu(N), out_gpu(N);
    for (size_t i = 0; i < N; ++i) x[i] = (float)(i % 100) + 1.0f;

    double t0 = now_ms();
    for (size_t i = 0; i < N; ++i) {
        out_cpu[i] = std::sin(x[i]) * 2.5f + std::sqrt(std::fabs(x[i])) - std::tanh(x[i]);
    }
    double cpu_ms = now_ms() - t0;

    mi_MgpuInit();
    mi_MgpuWarmup();

    std::vector<int32_t> ops  = {1, 7, 2, 5, 1, 11, 10, 3, 1, 9, 4};
    std::vector<int32_t> args = {0, 0, 0, 0, 0, 0,  0,  0, 0, 0, 0};
    std::vector<float> consts = {2.5f};

    double t1 = now_ms();
    mi_MgpuExecVmF32(
        (int64_t)(uintptr_t)x.data(), (int64_t)(uintptr_t)out_gpu.data(), (int64_t)N,
        (int64_t)(uintptr_t)ops.data(), (int64_t)(uintptr_t)args.data(), (int32_t)ops.size(),
        (int64_t)(uintptr_t)consts.data(), (int32_t)consts.size()
    );
    double gpu_ms = now_ms() - t1;

    std::cout << "\n--- Benchmark (" << N << " items) ---\n";
    std::cout << "Without mgpu (C++ -O3 F32): " << cpu_ms << " ms\n";
    std::cout << "With    mgpu (GPU     F32): " << gpu_ms << " ms (kernel: "
              << mi_MgpuLastKernelNs() / 1e6 << " ms)\n";

    mi_MgpuFinish();
}

int main(int argc, char** argv) {
    run_demo();
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        run_benchmark();
    }
    return 0;
}