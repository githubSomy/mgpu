#ifndef MGPU_H
#define MGPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 1. Lifecycle & Batch Control
int32_t mi_MgpuInit(void);
int64_t mi_MgpuWarmup(void);
void    mi_MgpuFinish(void);
int32_t mi_MgpuBegin(void);
int32_t mi_MgpuEnd(void);
void    mi_MgpuResetStats(void);

// 2A. F32 Compute Kernels (Full Consumer/Integrated GPU Throughput)
int64_t mi_MgpuSaxpyF32(int64_t x_addr, int64_t y_addr, int64_t n, float alpha);
int64_t mi_MgpuNormalizeF32(int64_t in_addr, int64_t out_addr, int64_t n);
int64_t mi_MgpuExecVmF32(
    int64_t in_addr, int64_t out_addr, int64_t n,
    int64_t ops_addr, int64_t args_addr, int32_t num_ops,
    int64_t consts_addr, int32_t num_consts
);
int64_t mi_MgpuZipVmF32(
    int64_t x_addr, int64_t y_addr, int64_t out_addr, int64_t n,
    int64_t ops_addr, int64_t args_addr, int32_t num_ops,
    int64_t consts_addr, int32_t num_consts
);
double  mi_MgpuDotF32(int64_t x_addr, int64_t y_addr, int64_t n);

// 2B. F64 Compute Kernels (High Precision)
int64_t mi_MgpuSaxpyF64(int64_t x_addr, int64_t y_addr, int64_t n, double alpha);
int64_t mi_MgpuNormalizeF64(int64_t in_addr, int64_t out_addr, int64_t n);
int64_t mi_MgpuExecVmF64(
    int64_t in_addr, int64_t out_addr, int64_t n,
    int64_t ops_addr, int64_t args_addr, int32_t num_ops,
    int64_t consts_addr, int32_t num_consts
);
int64_t mi_MgpuZipVmF64(
    int64_t x_addr, int64_t y_addr, int64_t out_addr, int64_t n,
    int64_t ops_addr, int64_t args_addr, int32_t num_ops,
    int64_t consts_addr, int32_t num_consts
);
double  mi_MgpuReduceF64(int64_t in_addr, int64_t n, int32_t mode); // 1=SUM, 2=MIN, 3=MAX
double  mi_MgpuDotF64(int64_t x_addr, int64_t y_addr, int64_t n);
int64_t mi_MgpuMatMulF64(int64_t a_addr, int64_t b_addr, int64_t out_addr, int32_t n, int32_t m, int32_t p);

// 3. Telemetry & Diagnostics
int32_t mi_MgpuHasGpu(void);
int32_t mi_MgpuIsInitialized(void);
int32_t mi_MgpuIsWarmedUp(void);
int32_t mi_MgpuBatchDepth(void);
int32_t mi_MgpuLastStatus(void);
int32_t mi_MgpuLastKernelId(void);
int64_t mi_MgpuLastElapsedNs(void);
int64_t mi_MgpuLastCopyNs(void);
int64_t mi_MgpuLastKernelNs(void);
int64_t mi_MgpuTotalDispatches(void);
int64_t mi_MgpuTotalElements(void);
int64_t mi_MgpuTotalCopyNs(void);
int64_t mi_MgpuTotalKernelNs(void);

#ifdef __cplusplus
}
#endif

#endif // MGPU_H