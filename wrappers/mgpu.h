#ifndef MGPU_H
#define MGPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// mgpu 0.3.0

// Opcodes for VM / engine programs (postfix order).
enum {
    MGPU_PUSH_X = 1, MGPU_PUSH_CONST, MGPU_ADD, MGPU_SUB, MGPU_MUL, MGPU_DIV,
    MGPU_SIN, MGPU_COS, MGPU_TANH, MGPU_SQRT, MGPU_ABS, MGPU_POW, MGPU_PUSH_Y,
    MGPU_EXP, MGPU_LOG, MGPU_MIN, MGPU_MAX, MGPU_NEG, MGPU_FLOOR, MGPU_CEIL, MGPU_ATAN,
    MGPU_NEIGHBOR, MGPU_COORD,
    // the rest are accepted by mi_MgpuIterate only
    MGPU_LT, MGPU_LE, MGPU_GT, MGPU_GE, MGPU_EQ, MGPU_NE, MGPU_WHERE, MGPU_PUSH_VAR
};
// Boundary modes, and reduction modes for mi_MgpuBufReduce
enum { MGPU_CLAMP = 0, MGPU_WRAP = 1, MGPU_ZERO = 2 };
enum { MGPU_SUM = 1, MGPU_MINIMUM = 2, MGPU_MAXIMUM = 3, MGPU_DOT = 4 };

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

int32_t mi_MgpuRunF32(
    int64_t x_addr, int64_t y_addr /* 0 = none */, int64_t out_addr, int64_t n,
    int64_t ops_addr, int64_t args_addr, int64_t stage_lens_addr, int32_t num_stages,
    int64_t consts_addr, int32_t num_consts,
    int64_t offsets_addr /* 4 int32 per neighbour */, int32_t num_offsets,
    int64_t dims_addr /* int64[4], product == n */, int32_t boundary /* 0 clamp, 1 wrap, 2 zero */,
    int32_t steps
);
int32_t mi_MgpuRunF64(
    int64_t x_addr, int64_t y_addr /* 0 = none */, int64_t out_addr, int64_t n,
    int64_t ops_addr, int64_t args_addr, int64_t stage_lens_addr, int32_t num_stages,
    int64_t consts_addr, int32_t num_consts,
    int64_t offsets_addr /* 4 int32 per neighbour */, int32_t num_offsets,
    int64_t dims_addr /* int64[4], product == n */, int32_t boundary /* 0 clamp, 1 wrap, 2 zero */,
    int32_t steps
);
int64_t mi_MgpuMatMulF32(int64_t a_addr, int64_t b_addr, int64_t out_addr, int32_t n, int32_t m, int32_t p);

// Persistent buffers and compiled kernels. Negative return = error status:
// -1 arguments, -4 bad program, -5 bad handle, -6 device error, -7 out of memory.
// Free buffers yourself (mi_MgpuFinish does not). Not thread-safe.
int64_t mi_MgpuAlloc(int64_t n, int32_t elem_size /* 4 or 8 */);
int32_t mi_MgpuFree(int64_t handle);
int32_t mi_MgpuWrite(int64_t handle, const void *src);
int32_t mi_MgpuRead(int64_t handle, void *dst);
const char *mi_MgpuDeviceName(void);
// Returns steps run.
//   states[nstate] are updated in place; aux[naux] are read-only inputs.
//   ops/args hold all programs back to back; lens[nstages * nstate] gives each length.
//   PUSH_X = states[0], PUSH_Y = second input, PUSH_VAR arg = input index (states, then aux).
//   offs holds 5 int32 per neighbour: input index, then 4 axis offsets (last axis last).
//   dims = 4 axis sizes, padded with leading 1s, e.g. {1, 1, height, width}.
int32_t mi_MgpuIterate(const int64_t *states, int32_t nstate, const int64_t *aux, int32_t naux,
    const int32_t *ops, const int32_t *args, const int32_t *lens, int32_t nstages,
    const double *consts, int32_t nconsts, const int32_t *offs, int32_t noffs,
    const int64_t *dims /* [4] */, int32_t boundary, int32_t steps,
    double tol /* < 0: no early stop */, int32_t check_every);
int32_t mi_MgpuBufReduce(int64_t handle, int64_t handle2, int32_t mode /* 1 sum, 2 min, 3 max, 4 dot */, double *out);

// Array operations. Axis operations view the array as [outer][len][inner].
int32_t mi_MgpuAxisReduce(int64_t src, int64_t dst /* outer*inner */, int64_t len, int64_t inner,
    int32_t mode /* 1 sum, 2 min, 3 max, 5 argmin, 6 argmax */);
int32_t mi_MgpuCumsum(int64_t src, int64_t dst, int64_t len, int64_t inner);
int32_t mi_MgpuSort(int64_t handle);                      // ascending, in place, no NaNs
int32_t mi_MgpuRandom(int64_t handle, uint64_t seed);     // uniform [0,1)
int32_t mi_MgpuTake(int64_t table, int64_t index, int64_t dst); // dst[i] = table[index[i]]

int32_t mi_MgpuHistogram(int64_t handle, int32_t bins, double lo, double hi, int32_t *counts);

// N-D matrices and signals
int32_t mi_MgpuIterateND(const int64_t *states, int32_t nstate, const int64_t *aux, int32_t naux,
    const int32_t *ops, const int32_t *args, const int32_t *lens, int32_t nstages,
    const double *consts, int32_t nconsts, const int32_t *offs /* 9 per neighbour */, int32_t noffs,
    const int64_t *dims /* [8] */, int32_t boundary, int32_t steps, double tol, int32_t check_every);
int32_t mi_MgpuMatMul(int64_t a, int64_t b, int64_t c, int64_t batch, int64_t n, int64_t m, int64_t p);
int32_t mi_MgpuPermute(int64_t src, int64_t dst, int32_t ndim, const int64_t *shape, const int32_t *perm);
int32_t mi_MgpuFFT(int64_t re, int64_t im, int64_t n, int32_t inverse); // n = 2^k; inverse is unscaled

// Slicing and joining. scatter 0: dst = src[region]; 1: dst[region] = src.
int32_t mi_MgpuStrided(int64_t src, int64_t dst, int32_t ndim, const int64_t *count, const int64_t *stride,
    int64_t offset, int32_t scatter);

// Gather (scatter 0: dst[i] = src[index[i]]) or scatter (1: dst[index[i]] = src[i]).
int32_t mi_MgpuGather(int64_t src, int64_t dst, const int64_t *index, int64_t count, int32_t scatter);

// Linear equations: a holds [n][w] = [A | B]; columns n..w become the solutions.
// Returns -8 if singular (pivot <= tiny).
int32_t mi_MgpuSolve(int64_t a, int64_t n, double tiny, double *det);
void mi_MgpuReleaseCache(void); // give cached device memory back to the driver

// 3. Telemetry & Diagnostics (counts the classic calls above, not engine calls)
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