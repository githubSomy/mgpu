// mgpu 0.3.0 C++ tour. Run with --bench to time 100 steps on 4M floats.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "mgpu.h"

#define CHECK(call) do { long long rc_ = (long long)(call); \
    if (rc_ < 0) { fprintf(stderr, "mgpu error %lld at line %d\n", rc_, __LINE__); exit(1); } } while (0)

// u + 0.25 * (u[-1] + u[+1] - 2u), written in postfix
static const int32_t ops[]  = {MGPU_PUSH_X, MGPU_NEIGHBOR, MGPU_NEIGHBOR, MGPU_ADD, MGPU_PUSH_X,
                               MGPU_PUSH_CONST, MGPU_MUL, MGPU_SUB, MGPU_PUSH_CONST, MGPU_MUL, MGPU_ADD};
static const int32_t args[] = {0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0};
static const int32_t lens[] = {11};
static const double consts[] = {2.0, 0.25};
static const int32_t offs[] = {0, 0, 0, 0, -1,   0, 0, 0, 0, 1};

static int32_t heat(int64_t buf, int64_t n, int32_t steps, double tol) {
    int64_t dims[4] = {1, 1, 1, n};
    return mi_MgpuIterate(&buf, 1, NULL, 0, ops, args, lens, 1, consts, 2, offs, 2,
                          dims, MGPU_WRAP, steps, tol, 10);
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Frees the device buffer when it goes out of scope
struct Buffer {
    int64_t id;
    explicit Buffer(int64_t n) : id(mi_MgpuAlloc(n, sizeof(float))) { CHECK(id); }
    ~Buffer() { mi_MgpuFree(id); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

int main(int argc, char **argv) {
    mi_MgpuInit();
    printf("device: %s\n", mi_MgpuDeviceName());

    float u[8] = {0, 0, 0, 0, 100, 0, 0, 0};
    Buffer state(8);
    int64_t buf = state.id;
    CHECK(mi_MgpuWrite(buf, u));
    int32_t done = heat(buf, 8, 1000, 1e-3);
    CHECK(done);
    CHECK(mi_MgpuRead(buf, u));
    double total = 0;
    CHECK(mi_MgpuBufReduce(buf, buf, MGPU_SUM, &total));
    printf("heat: %d steps, u[0]=%.2f u[4]=%.2f, sum=%.2f\n", done, u[0], u[4], total);

    // Classic calls work as before: y = 2x + y
    float x[] = {1, 4, 9, 16}, y[] = {2, 2, 3, 4};
    mi_MgpuSaxpyF32((int64_t)(uintptr_t)x, (int64_t)(uintptr_t)y, 4, 2.0f);
    printf("saxpy: [%.1f, %.1f, %.1f, %.1f]\n", y[0], y[1], y[2], y[3]);

    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        int64_t n = 4000000;
        std::vector<float> data(n, 0.0f);
        Buffer state_big(n);
        int64_t big = state_big.id;
        CHECK(mi_MgpuWrite(big, data.data()));
        double t = now_ms();
        CHECK(heat(big, n, 100, -1.0));
        CHECK(mi_MgpuRead(big, data.data()));
        printf("bench: 100 steps on %lld floats: %.1f ms\n", (long long)n, now_ms() - t);
    }
    mi_MgpuFinish();
    return 0;
}
