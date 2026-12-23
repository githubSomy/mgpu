package main

/*
#cgo LDFLAGS: -L../dist -lmgpu -lws2_32 -lcrypt32 -lsecur32 -lwinmm
#include "../wrappers/mgpu.h"
*/
import "C"
import (
	"fmt"
	"math"
	"os"
	"time"
	"unsafe"
)

func runDemo() {
	hasGpu := C.mi_MgpuInit()
	warmupNs := C.mi_MgpuWarmup()
	fmt.Printf("[mgpu] Hardware OpenCL GPU: %v (warmup: %.2f ms)\n", hasGpu == 1, float64(warmupNs)/1e6)

	x := []float32{1.0, 4.0, 9.0, 16.0}
	y := []float32{2.0, 2.0, 3.0, 4.0}
	out := make([]float32, 4)

	// Custom bytecode: sqrt(x) * 10.0 + 1.0
	ops := []int32{1, 10, 2, 5, 2, 3}
	args := []int32{0, 0, 0, 0, 1, 0}
	consts := []float32{10.0, 1.0}

	C.mi_MgpuExecVmF32(
		C.int64_t(uintptr(unsafe.Pointer(&x[0]))),
		C.int64_t(uintptr(unsafe.Pointer(&out[0]))),
		4,
		C.int64_t(uintptr(unsafe.Pointer(&ops[0]))),
		C.int64_t(uintptr(unsafe.Pointer(&args[0]))),
		C.int32_t(len(ops)),
		C.int64_t(uintptr(unsafe.Pointer(&consts[0]))),
		C.int32_t(len(consts)),
	)
	fmt.Println("map(sqrt*10 + 1):", out)

	// Built-in SAXPY: y = 2.0 * x + y
	C.mi_MgpuSaxpyF32(
		C.int64_t(uintptr(unsafe.Pointer(&x[0]))),
		C.int64_t(uintptr(unsafe.Pointer(&y[0]))),
		4,
		2.0,
	)
	fmt.Println("saxpy(2*x + y):  ", y)

	fmt.Printf("Telemetry -> dispatches: %d | total elements: %d\n",
		C.mi_MgpuTotalDispatches(), C.mi_MgpuTotalElements())
	C.mi_MgpuFinish()
}

func runBenchmark() {
	const N = 4_000_000
	x := make([]float32, N)
	outCpu := make([]float32, N)
	outGpu := make([]float32, N)
	for i := 0; i < N; i++ {
		x[i] = float32(i%100) + 1.0
	}

	t0 := time.Now()
	for i := 0; i < N; i++ {
		v := float64(x[i])
		outCpu[i] = float32(math.Sin(v)*2.5 + math.Sqrt(math.Abs(v)) - math.Tanh(v))
	}
	cpuMs := float64(time.Since(t0).Nanoseconds()) / 1e6

	C.mi_MgpuInit()
	C.mi_MgpuWarmup()

	ops := []int32{1, 7, 2, 5, 1, 11, 10, 3, 1, 9, 4}
	args := make([]int32, 11)
	consts := []float32{2.5}

	t1 := time.Now()
	C.mi_MgpuExecVmF32(
		C.int64_t(uintptr(unsafe.Pointer(&x[0]))),
		C.int64_t(uintptr(unsafe.Pointer(&outGpu[0]))),
		N,
		C.int64_t(uintptr(unsafe.Pointer(&ops[0]))),
		C.int64_t(uintptr(unsafe.Pointer(&args[0]))),
		11,
		C.int64_t(uintptr(unsafe.Pointer(&consts[0]))),
		1,
	)
	gpuMs := float64(time.Since(t1).Nanoseconds()) / 1e6

	fmt.Printf("\n--- Benchmark (%d items) ---\n", N)
	fmt.Printf("Without mgpu (Go CPU F32): %.3f ms\n", cpuMs)
	fmt.Printf("With    mgpu (GPU    F32): %.3f ms (kernel: %.3f ms)\n",
		gpuMs, float64(C.mi_MgpuLastKernelNs())/1e6)
	C.mi_MgpuFinish()
}

func main() {
	runDemo()
	for _, arg := range os.Args[1:] {
		if arg == "--bench" {
			runBenchmark()
		}
	}
}