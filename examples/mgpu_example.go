// mgpu 0.2.0 Go tour. Run with --bench to time 100 steps on 4M floats.
package main

/*
#cgo CFLAGS: -I${SRCDIR}/../wrappers
#cgo LDFLAGS: -L${SRCDIR}/../dist -lmgpu
#include "mgpu.h"
*/
import "C"

import (
	"fmt"
	"log"
	"os"
	"time"
	"unsafe"
)

func check(code int64) {
	if code < 0 {
		log.Fatalf("mgpu error %d", code)
	}
}

// heat runs u + 0.25*(u[-1] + u[+1] - 2u) on a ring and returns the steps run.
func heat(buf C.int64_t, n int, steps int, tol float64) int {
	ops := []C.int32_t{C.MGPU_PUSH_X, C.MGPU_NEIGHBOR, C.MGPU_NEIGHBOR, C.MGPU_ADD, C.MGPU_PUSH_X,
		C.MGPU_PUSH_CONST, C.MGPU_MUL, C.MGPU_SUB, C.MGPU_PUSH_CONST, C.MGPU_MUL, C.MGPU_ADD}
	args := []C.int32_t{0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0}
	lens := []C.int32_t{11}
	consts := []C.double{2.0, 0.25}
	offs := []C.int32_t{0, 0, 0, 0, -1, 0, 0, 0, 0, 1}
	dims := []C.int64_t{1, 1, 1, C.int64_t(n)}
	done := C.mi_MgpuIterate(&buf, 1, nil, 0, &ops[0], &args[0], &lens[0], 1,
		&consts[0], 2, &offs[0], 2, &dims[0], C.MGPU_WRAP, C.int32_t(steps), C.double(tol), 10)
	check(int64(done))
	return int(done)
}

func main() {
	C.mi_MgpuInit()
	defer C.mi_MgpuFinish()
	fmt.Println("device:", C.GoString(C.mi_MgpuDeviceName()))

	u := []float32{0, 0, 0, 0, 100, 0, 0, 0}
	buf := C.mi_MgpuAlloc(8, 4)
	check(int64(buf))
	defer C.mi_MgpuFree(buf)
	check(int64(C.mi_MgpuWrite(buf, unsafe.Pointer(&u[0]))))
	done := heat(buf, 8, 1000, 1e-3)
	check(int64(C.mi_MgpuRead(buf, unsafe.Pointer(&u[0]))))
	var total C.double
	check(int64(C.mi_MgpuBufReduce(buf, buf, C.MGPU_SUM, &total)))
	fmt.Printf("heat: %d steps, u[0]=%.2f u[4]=%.2f, sum=%.2f\n", done, u[0], u[4], float64(total))

	if len(os.Args) > 1 && os.Args[1] == "--bench" {
		const n = 4_000_000
		data := make([]float32, n)
		big := C.mi_MgpuAlloc(n, 4)
		check(int64(big))
		defer C.mi_MgpuFree(big)
		check(int64(C.mi_MgpuWrite(big, unsafe.Pointer(&data[0]))))
		t := time.Now()
		heat(big, n, 100, -1)
		check(int64(C.mi_MgpuRead(big, unsafe.Pointer(&data[0]))))
		fmt.Printf("bench: 100 steps on %d floats: %v\n", n, time.Since(t))
	}
}
