use std::env;
use std::time::Instant;

#[link(name = "mgpu", kind = "dylib")]
extern "C" {
    fn mi_MgpuInit() -> i32;
    fn mi_MgpuWarmup() -> i64;
    fn mi_MgpuFinish();
    fn mi_MgpuSaxpyF32(x_addr: i64, y_addr: i64, n: i64, alpha: f32) -> i64;
    fn mi_MgpuExecVmF32(
        in_addr: i64, out_addr: i64, n: i64,
        ops_addr: i64, args_addr: i64, num_ops: i32,
        consts_addr: i64, num_consts: i32,
    ) -> i64;
    fn mi_MgpuTotalDispatches() -> i64;
    fn mi_MgpuTotalElements() -> i64;
    fn mi_MgpuLastKernelNs() -> i64;
}

fn run_demo() {
    unsafe {
        let has_gpu = mi_MgpuInit();
        let warmup_ns = mi_MgpuWarmup();
        println!(
            "[mgpu] Hardware OpenCL GPU: {} (warmup: {:.2} ms)",
            has_gpu == 1,
            warmup_ns as f64 / 1e6
        );

        let x = [1.0f32, 4.0, 9.0, 16.0];
        let mut y = [2.0f32, 2.0, 3.0, 4.0];
        let mut out = [0.0f32; 4];

        // Custom bytecode: sqrt(x) * 10.0 + 1.0
        let ops: Vec<i32> = vec![1, 10, 2, 5, 2, 3];
        let args: Vec<i32> = vec![0, 0, 0, 0, 1, 0];
        let consts: [f32; 2] = [10.0, 1.0];

        mi_MgpuExecVmF32(
            x.as_ptr() as i64, out.as_mut_ptr() as i64, 4,
            ops.as_ptr() as i64, args.as_ptr() as i64, ops.len() as i32,
            consts.as_ptr() as i64, consts.len() as i32,
        );
        println!("map(sqrt*10 + 1): {:?}", out);

        // Built-in SAXPY: y = 2.0 * x + y
        mi_MgpuSaxpyF32(x.as_ptr() as i64, y.as_mut_ptr() as i64, 4, 2.0);
        println!("saxpy(2*x + y):   {:?}", y);

        println!(
            "Telemetry -> dispatches: {} | total elements: {}",
            mi_MgpuTotalDispatches(),
            mi_MgpuTotalElements()
        );
        mi_MgpuFinish();
    }
}

fn run_benchmark() {
    let n: usize = 4_000_000;
    let x: Vec<f32> = (0..n).map(|i| (i % 100) as f32 + 1.0).collect();
    let mut out_gpu = vec![0.0f32; n];

    let t0 = Instant::now();
    let _out_cpu: Vec<f32> = x
        .iter()
        .map(|&v| v.sin() * 2.5 + v.abs().sqrt() - v.tanh())
        .collect();
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    unsafe {
        mi_MgpuInit();
        mi_MgpuWarmup();

        let ops: Vec<i32> = vec![1, 7, 2, 5, 1, 11, 10, 3, 1, 9, 4];
        let args: [i32; 11] = [0; 11];
        let consts: [f32; 1] = [2.5];

        let t1 = Instant::now();
        mi_MgpuExecVmF32(
            x.as_ptr() as i64, out_gpu.as_mut_ptr() as i64, n as i64,
            ops.as_ptr() as i64, args.as_ptr() as i64, ops.len() as i32,
            consts.as_ptr() as i64, consts.len() as i32,
        );
        let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

        println!("\n--- Benchmark ({} items) ---", n);
        println!("Without mgpu (Rust -O F32): {:.3} ms", cpu_ms);
        println!(
            "With    mgpu (GPU     F32): {:.3} ms (kernel: {:.3} ms)",
            gpu_ms,
            mi_MgpuLastKernelNs() as f64 / 1e6
        );
        mi_MgpuFinish();
    }
}

fn main() {
    run_demo();
    if env::args().any(|a| a == "--bench") {
        run_benchmark();
    }
}