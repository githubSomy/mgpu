// mgpu 0.3.0 Rust tour. Run with --bench to time 100 steps on 4M floats.
use std::ffi::{c_char, c_void, CStr};
use std::time::Instant;

#[link(name = "mgpu", kind = "dylib")]
extern "C" {
    fn mi_MgpuInit() -> i32;
    fn mi_MgpuFinish();
    fn mi_MgpuDeviceName() -> *const c_char;
    fn mi_MgpuAlloc(n: i64, elem_size: i32) -> i64;
    fn mi_MgpuFree(h: i64) -> i32;
    fn mi_MgpuWrite(h: i64, src: *const c_void) -> i32;
    fn mi_MgpuRead(h: i64, dst: *mut c_void) -> i32;
    fn mi_MgpuIterate(
        states: *const i64, nstate: i32, aux: *const i64, naux: i32,
        ops: *const i32, args: *const i32, lens: *const i32, nstages: i32,
        consts: *const f64, nconsts: i32, offs: *const i32, noffs: i32,
        dims: *const i64, boundary: i32, steps: i32, tol: f64, check_every: i32,
    ) -> i32;
    fn mi_MgpuBufReduce(h: i64, h2: i64, mode: i32, out: *mut f64) -> i32;
}

fn check(code: i64) -> i64 {
    assert!(code >= 0, "mgpu error {}", code);
    code
}

/// u + 0.25 * (u[-1] + u[+1] - 2u) on a ring; returns steps run
unsafe fn heat(buf: i64, n: i64, steps: i32, tol: f64) -> i32 {
    // opcodes: see mgpu.h
    let ops = [1i32, 22, 22, 3, 1, 2, 5, 4, 2, 5, 3];
    let args = [0i32, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0];
    let lens = [11i32];
    let consts = [2.0f64, 0.25];
    let offs = [0i32, 0, 0, 0, -1, 0, 0, 0, 0, 1];
    let dims = [1i64, 1, 1, n];
    check(mi_MgpuIterate(
        &buf, 1, std::ptr::null(), 0, ops.as_ptr(), args.as_ptr(), lens.as_ptr(), 1,
        consts.as_ptr(), 2, offs.as_ptr(), 2, dims.as_ptr(), 1, steps, tol, 10,
    ) as i64) as i32
}

fn main() {
    unsafe {
        mi_MgpuInit();
        println!("device: {}", CStr::from_ptr(mi_MgpuDeviceName()).to_string_lossy());

        let mut u = [0.0f32, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0];
        let buf = check(mi_MgpuAlloc(8, 4));
        check(mi_MgpuWrite(buf, u.as_ptr().cast()) as i64);
        let done = heat(buf, 8, 1000, 1e-3);
        check(mi_MgpuRead(buf, u.as_mut_ptr().cast()) as i64);
        let mut total = 0.0;
        check(mi_MgpuBufReduce(buf, buf, 1, &mut total) as i64);
        println!("heat: {done} steps, u[0]={:.2} u[4]={:.2}, sum={total:.2}", u[0], u[4]);
        mi_MgpuFree(buf);

        if std::env::args().any(|a| a == "--bench") {
            let n = 4_000_000usize;
            let mut data = vec![0.0f32; n];
            let big = check(mi_MgpuAlloc(n as i64, 4));
            check(mi_MgpuWrite(big, data.as_ptr().cast()) as i64);
            let t = Instant::now();
            heat(big, n as i64, 100, -1.0);
            check(mi_MgpuRead(big, data.as_mut_ptr().cast()) as i64);
            println!("bench: 100 steps on {n} floats: {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
            mi_MgpuFree(big);
        }
        mi_MgpuFinish();
    }
}
