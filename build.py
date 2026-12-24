import os
import platform
import shutil
import subprocess
import sys
import tempfile

def run(cmd):
    print(">", " ".join(cmd))
    subprocess.run(cmd, check=True)

def find_tool(candidates):
    for tool in candidates:
        if shutil.which(tool):
            return tool
    return None

def main():
    system = platform.system()
    os.makedirs("dist", exist_ok=True)

    # 1. Compile Mirai source to object files
    compile_cmd = ["mirai", "mgpu.mi", "-c", "-o", "dist/mgpu"]
    if system == "Windows":
        run(compile_cmd)
    else:
        # `mirai -c` has no -fPIC option, and a shared library needs it: wrap clang.
        clang = shutil.which("clang")
        if not clang:
            sys.exit("clang not found on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            shim = os.path.join(tmp, "clang")
            with open(shim, "w") as f:
                f.write(f'#!/bin/sh\nexec "{clang}" -fPIC "$@"\n')
            os.chmod(shim, 0o755)
            old = os.environ["PATH"]
            os.environ["PATH"] = tmp + os.pathsep + old
            try:
                run(compile_cmd)
            finally:
                os.environ["PATH"] = old

    cc = ["clang", "-O3", "-c", "mgpu_trim.c", "-o", "dist/mgpu_trim.o"]
    run(cc if system == "Windows" else cc + ["-fPIC"])

    cc = ["clang", "-O3", "-c", "mgpu_engine.c", "-o", "dist/mgpu_engine.o"]
    run(cc if system == "Windows" else cc + ["-fPIC"])

    # 2. Neutralize `main` symbol to prevent static-linking collisions
    objcopy = find_tool(["llvm-objcopy", "objcopy"])
    if objcopy:
        run([objcopy, "--redefine-sym", "main=mi_mgpu_unused_main", "dist/mgpu.o"])
    else:
        print("WARNING: llvm-objcopy/objcopy not found; skipping main symbol rename.")

    # 3. Build Static Library (libmgpu.a) for MinGW/Linux/macOS static linking
    ar = find_tool(["llvm-ar", "ar"])
    if ar:
        run([ar, "rcs", "dist/libmgpu.a", "dist/mgpu.o", "dist/mgpu.rt.o", "dist/mgpu_trim.o", "dist/mgpu_engine.o"])

    # 4. Build Shared Library (.dll + .lib / .so / .dylib)
    if system == "Windows":
        run([
            "clang", "-shared", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o", "dist/mgpu_trim.o", "dist/mgpu_engine.o",
            "-lws2_32", "-lcrypt32", "-lsecur32", "-lwinmm",
            "-Wl,--export-all-symbols",
            "-Wl,--out-implib,dist/mgpu.lib",
            "-o", "dist/mgpu.dll"
        ])
    elif system == "Linux":
        run([
            "clang", "-shared", "-fPIC", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o", "dist/mgpu_trim.o", "dist/mgpu_engine.o",
            "-lm", "-lpthread", "-ldl", "-o", "dist/libmgpu.so"
        ])
    elif system == "Darwin":
        run([
            "clang", "-shared", "-fPIC", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o", "dist/mgpu_trim.o", "dist/mgpu_engine.o",
            "-lm", "-lpthread", "-o", "dist/libmgpu.dylib"
        ])
    else:
        print(f"Unsupported OS: {system}")
        sys.exit(1)

    print("\nBuild complete! Artifacts in ./dist/:")
    for f in sorted(os.listdir("dist")):
        print(" -", f)

if __name__ == "__main__":
    main()
