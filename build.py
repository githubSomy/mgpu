import os
import platform
import shutil
import subprocess
import sys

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
    run(["mirai", "mgpu.mi", "-c", "-o", "dist/mgpu"])

    # 2. Neutralize `main` symbol to prevent static-linking collisions
    objcopy = find_tool(["llvm-objcopy", "objcopy"])
    if objcopy:
        run([objcopy, "--redefine-sym", "main=mi_mgpu_unused_main", "dist/mgpu.o"])
    else:
        print("WARNING: llvm-objcopy/objcopy not found; skipping main symbol rename.")

    # 3. Build Static Library (libmgpu.a) for MinGW/Linux/macOS static linking
    ar = find_tool(["llvm-ar", "ar"])
    if ar:
        run([ar, "rcs", "dist/libmgpu.a", "dist/mgpu.o", "dist/mgpu.rt.o"])

    # 4. Build Shared Library (.dll + .lib / .so / .dylib)
    if system == "Windows":
        run([
            "clang", "-shared", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o",
            "-lws2_32", "-lcrypt32", "-lsecur32", "-lwinmm",
            "-Wl,--export-all-symbols",
            "-Wl,--out-implib,dist/mgpu.lib",
            "-o", "dist/mgpu.dll"
        ])
    elif system == "Linux":
        run([
            "clang", "-shared", "-fPIC", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o",
            "-lm", "-lpthread", "-ldl", "-o", "dist/libmgpu.so"
        ])
    elif system == "Darwin":
        run([
            "clang", "-shared", "-fPIC", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o",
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
