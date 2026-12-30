import os
import platform
import re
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

def add_llvm_to_path():
    """Make sure clang can be started, looking in LLVM's usual install folders too."""
    if shutil.which("clang"):
        return
    roots = [os.environ.get(v) for v in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432")]
    local = os.environ.get("LOCALAPPDATA")
    folders = [os.path.join(r, "LLVM", "bin") for r in roots if r]
    if local:
        folders.append(os.path.join(local, "Programs", "LLVM", "bin"))
    if os.environ.get("LLVM_HOME"):
        folders.insert(0, os.path.join(os.environ["LLVM_HOME"], "bin"))
    for folder in folders:
        if os.path.isfile(os.path.join(folder, "clang.exe")):
            print(f"Using LLVM from {folder}")
            os.environ["PATH"] = folder + os.pathsep + os.environ["PATH"]
            return
    sys.exit("clang was not found. Install LLVM, or add the folder that contains clang.exe "
             "to PATH (or set LLVM_HOME to the LLVM folder), then run build.py again.")

def write_def(path):
    """Export every function declared in mgpu.h. MSVC-style linkers (link, lld-link)
    do not understand GNU's --export-all-symbols."""
    with open(os.path.join("wrappers", "mgpu.h"), encoding="utf-8") as f:
        header = re.sub(r"//[^\n]*|/\*.*?\*/", "", f.read(), flags=re.S)
    names = sorted(set(re.findall(r"\b(mi_Mgpu\w+)\s*\(", header)))
    with open(path, "w") as f:
        f.write("EXPORTS\n" + "".join(f"    {n}\n" for n in names))

def main():
    system = platform.system()
    add_llvm_to_path()
    os.makedirs("dist", exist_ok=True)

    # 1. Compile Mirai source to object files.
    # Mirai prefers a clang bundled beside it, which may target another toolchain
    # (MinGW) than the one used for the engine and the link (MSVC). MIRAI_CLANG
    # makes every object come from the same compiler.
    clang = shutil.which("clang")
    if not clang:
        sys.exit("clang not found on PATH")
    target = subprocess.run([clang, "-dumpmachine"], capture_output=True, text=True, check=True).stdout.strip()
    print(f"Building everything with {clang} ({target})")
    compile_cmd = ["mirai", "mgpu.mi", "-c", "-o", "dist/mgpu"]
    if system == "Windows":
        os.environ["MIRAI_CLANG"] = clang
        run(compile_cmd)
    else:
        # `mirai -c` has no -fPIC option, and a shared library needs it: wrap clang.
        with tempfile.TemporaryDirectory() as tmp:
            shim = os.path.join(tmp, "clang")
            with open(shim, "w") as f:
                f.write(f'#!/bin/sh\nexec "{clang}" -fPIC "$@"\n')
            os.chmod(shim, 0o755)
            os.environ["MIRAI_CLANG"] = shim
            try:
                run(compile_cmd)
            finally:
                del os.environ["MIRAI_CLANG"]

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
        run([ar, "rcs", "dist/libmgpu.a", "dist/mgpu.o", "dist/mgpu.rt.o", "dist/mgpu_engine.o"])

    # 4. Build Shared Library (.dll + .lib / .so / .dylib)
    if system == "Windows":
        write_def("dist/mgpu.def")
        if "msvc" in target:
            export = ["-Wl,/DEF:dist/mgpu.def", "-Wl,/IMPLIB:dist/mgpu.lib"]
        else:  # MinGW: GNU-style linker takes the .def file as an input
            export = ["dist/mgpu.def", "-Wl,--out-implib,dist/mgpu.lib"]
        run([
            "clang", "-shared", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o", "dist/mgpu_engine.o",
            "-lws2_32", "-lcrypt32", "-lsecur32", "-lbcrypt", "-lwinmm",
            *export,
            "-o", "dist/mgpu.dll"
        ])
    elif system == "Linux":
        run([
            "clang", "-shared", "-fPIC", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o", "dist/mgpu_engine.o",
            "-lm", "-lpthread", "-ldl", "-o", "dist/libmgpu.so"
        ])
    elif system == "Darwin":
        run([
            "clang", "-shared", "-fPIC", "-O3", "dist/mgpu.o", "dist/mgpu.rt.o", "dist/mgpu_engine.o",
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
