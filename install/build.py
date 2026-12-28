"""Compile only the application, in a fresh tree outside the package."""
import os
from pathlib import Path
import shutil
import tempfile
import ctypes

from assets import digest, extract, check_space
from verify import NAMES, inventory
from windows import CMD, available, environment


def workspace(home):
    # Keep the two upstream trees short. Prefer a writable sibling, even for an accented ZIP name.
    for base in (home.parent, Path(os.environ["LOCALAPPDATA"]), Path(os.environ["TEMP"])):
        buf = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.kernel32.GetShortPathNameW(str(base), buf, len(buf)):
            short = Path(buf.value)
            if len(str(short)) < len(str(base)) or not str(base).isascii():
                base = short
        if len(str(base)) <= 87 and str(base).isascii() and not any(ch in str(base) for ch in "%!&$;"):
            try:
                check_space(base, 4 << 30)
                return Path(tempfile.mkdtemp(prefix="hb", dir=base))
            except OSError:
                continue
    raise OSError("Cannot create a short build directory. Check write access and allow 4 GiB free for setup.")


def generator(env, i, temp, get, item, run):
    name, prefix, folder = (("cmake", "cmake version 4.3.1", "cmake/data/bin"),
                            ("ninja", "1.13.", "ninja-1.13.0.data/scripts"))[i]
    target = temp / name
    extract(get(item), target, item["sha256"])
    exe = target / folder / (name + ".exe")
    found = run([exe, "--version"], temp, env, capture=True).decode().splitlines()[0]
    if not found.startswith(prefix):
        raise ValueError("Unexpected version of " + name)
    env["PATH"] = str(exe.parent) + os.pathsep + env["PATH"]
    return found


COMPONENTS = ("cuda_cccl", "cuda_cudart", "cuda_nvcc", "cuda_nvml_dev", "libcublas", "cuda_nvtx")


def private_cuda(temp, pins, get):
    packages = pins["cuda"]["archives"]
    if tuple(x["id"] for x in packages) != COMPONENTS or pins["cuda"]["version"] != "12.8.1":
        raise ValueError("Incomplete NVIDIA build tools list")
    root = temp / "cu"
    if root.exists():
        raise ValueError("Build directory is not empty")
    for item in packages:
        extract(get(item), root, item["sha256"], component=item)
    for member in ("bin/nvcc.exe", "nvvm/bin/cicc.exe", "nvvm/libdevice/libdevice.10.bc",
                   "include/cuda.h", "include/cuda_runtime.h", "include/cub/cub.cuh", "include/nvml.h",
                   "include/nvtx3/nvToolsExt.h",
                   "include/cublas_v2.h", "lib/x64/cublas.lib", "lib/x64/cublasLt.lib",
                   "lib/x64/cuda.lib", "lib/x64/cudadevrt.lib", "lib/x64/cudart.lib",
                   "lib/x64/cudart_static.lib", *("licenses/" + name + ".txt" for name in COMPONENTS)):
        if not (root / member).is_file():
            raise ValueError(f"Missing private NVIDIA file {member}")
    return root


def check_cuda_paths(folder, cuda):
    cache = (folder / "CMakeCache.txt").read_text(encoding="utf8")
    values = {k.split(":")[0]: v for k, _, v in (l.partition("=") for l in cache.splitlines())
              if k.startswith(("CUDA_", "CUDAToolkit_", "CMAKE_CUDA_COMPILER:"))}
    expected = {"CMAKE_CUDA_COMPILER": "bin/nvcc.exe", "CUDAToolkit_NVCC_EXECUTABLE": "bin/nvcc.exe",
                "CUDAToolkit_ROOT": ".", "CUDA_cudart_LIBRARY": "lib/x64/cudart.lib",
                "CUDA_cublas_LIBRARY": "lib/x64/cublas.lib", "CUDA_cuda_driver_LIBRARY": "lib/x64/cuda.lib"}
    for k, rel in expected.items():
        if Path(values.get(k, "")).resolve() != (cuda / rel).resolve():
            raise RuntimeError("The compiler selected unexpected NVIDIA files: " + k)
    for key, raw in values.items():
        if raw and Path(raw).is_absolute() and not Path(raw).resolve().is_relative_to(cuda.resolve()):
            raise RuntimeError("Unexpected external CUDA path: " + key)


def compile_local(root, home, app, venv, tools, pins, get, run, phase):
    temp = workspace(home)
    print("Temporary compiler files:", temp)
    vs = tools
    cuda = private_cuda(temp, pins, get)
    print("Private NVIDIA build tools are ready. Your driver is unchanged.")
    env, identity = environment(vs, cuda, temp, run)
    env.update(CUDACXX=str(cuda / "bin/nvcc.exe"), CUDAToolkit_ROOT=str(cuda),
               CUDA_PATH=str(cuda), PATH=str(cuda / "bin") + os.pathsep + env["PATH"])
    actual = run([env["CUDACXX"], "--version"], temp, env, capture=True)
    if b"V12.8.93" not in actual:
        raise RuntimeError("Unexpected NVIDIA compiler version")
    identity.update(cuda_source="private", cuda_root=str(cuda), cuda_components=COMPONENTS,
                    nvcc_version=actual.decode().strip())
    for i in range(2):
        identity[("cmake", "ninja")[i]] = generator(env, i, temp, get, pins["tools"][i], run)
    for key, name in zip(("GGML_SRC", "PACKING_SRC"), ("g", "p")):
        pin = pins["sources"][int(name == "p")]
        target = temp / name
        extract(get(pin), target, pin["sha256"], Path(pin["file"]).stem)
        env[key] = str(target)
    native = temp / "n"
    shutil.copytree(root / "native", native)
    if any(native.rglob("*.dll")) or any(native.rglob("*.obj")) or (native / "build").exists():
        raise RuntimeError("Unexpected build output in source package. Use a fresh trusted copy.")
    count = min(6, max(1, (os.process_cpu_count() or 1) // 2), max(1, available() // (5 << 30)))
    env.update(CMAKE_BUILD_PARALLEL_LEVEL=str(count), HR_PY=str(venv / "Scripts/python.exe"),
               TORCH=str(venv / "Lib/site-packages/torch"), CUDA_PATH=str(cuda))
    identity.update(jobs=count, python_home=str(Path(venv).parent / "python-3.13.17"), direct_target="sm_120", stock_target="sm_120a", tools={})
    for name in ("cl", "link", "lib", "nvcc", "cmake", "ninja", "rc", "mt", "dumpbin"):
        path = shutil.which(name + ".exe", path=env["PATH"])
        if not path:
            raise FileNotFoundError(f"Missing build file ({name}). Run .\\setup.cmd again to retry.")
        if name == "nvcc" and Path(path).resolve() != Path(env["CUDACXX"]).resolve():
            raise RuntimeError("External NVIDIA compiler rejected")
        identity["tools"][name] = dict(path=path, sha256=digest(Path(path)))
    print("Using", identity["edition"], identity["msvc"], identity["sdk"], "CUDA 12.8.93,",
          identity["cmake"], "and Ninja", identity["ninja"])
    phase("build", f"Building Horizon on your CPU (up to {count} jobs). This is the longest step.")
    run([CMD, "/d", "/c", "build.cmd"], native, env)
    target = app / "bin"
    target.mkdir()
    for n in (*NAMES, "build-manifest.json", "SHA256SUMS"):
        (target / n).parent.mkdir(exist_ok=True)
        shutil.copyfile(native / n, target / n)
    (target / "commit.txt").write_text("UNKNOWN\n", encoding="ascii")
    inventory(target)
    # Keep a small record of actual generated compiler and linker settings, outside the source.
    for area in ("packing", "stock"):
        b = native / "build" / area
        check_cuda_paths(b, cuda)
        if list(b.rglob("CMakeDetermineCompilerABI_CUDA.bin")):
            raise RuntimeError("Unexpected CUDA detection binary")
        for n in ("CMakeCache.txt", "build.ninja", "CMakeFiles/rules.ninja",
                  ".ninja_log", "stock.ninja", "private/stock.rsp"):
            if (b / n).is_file():
                out = app / "recipes" / area / n
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(b / n, out)
    if temp.name.startswith("hb") and temp.resolve() == native.resolve().parent and not temp.is_junction():
        try:
            shutil.rmtree(temp)
        except OSError as exc:
            print(f"Windows retained some temporary files at {temp}: {exc}")
    return identity
