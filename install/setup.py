"""One-command Windows installer. Publish a single pointer after validation."""
import contextlib
import datetime
import json
import msvcrt
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import threading
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from assets import check_space, digest, retrieve
from build import compile_local
from model import select
from verify import inventory, validate, NAMES, check_driver
import windows

HOME = Path(os.environ.get("HR", ROOT.parent / ".hr-test")).resolve()
CACHE = HOME / "cache"
ACTIVE = HOME / "active"
PINS = json.loads((ROOT / "release.json").read_bytes())
START = time.monotonic()
ID = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
LOG = HOME / (ID + ".log")
TRACE = HOME / (ID + ".jsonl")
LOCK = threading.Lock()
HALT = threading.Event()
STATE = {"phase": "prepare", "download": 0, "build": 0}
GIB = 1 << 30


def log(kind, label, value=None):
    with LOCK:
        row = dict(schema=1, time=time.time(), elapsed=round(time.monotonic()-START, 4),
                   phase=STATE["phase"], kind=kind, label=label, value=value)
        with TRACE.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row) + "\n")


def phase(name, detail):
    STATE["phase"] = name
    log("phase", detail)
    print(detail)


def report(kind, label, value):
    if kind == "bytes":
        before = STATE["download"]
        STATE["download"] += value
        if before // (256 << 20) != STATE["download"] // (256 << 20):
            print(f"Received {STATE['download']/1e9:.2f} GB so far.")
        return
    log(kind, label, value)
    if kind == "download":
        print(f"Downloading {label.split('/')[-1]} ({value/1e6:.2f} MB)")
    if kind == "retry":
        print(f"Connection interrupted. Retrying {label} ({value}/3).")


def fetch(item):
    return retrieve(item, CACHE, report, stop)


def stop():
    if any(p.exists() for p in (ROOT / "STOP", HOME / "STOP", ROOT.parent / "STOP")):
        raise KeyboardInterrupt


def watch():
    while not HALT.wait(1):
        try:
            stop()
        except KeyboardInterrupt:
            print("STOP received. Cancelling this installation.")
            log("stop", "STOP")
            os._exit(130)


def run(command, cwd, env, capture=False):
    stop()
    cmd = list(map(str, command))
    log("process", cmd, str(cwd))
    with LOG.open("ab", buffering=0) as output:
        output.write(("\n> " + sp.list2cmdline(cmd) + "\n").encode("utf8"))
        with sp.Popen(cmd, cwd=cwd, env=env, stdin=sp.DEVNULL,
                      stdout=sp.PIPE if capture else output, stderr=output) as child:
            while True:
                try:
                    data, _ = child.communicate(timeout=25)
                    break
                except KeyboardInterrupt:
                    log("cancel", child.pid)
                    os._exit(130)
                except sp.TimeoutExpired:
                    action = {"build": "Building Horizon on your CPU", "sources": "Preparing build files",
                              "python": "Installing packages", "validate": "Checking installation"}.get(
                              STATE["phase"], "Preparing Horizon")
                    print(f"{action}. Still working. Details in {LOG}")
                    stop()
            log("exit", child.pid, child.returncode)
            if child.returncode:
                raise RuntimeError(f"{Path(cmd[0]).name} failed (code {child.returncode}). "
                                   "Check the last error in the log and retry.")
            return data


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf8")


def tree(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return {f.relative_to(folder).as_posix(): digest(f) for f in sorted(folder.rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"}


def sources():
    files = json.loads((HERE / "contents.json").read_bytes())
    for name, sha in files.items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Source file changed: {name}. Extract a fresh, trusted package.")
    for folder in ("native", "horizon_gemma4"):
        if tree(ROOT / folder) != {n[len(folder)+1:]: h for n, h in files.items() if n.startswith(folder+"/")}:
            raise ValueError("Unexpected files. Extract a fresh, trusted package.")
    return files


def valid_env(folder, key):
    try:
        info = json.loads((HOME / (folder.name + ".json")).read_bytes())
        return (info["key"] == key and (folder / "Scripts/python.exe").is_file()
                and info["files"] == tree(folder))
    except (ValueError, KeyError, OSError):
        return False


def safe_env(temp):
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("PYTHON", "PIP_", "HORIZON_", "TORCH_", "VIRTUAL_ENV", "CONDA", "CUDA_"))}
    env.update(PIP_CONFIG_FILE=os.devnull, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1",
               TEMP=str(temp), TMP=str(temp), TORCH_HOME=str(temp), CUDA_CACHE_DISABLE="1",
               PATH=os.pathsep.join(map(str, (windows.SYSTEM, windows.SYSTEM.parent))))
    return env


def python_env(key, env):
    for folder in reversed(sorted(HOME.glob("e????????????"))):
        if re.fullmatch("e[0-9a-f]{12}", folder.name) and valid_env(folder, key):
            log("reuse", "python", folder.name)
            return folder
    check_space(HOME, 11 * GIB)
    phase("wheels", "Preparing the 22 required packages. Verified downloads will be reused.")
    wheels = [fetch(item) for item in PINS["wheels"]]
    if len(wheels) != 22:
        raise ValueError("Unexpected dependency count")
    phase("python", "Setting up your private Python environment and installing the packages.")
    folder = HOME / ("e" + uuid.uuid4().hex[:12])
    run([sys.executable, "-I", "-B", "-m", "venv", folder], HOME, env)
    exe = folder / "Scripts/python.exe"
    run([exe, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
         "--no-compile", "--no-index", "--no-cache-dir", "--only-binary=:all:", "--require-hashes",
         "--find-links", CACHE, "-r", ROOT / "requirements.lock"], HOME, env)
    run([exe, "-I", "-B", "-m", "pip", "--isolated", "check"], HOME, env)
    save(HOME / (folder.name + ".json"), dict(schema=1, key=key, files=tree(folder)))
    return folder


def check_python(folder, app, env):
    exe = folder / "Scripts/python.exe"
    check = ("import sys, importlib.metadata as m; sys.path.insert(0,sys.argv[1]);"
             "import gguf,numpy,psutil,jinja2,requests;from horizon_gemma4 import paths;"
             "print(paths.check_native(),paths.BIN);"
             "assert m.version('torch')=='2.11.0+cu128' and paths.BIN==paths.ROOT/'bin'")
    run([exe, "-I", "-B", "-m", "pip", "--isolated", "check"], HOME, env)
    run([exe, "-I", "-B", "-c", check, app], HOME, dict(env, HORIZON_BIN=str(app / "bin")))


def previous():
    try:
        ids = ACTIVE.read_text(encoding="ascii").strip()
        if re.fullmatch(r"e[0-9a-f]{12} n[0-9a-f]{12}", ids):
            app = HOME / ids.split()[1]
            return app, json.loads((app / "receipt.json").read_bytes())
    except (OSError, ValueError):
        pass
    return None, {}


def intact(app, proof):
    try:
        return (proof["bin"] == tree(app / "bin") and
                proof["manifest"] == digest(app / "bin/build-manifest.json") and
                proof["sizes"] == {n: (app / "bin" / n).stat().st_size for n in NAMES}
                and proof["abi"] == digest(app / "abi.json")
                and proof["recipes"] == tree(app / "recipes")
                and proof["product"] == tree(app / "horizon_gemma4")
                and len(inventory(app / "bin")) == 34)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def activate(folder, app):
    stop()
    temp = HOME / ("activate-" + ID)
    temp.write_text(f"{folder.name} {app.name}\n", encoding="ascii")
    temp.replace(ACTIVE)


def install():
    if sys.version_info[:2] != (3, 13) or sys.maxsize < 2**32 or "AMD64" not in sys.version:
        raise RuntimeError("Private Python could not start correctly. Extract a fresh copy of Horizon.")
    stop()
    files = sources()
    pin = digest(HERE / "contents.json")
    key = [sys.version, digest(Path(sys.executable)), files["requirements.lock"]]
    if key[1] != PINS["python"]["exe_sha256"] or Path(sys.executable).resolve() != (
            HOME / "python-3.13.17/tools/python.exe").resolve():
        raise RuntimeError("Private Python identity mismatch. Run .\\setup.cmd from the extracted folder.")
    old, proof = previous()
    if not isinstance(proof, dict):
        proof = {}
    CACHE.mkdir(exist_ok=True)
    free = check_space(HOME, 64 << 20)
    total = sum(x["size"] for x in PINS["sources"] + PINS["wheels"] + PINS["cuda"]["archives"] + PINS["tools"])
    phase("prepare", f"{free/GIB:.1f} GiB free. First install: up to {total/1e9:.2f} GB after Python "
          f"in {CACHE}. Allow 15 GiB for setup. No model included.")
    log("base", sys.executable, {"python": sys.version, "inputs": pin, "cache": sorted(p.name for p in CACHE.iterdir())})
    get = lambda k: fetch(PINS["assisted"][k])
    same = old is not None and proof.get("inputs") == pin
    ok = same and intact(old, proof)
    backup = None
    if same and not ok:
        print("An installed file changed. Checking the last verified local build for repair.")
        try:
            source = HOME / ("backup-" + old.name)
            if (tree(source) == proof["bin"] and tree(old / "recipes") == proof["recipes"]
                    and len(inventory(source)) == 34):
                backup = source
        except (KeyError, ValueError, OSError):
            pass
        log("repair", old.name, "backup" if backup else "rebuild")
    check_driver()
    tools = None
    print("Checking your Windows installation. Setup will select the required components.")
    if not ok and not backup:
        if not same:
            check_space(HOME, 15 * GIB if not list(HOME.glob("e????????????")) and not list(CACHE.glob("*.whl")) else 5 * GIB)
        print("Horizon uses private NVIDIA build files (691 MB included above). "
              "No graphics driver changes. Terms: https://docs.nvidia.com/cuda/archive/12.8.1/eula/")
        tools = windows.devtools(get, report)
    windows.ensure("VC", windows.runtime, windows.VC, get, report, "/install /norestart")
    handle = windows.job()
    STATE["job"] = handle
    temp = HOME / ("tmp-" + ID)
    temp.mkdir()
    env = safe_env(temp)
    phase("environment", "Checking the installed Python files.")
    venv = python_env(key, env)
    torch = venv / "Lib/site-packages/torch"
    if ok and proof.get("venv") == venv.name:
        phase("validate", "Rechecking your installation. No build or downloads needed.")
        validate(old / "bin", torch)
        check_python(venv, old, env)
        log("reuse", "native", old.name)
        return old
    app = HOME / ("n" + uuid.uuid4().hex[:12])
    app.mkdir()
    shutil.copytree(ROOT / "horizon_gemma4", app / "horizon_gemma4",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if ok or backup:
        shutil.copytree(backup or old / "bin", app / "bin")
        shutil.copytree(old / "recipes", app / "recipes")
        identity = proof["toolchain"]
        log("reuse", "local binaries", old.name)
    else:
        STATE["build"] += 1
        phase("sources", "Preparing private build tools and two verified source downloads.")
        identity = compile_local(ROOT, HOME, app, venv, tools, PINS, fetch, run, phase)
    phase("validate", "Checking all 34 libraries, their functions and the Python installation.")
    abi = validate(app / "bin", torch)
    check_python(venv, app, env)
    save(app / "abi.json", abi)
    if sources() != files or digest(HERE / "contents.json") != pin:
        raise ValueError("Sources changed during installation")
    receipt = dict(schema=1, local=True, commit="UNKNOWN", inputs=pin, sources=files, packages=PINS,
                   toolchain=identity, python=sys.version, venv=venv.name, bin=tree(app / "bin"),
                   manifest=digest(app / "bin/build-manifest.json"), recipes=tree(app / "recipes"),
                   product=tree(app / "horizon_gemma4"), abi=digest(app / "abi.json"), log=ID,
                   sizes={n: (app / "bin" / n).stat().st_size for n in NAMES})
    save(app / "receipt.json", receipt)
    shutil.copytree(app / "bin", HOME / ("backup-" + app.name))
    if not intact(app, receipt):
        raise ValueError("Final integrity check failed")
    activate(venv, app)
    log("activate", app.name, venv.name)
    return app


@contextlib.contextmanager
def exclusive(path):
    with path.open("a+b") as guard:
        guard.seek(0)
        try:
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError("Another setup is running. Wait for it to finish.") from None
        try:
            yield
        finally:
            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    print("Setup log:", LOG)
    LOG.touch(exist_ok=False)
    status = 1
    try:
        with exclusive(HOME / "setup.lock"):
            threading.Thread(target=watch, daemon=True).start()
            app = install()
            phase("model", "Horizon installed. The model is separate.")
            os.environ["HORIZON_CACHE"] = str(HOME / "data")
            sys.path.insert(0, str(app))
            from horizon_gemma4 import paths
            ready = False
            if sys.stdin.isatty():
                try:
                    ready = select(paths, input, report, stop)
                except EOFError:
                    log("model_choice", "optional", "later")
                except (OSError, ValueError, RuntimeError) as exc:
                    log("optional_error", str(type(exc)))
                    print("Model setup deferred.", exc)
            if not ready:
                print("No new model verified. Run .\\setup.cmd again to choose a model.")
            print('After model setup: .\\horizon.cmd chat "Hello"  or  .\\horizon.cmd serve')
            status = 0
    except windows.RestartRequired as exc:
        print(exc, "Save your work and restart when ready.")
        if windows.offer_resume(ROOT / "setup.cmd", report):
            print("Setup is scheduled to resume once. If it does not open, run .\\setup.cmd again.")
        else:
            print("After signing in, run .\\setup.cmd again.")
        print("Log:", LOG)
    except (Exception, KeyboardInterrupt) as exc:
        status = 130 if isinstance(exc, KeyboardInterrupt) else 1
        with LOG.open("a", encoding="utf8") as out:
            traceback.print_exc(file=out)
        print("Setup cancelled." if status == 130 else "Setup could not finish.", str(exc))
        print(f"Check free space, internet access and the last error in {LOG}. Run .\\setup.cmd again.")
    finally:
        HALT.set()
        log("finish", status, dict(downloaded=STATE["download"], builds=STATE["build"],
            peak_job_commit=windows.peak(STATE["job"]) if STATE.get("job") else "UNKNOWN"))
    return status


if __name__ == "__main__":
    sys.exit(main())
