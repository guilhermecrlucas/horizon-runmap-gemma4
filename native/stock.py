"""Link the adapted MMQ unit and fused operators with upstream template objects."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).absolute().parent
upstream = Path(os.environ["GGML_SRC"]).absolute()
build = root / "build/stock"
private = build / "private"
private.mkdir(exist_ok=True)
base = build / "bin/ggml-base.dll"
listing = subprocess.check_output(["dumpbin", "/nologo", "/exports", base], text=True)
names = re.findall(r"^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(\S+)", listing, re.M)
if "ggml_prec_get_src" not in names:
    raise ValueError("Unexpected ggml exports")
definition = private / "base.def"
definition.write_text("LIBRARY private-base.dll\nEXPORTS\n" + "\n".join(names) + "\n", encoding="ascii")
subprocess.run(
    ["lib", "/nologo", "/machine:x64", f"/def:{definition}", f"/out:{private / 'base.lib'}"], check=True
)
shutil.copyfile(base, root / "private-base.dll")
ninja = (build / "build.ninja").read_text(encoding="utf-8")
# The reference uses speed compression for this one CUDA image, size for the rest.
# Keep the math flags and source unchanged. Modify only this generated scratch graph.
unit_name = "fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_8.cu.obj"
blocks = ninja.split("\n\n")
pick = [i for i, block in enumerate(blocks)
        if block.startswith("build ") and block.partition(": ")[0].endswith(unit_name)]
if len(pick) != 1 or blocks[pick[0]].count("-compress-mode=size") != 1:
    raise ValueError("Unexpected flash attention compression rule")
blocks[pick[0]] = blocks[pick[0]].replace("-compress-mode=size", "-compress-mode=speed")
ninja = "\n\n".join(blocks)
(build / "build.ninja").write_text(ninja, encoding="utf-8")
template = re.search(r"^build [^\n]*\\ggml-cuda\.cu\.obj: [^\n]*\n(?:  .*?\n)+", ninja, re.M).group()
link = re.search(r"^build bin\\ggml-cuda\.dll: [^\n]*\n(?:  .*?\n)+", ninja, re.M).group()
if link.splitlines()[0].count(".cu.obj") != 153 or "compute_120a,sm_120a" not in template:
    raise ValueError("Unexpected CUDA graph or target in build.ninja")
items = ["include build.ninja\n"]
overlay = root / "prefill_ggml"
for unit in [overlay / "mmq.cu", root / "prefill_fused.cu"]:
    obj = "private/" + unit.name + ".obj"
    path = unit.as_posix().replace(":", "$:").replace(" ", "$ ")
    stanza = re.sub(
        r"^build .*?: (\S+) .*? \|\|", lambda m: f"build {obj}: {m[1]} {path} ||", template, count=1
    )
    stanza = re.sub(r"  DEP_FILE = .*", "  DEP_FILE = " + obj + ".d", stanza)
    stanza = stanza.replace(
        "  INCLUDES = ",
        f'  INCLUDES = -I"{overlay.as_posix()}" -I"{(upstream / "ggml/src/ggml-cuda").as_posix()}" ',
    )
    items.append(stanza)
    if unit.name == "mmq.cu":
        link, n = re.subn(r"\S+\\mmq\.cu\.obj\b", obj, link, count=1)
        if n != 1:
            raise ValueError("MMQ object missing")
    else:
        link = link.replace(
            ": CUDA_MODULE_LIBRARY_LINKER__ggml-cuda_Release ",
            ": CUDA_MODULE_LIBRARY_LINKER__ggml-cuda_Release " + obj + " ",
            1,
        )
for src, dest in [
    (r"bin\ggml-cuda.dll", "private/stock.dll"),
    (r"ggml\src\ggml-cuda\ggml-cuda.lib", "private/stock.lib"),
    (r"bin\ggml-cuda.pdb", "private/stock.pdb"),
    (r"CMakeFiles\ggml-cuda.rsp", "private/stock.rsp"),
    (r"ggml\src\ggml-base.lib", "private/base.lib"),
]:
    link = link.replace(src, dest)
(build / "stock.ninja").write_text("\n".join(items + [link]))
if (link.count(".cu.obj") != 154 or link.count("private/mmq.cu.obj") != 1
        or link.count("private/prefill_fused.cu.obj") != 1 or "private/base.lib" not in link
        or "ggml-base.lib" in link or "private/stock.dll" not in link):
    raise ValueError("Unsupported Ninja link format. Local build stopped.")
for unit in ("mmq.cu", "prefill_fused.cu"):
    if not any(item.startswith("build private/" + unit + ".obj:") and "prefill_ggml" in item for item in items):
        raise ValueError("Unsupported Ninja compile format")
subprocess.run(["ninja", "-d", "keeprsp", "-f", "stock.ninja", "-j",
                os.environ["CMAKE_BUILD_PARALLEL_LEVEL"], "private/stock.dll"], cwd=build, check=True)
shutil.copyfile(private / "stock.dll", root / "stock.dll")
# A local build exports the readable symbol names directly.
dlls = {}
for folder in ("", "decode", "planar", "packed", "pipeline", "context"):
    for p in sorted((root / folder).glob("*.dll")):
        dlls[p.relative_to(root).as_posix()] = dict(
            bytes=p.stat().st_size,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            command="build.cmd",
        )
(root / "build-manifest.json").write_text(
    json.dumps(dict(schema=1, aliases={}, dlls=dlls, build="local"), indent=2)
)
(root / "SHA256SUMS").write_text("".join(v["sha256"] + "  " + k + "\n" for k, v in dlls.items()))
