"""Fetch pinned inputs. A partial file is never a trusted input."""
import hashlib
import os
from pathlib import Path
import shutil
import stat
import time
import urllib.parse
import urllib.request
import zipfile

HOSTS = {"huggingface.co", "files.pythonhosted.org", "download-r2.pytorch.org", "codeload.github.com",
         "developer.download.nvidia.com", "download.visualstudio.microsoft.com"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_space(folder, need):
    free = shutil.disk_usage(folder).free
    if free < need:
        raise OSError(f"Free at least {(need-free)/1e9:.2f} GB more on {folder.anchor} and retry.")
    return free


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect for a pinned input")


def retrieve(item, cache, report, stop, opener=None):
    url, size, sha = item["url"], item["size"], item["sha256"]
    split = urllib.parse.urlsplit(url)
    if split.scheme != "https" or split.netloc not in HOSTS or Path(item["file"]).name != item["file"]:
        raise ValueError("Unexpected package origin")
    path = cache / item["file"]
    part = path.with_suffix(path.suffix + ".part")
    if path.is_file() and path.stat().st_size == size and digest(path) == sha:
        report("verified", item["file"], 0)
        return path
    check_space(cache, size + (64 << 20))
    opener = opener or urllib.request.build_opener(NoRedirect())
    report("download", url, size)
    for attempt in range(3):
        stop()
        try:
            start = part.stat().st_size if part.is_file() else 0
            start = start if start < size else 0
            headers = {"Range": f"bytes={start}-"} if start else {}
            with opener.open(urllib.request.Request(url, headers=headers), timeout=45) as response:
                if response.status == 200:
                    start = 0
                elif (response.status != 206
                      or response.headers.get("Content-Range") != f"bytes {start}-{size-1}/{size}"):
                    raise ValueError("Unexpected HTTP byte range")
                total = start
                with part.open("ab" if start else "wb") as dst:
                    while True:
                        stop()
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > size:
                            raise ValueError(f"Oversized download for {path.name}")
                        dst.write(block)
                        report("bytes", path.name, len(block))
                if total != size:
                    raise OSError(f"Interrupted download of {path.name}")
            if digest(part) != sha:
                # Discard only this disposable partial. Never activate mismatching bytes.
                part.unlink()
                raise ValueError(f"Checksum mismatch for {path.name}. Check your network and retry.")
            part.replace(path)
            return path
        except OSError:
            if attempt == 2:
                raise
            report("retry", path.name, attempt + 2)
            time.sleep(1 + attempt)


def extract(archive, dest, sha, revision=None, *, component=None):
    if digest(archive) != sha:
        raise ValueError("Archive checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        if revision and z.comment != revision.encode("ascii"):
            raise ValueError("Unexpected upstream revision")
        size = sum(i.file_size for i in z.filelist)
        if component:
            if (revision or archive.name != component["file"] or len(z.filelist) != component["members"]
                    or size != component["unpacked"] or size > 800 << 20):
                raise ValueError("Unexpected NVIDIA archive layout")
        elif len(z.filelist) > 8000 or size > 384 << 20:
            raise ValueError("Archive exceeds limits")
        members, names = [], set()
        for i in z.filelist:
            path = i.filename.removesuffix("/")
            parts = path.split("/")
            if (":" in path or len(path) > 500 or i.orig_filename != i.filename or path.casefold() in names
                    or any(not x or x.endswith((".", " ")) or os.path.isreserved(x) for x in parts)
                    or "\\" in path or stat.S_IFMT(i.external_attr >> 16) not in (0, stat.S_IFDIR, stat.S_IFREG)
                    or i.external_attr & 1024 or i.flag_bits & 1):
                raise ValueError("Unsafe archive member")
            names.add(path.casefold())
            if revision:
                if parts.pop(0) != "llama.cpp-" + revision:
                    raise ValueError("Unexpected source directory")
                if not parts or parts[0] not in ("CMakeLists.txt", "LICENSE", "cmake", "ggml", "include",
                                                "src", "vendor", "licenses"):
                    continue
            if component:
                if parts.pop(0) != archive.stem:
                    raise ValueError("Unexpected NVIDIA archive root")
                if not parts:
                    if not i.is_dir():
                        raise ValueError("Expected a component folder")
                    continue
                if parts == ["LICENSE"]:
                    parts = ["licenses", component["id"] + ".txt"]
                elif parts[0] not in ("bin", "nvvm", "include", "lib"):
                    continue  # omit samples and optional bindings
                if parts == ["bin", "__nvcc_device_query.exe"]:
                    continue
            if not i.is_dir():
                members.append((i, dest.joinpath(*parts)))
        dest.mkdir(exist_ok=bool(component))
        for i, target in members:
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
