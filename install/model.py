"""Optional model setup, kept separate from program activation."""
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request
import uuid

from assets import check_space, retrieve


class ModelRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        domain = target.hostname or ""
        if target.scheme != "https" or not (domain == "huggingface.co" or
                                           domain.endswith((".huggingface.co", ".hf.co"))):
            raise ValueError("Unexpected model download destination")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def select(paths, ask, report, stop):
    data = paths.CACHE
    data.mkdir(exist_ok=True)
    record = data / "model.json"
    if record.exists():
        print("Existing model selection preserved. Run .\\horizon.cmd fetch --gguf PATH to change it.")
    choice = ask("Model (optional): [1] use my file  [2] download  [Enter] later: ").strip()
    report("model_choice", "optional", choice if choice in ("1", "2") else "later")
    if choice == "1":
        path = Path(ask("Drop the GGUF here and press Enter: ").strip().strip('"')).resolve(strict=True)
    elif choice == "2":
        path = data / paths.NAME
        if not path.exists():
            print(f"Unsloth GGUF from Hugging Face, {paths.SIZE/1e9:.2f} GB to {path}")
            if ask("Download this model now? [y/N] ").strip().lower() not in ("y", "yes"):
                return False
            check_space(data, paths.SIZE + (128 << 20))
            item = dict(file=paths.NAME, size=paths.SIZE, sha256=paths.SHA, url=paths.URL)
            folder = data / "pending"
            folder.mkdir(exist_ok=True)
            part = retrieve(item, folder, report, stop, urllib.request.build_opener(ModelRedirect()))
            paths.verify_model(part)
            part.rename(path)
    else:
        return False
    print("Checking the model file. This may take a minute.")
    paths.verify_model(path)
    tmp = data / (uuid.uuid4().hex + ".json")
    tmp.write_text(json.dumps(dict(path=str(path), sha256=paths.SHA)), encoding="utf8")
    tmp.replace(record)
    print("Model file verified. Hardware and inference have not been tested.")
    return True
