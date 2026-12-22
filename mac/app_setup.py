"""Resolve the Mac app's model files before opening the API."""
import os
import sys
import threading
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache
from huggingface_hub.constants import HF_HUB_CACHE
from tqdm import tqdm

from glimmer import MODEL_PATHS, REPO, TARGET_REV, model_files


class Progress(tqdm):
    def display(self, *args, **kwargs):
        # Xet reports network transfer and file completion separately.
        if self.total and not self.desc.endswith("downloading bytes"):
            print(f"Progress {self.n / self.total:.0%}")


def prepare():
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    cache = Path(HF_HUB_CACHE)
    if folder:
        if not folder.is_dir() or not os.access(folder, os.R_OK | os.X_OK):
            sys.exit("Model folder unavailable")
        # Selecting a cached snapshot should also find its sibling assistant.
        repo = "models--" + REPO.replace("/", "--")
        if folder.parent.name == "snapshots" and folder.parent.parent.name == repo:
            folder = folder.parent.parent
        if folder.name == repo and (folder / "snapshots").is_dir():
            folder = folder.parent
        if folder == cache or (folder / repo).is_dir():
            cache, folder = folder, None

    files = [(REPO, name, TARGET_REV) for name in ("tokenizer.json", "chat_template.jinja")]
    missing = []
    for repo, name, rev in files + model_files() + model_files(draft=True):
        path = folder / name if folder else try_to_load_from_cache(repo, name, revision=rev, cache_dir=cache)
        if isinstance(path, (Path, str)) and Path(path).is_file():
            MODEL_PATHS[name] = str(path)
        else:
            missing.append((repo, name, rev))
    if missing:
        if folder and not os.access(folder, os.W_OK):
            sys.exit("Model folder is read-only")
        print(f"Download required {folder or cache}")
        if sys.stdin.readline() != "download\n":
            sys.exit()

    # Even a force quit closes the parent's end of the pipe and releases the GPU.
    def watch_app():
        sys.stdin.buffer.read(1)
        os._exit(0)

    threading.Thread(target=watch_app, daemon=True).start()
    for i, (repo, name, rev) in enumerate(missing, 1):
        print(f"Downloading file {i} of {len(missing)}")
        MODEL_PATHS[name] = hf_hub_download(repo, name, revision=rev, cache_dir=cache,
                                            local_dir=folder, tqdm_class=Progress)
