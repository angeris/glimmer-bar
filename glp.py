"""Optional Weightless GLPv3 steering for the Glimmer 1.5 target."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP"
REVISION = "f362c111c3bc4134f6b05e53a37eb2007817ee7f"
FILENAME = "muse-glimmer-15-ref-last-L4-51-a09-v3.gguf"
DIGEST = "b9a5a0cbb30ff7381d68d202e514e70eed440e66d76d19bb22e889a983dbdb26"
STRENGTH = 0.9
PROFILE = f"glp:{DIGEST}:{STRENGTH}:"
FIRST_LAYER, LAYERS, WIDTH = 4, 48, 6656


def verified(path):
    # Pin the entire GGUF, including its metadata, tensor order and offsets.
    # This is deliberately a reader for one artifact, not arbitrary GGUF input.
    with path.open("rb") as src:
        data = src.read(1_282_240 + 1)
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected Glimmer GLP file")
    return data


def install(folder, source=None):
    """Only the explicit menu action can initiate a download."""
    path = folder / FILENAME
    if source is None:
        from huggingface_hub import hf_hub_download
        source = Path(hf_hub_download(REPO, FILENAME, revision=REVISION))
    data = verified(source)
    if source == path:
        return
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        dest = Path(tmp) / FILENAME
        dest.write_bytes(data)
        dest.chmod(0o600)
        dest.replace(path)


def directions(folder):
    if not (folder / "glp.enabled").is_file():
        return None
    import mlx.core as mx
    import numpy as np

    # direction.4 through direction.51 are contiguous FP32 vectors at the
    # end of this exact file. Tensor numbers are zero-based target layer IDs.
    payload = verified(folder / FILENAME)
    offset = len(payload) - LAYERS * WIDTH * 4
    vectors = np.frombuffer(payload, dtype="<f4", offset=offset).reshape(LAYERS, WIDTH)
    return {i: mx.array(row) for i, row in enumerate(vectors, FIRST_LAYER)}


if __name__ == "__main__":
    import sys
    from huggingface_hub.errors import HfHubHTTPError

    try:
        install(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    except HfHubHTTPError as exc:
        sys.exit(2 if getattr(exc.response, "status_code", None) in (401, 403) else 1)
    except ValueError:
        sys.exit(3)
