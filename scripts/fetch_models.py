"""Download the models the multimodal tools need, once, so nothing downloads in the middle of a demo.

    python scripts/fetch_models.py                 # Kokoro (text to speech) + Whisper small and base.en
    python scripts/fetch_models.py --int8          # the smaller, faster Kokoro file (88 MB instead of 310 MB)
    python scripts/fetch_models.py --medium        # also Whisper medium (about 1.5 GB; the escalation target)
    python scripts/fetch_models.py --image         # also SD-Turbo for generate_image (about 2.5 GB; needs torch + diffusers installed)
    python scripts/fetch_models.py --edit          # also InstructPix2Pix for edit_image (about 2 GB, fp16 branch; same libraries)
    python scripts/fetch_models.py --edit-klein    # also FLUX.2 klein 4B, a stronger editor (about 16 GB; needs bitsandbytes and a newer diffusers)

Files go to models/ (git-ignored). Existing complete files are skipped, so it is safe to run again.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.multimodal.config import load_mm_config  # noqa: E402

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MIN_BYTES = {"kokoro-v1.0.onnx": 250e6, "kokoro-v1.0.int8.onnx": 70e6, "voices-v1.0.bin": 1e6}


def download(url: str, dest: Path, min_bytes: float) -> None:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  have     {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "neuroroute-fetch"})
    t0, got = time.time(), 0
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            print(f"\r  fetching {dest.name}: {got / 1e6:6.0f}" + (f" / {total / 1e6:.0f}" if total else "") + " MB", end="", flush=True)
    if got < min_bytes:
        part.unlink(missing_ok=True)
        raise SystemExit(f"\n{dest.name} came back too small ({got} bytes); the download probably failed. Try again.")
    part.replace(dest)
    print(f"\r  fetched  {dest.name} ({got / 1e6:.0f} MB in {time.time() - t0:.0f} s)            ")


def fetch_image_model(mm: dict, md: Path) -> None:
    """SD-Turbo (fp16 weights only) from Hugging Face into models/sd-turbo. huggingface_hub comes with faster-whisper, so it is already installed."""
    ig = mm["imagegen"]
    dest = md / ig["folder"]
    print(f"\nImage model ({ig['repo']} -> {dest})")
    if (dest / "model_index.json").exists() and any(dest.glob("unet/*.safetensors")):
        print("  have     image model")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("huggingface_hub is not installed (uv add huggingface_hub)") from None
    try:
        snapshot_download(ig["repo"], local_dir=str(dest), allow_patterns=["*.json", "*.txt", "*fp16.safetensors"])
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"  FAILED   image model: {e.__class__.__name__}: {str(e)[:200]}") from None
    print("  fetched  image model")


def fetch_edit_model(mm: dict, md: Path) -> None:
    """InstructPix2Pix from the repository's fp16 branch into models/instruct-pix2pix: only the small half-precision weights are
    taken (the two 7.7 GB full checkpoints in the repository root and the safety checker are skipped on purpose)."""
    ie = mm["imageedit"]
    dest = md / ie["folder"]
    print(f"\nImage editing model ({ie['repo']} @ {ie['revision']} -> {dest})")
    if (dest / "model_index.json").exists() and any(dest.glob("unet/*.safetensors")):
        print("  have     image editing model")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("huggingface_hub is not installed (uv add huggingface_hub)") from None
    try:
        snapshot_download(ie["repo"], revision=ie["revision"], local_dir=str(dest),
                          allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
                                          "unet/*.json", "unet/*.safetensors", "vae/*.json", "vae/*.safetensors",
                                          "text_encoder/*.json", "text_encoder/*.safetensors"])
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"  FAILED   image editing model: {e.__class__.__name__}: {str(e)[:200]}") from None
    if not any(dest.glob("unet/*.safetensors")):
        raise SystemExit("  FAILED   image editing model: the download finished but no unet weights were found; run it again")
    print("  fetched  image editing model")


def klein_complete(dest: Path) -> bool:
    """Is every weights file there? A folder with an index (the text encoder is split into shards) needs every shard it lists, at least
    as large as the total the index declares; a single-file folder needs its safetensors. 'Some file exists' is not enough: a download that
    ran out of disk leaves one shard behind."""
    import json
    if not (dest / "model_index.json").exists():
        return False
    for folder in ("transformer", "text_encoder"):
        d = dest / folder
        index = d / "model.safetensors.index.json"
        if index.exists():
            try:
                meta = json.loads(index.read_text())
                shards = set(meta["weight_map"].values())
                total = int(meta.get("metadata", {}).get("total_size", 0))
            except (ValueError, KeyError, OSError):
                return False
            files = [d / name for name in shards]
            if not shards or not all(f.exists() for f in files) or sum(f.stat().st_size for f in files) < total:
                return False
        elif not any(d.glob("*.safetensors")):
            return False
    return True


def fetch_klein_model(mm: dict, md: Path) -> None:
    """FLUX.2 [klein] 4B (Apache 2.0) into models/flux2-klein-4b: the diffusers folders only. The repository root also holds a 7.75 GB
    single-file copy of the transformer that diffusers does not use, so it is skipped. Total about 16 GB (transformer 7.75, text encoder 8.05)."""
    k = mm["imageedit"]["klein"]
    dest = md / k["folder"]
    print(f"\nFLUX.2 klein 4B ({k['repo']} -> {dest}), about 16 GB")
    if klein_complete(dest):
        print("  have     FLUX.2 klein")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("huggingface_hub is not installed (uv add huggingface_hub)") from None
    try:
        snapshot_download(k["repo"], local_dir=str(dest),
                          allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "transformer/*", "vae/*", "text_encoder/*"])
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"  FAILED   FLUX.2 klein: {e.__class__.__name__}: {str(e)[:200]} (a restart resumes the download)") from None
    if not klein_complete(dest):
        raise SystemExit("  FAILED   FLUX.2 klein: the download finished but the weights were not found or are incomplete; run it again")
    print("  fetched  FLUX.2 klein")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", action="store_true", help="use kokoro-v1.0.int8.onnx")
    ap.add_argument("--medium", action="store_true", help="also fetch Whisper medium")
    ap.add_argument("--image", action="store_true", help="also fetch the SD-Turbo image model (generate_image)")
    ap.add_argument("--edit", action="store_true", help="also fetch the InstructPix2Pix model (edit_image)")
    ap.add_argument("--edit-klein", action="store_true", help="also fetch FLUX.2 klein 4B (a stronger edit_image engine, about 16 GB)")
    args = ap.parse_args()
    mm = load_mm_config()
    md: Path = mm["models_dir"]
    md.mkdir(parents=True, exist_ok=True)
    model = "kokoro-v1.0.int8.onnx" if args.int8 else mm["tts"]["model"]
    print(f"models directory: {md}\n\nKokoro")
    for name in (model, mm["tts"]["voices"]):
        download(BASE + name, md / name, MIN_BYTES.get(name, 1e6))
    if args.int8:
        print(f"\nNOTE: set tts.model to {model} in multimodal.yaml to use it.")

    print("\nWhisper")
    from neuroroute.multimodal.tools.asr import FasterWhisperEngine
    eng = FasterWhisperEngine(md, mm["asr"]["device"], mm["asr"]["compute_type"])
    sizes = [mm["asr"]["sizes"]["small"], mm["asr"]["verify_size"]] + ([mm["asr"]["sizes"]["medium"]] if args.medium else [])
    for size in dict.fromkeys(sizes):
        t = time.time()
        try:
            eng._model(size)
            print(f"  ready    whisper {size} ({time.time() - t:.0f} s)")
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED   whisper {size}: {e}")
    if args.image:
        fetch_image_model(mm, md)
    if args.edit:
        fetch_edit_model(mm, md)
    if args.edit_klein:
        fetch_klein_model(mm, md)
    print("\ndone. Next: python scripts/smoke_tools.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())