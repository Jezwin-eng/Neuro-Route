"""Download the models the multimodal tools need, once, so nothing downloads in the middle of a demo.

    python scripts/fetch_models.py                 # Kokoro (text to speech) + Whisper small and base.en
    python scripts/fetch_models.py --int8          # the smaller, faster Kokoro file (88 MB instead of 310 MB)
    python scripts/fetch_models.py --medium        # also Whisper medium (about 1.5 GB; the escalation target)
    python scripts/fetch_models.py --image         # also SD-Turbo for generate_image (about 2.5 GB; needs torch + diffusers installed)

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", action="store_true", help="use kokoro-v1.0.int8.onnx")
    ap.add_argument("--medium", action="store_true", help="also fetch Whisper medium")
    ap.add_argument("--image", action="store_true", help="also fetch the SD-Turbo image model (generate_image)")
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
    print("\ndone. Next: python scripts/smoke_tools.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())