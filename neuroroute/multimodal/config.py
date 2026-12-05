"""Settings for the multimodal tools: defaults here, overridden by multimodal.yaml at the repo root."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]

DEFAULTS: dict[str, Any] = {
    "models_dir": "models",
    "ollama_url": "http://localhost:11434",
    "vision": {"model": "qwen3-vl:4b-instruct", "max_side": 1024, "num_predict": 400, "keep_alive": "2m", "timeout_s": 180},
    "planner": {"enabled": True, "model": "qwen3:4b-instruct-2507-q4_K_M", "num_ctx": 8192, "num_predict": 1200, "keep_alive": "5m",
                "timeout_s": 120, "peek_chars": 700},
    "asr": {"device": "cpu", "compute_type": "int8", "sizes": {"small": "small", "medium": "medium"},
            "verify_size": "base.en"},
    "tts": {"model": "kokoro-v1.0.onnx", "voices": "voices-v1.0.bin", "max_chars": 1200, "chunk_chars": 280},
    "imagegen": {"folder": "sd-turbo", "repo": "stabilityai/sd-turbo", "steps": 2, "size": 512, "offload": True, "free_gpu": True},
    "imageedit": {"engine": "pix2pix", "folder": "instruct-pix2pix", "repo": "timbrooks/instruct-pix2pix", "revision": "fp16", "steps": 20,
                  "max_side": 512, "offload": True, "free_gpu": True, "verify_with_vision": True, "max_rounds": 3, "critic_model": "",
                  "klein": {"folder": "flux2-klein-4b", "repo": "black-forest-labs/FLUX.2-klein-4B", "steps": 4, "max_side": 512}},
    "limits": {"max_audio_seconds": 600, "doc_pages": 100, "context_chars": 7000},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_mm_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    p = Path(path) if path else ROOT / "multimodal.yaml"
    data = yaml.safe_load(p.read_text()) if p.exists() else {}
    cfg = _merge(DEFAULTS, data or {})
    cfg = _merge(cfg, overrides or {})
    md = Path(cfg["models_dir"])
    cfg["models_dir"] = md if md.is_absolute() else ROOT / md
    return cfg