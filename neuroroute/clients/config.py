"""Load models.yaml (+ measurements.json) into typed config objects."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "models.yaml"
DEFAULT_MEASUREMENTS = REPO_ROOT / "measurements.json"

LLM_SLOTS = ("small", "medium", "large", "verifier")


@dataclass
class SlotConfig:
    slot: str
    name: str
    device: str                      # "cpu" | "gpu"
    ctx: int
    max_new_tokens: int
    size_weight: float
    keep_alive: int | str = "5m"
    think: bool | None = None
    prompt: str | None = None        # prompt file (verifier role)
    same_weights_as: str | None = None
    # filled from measurements.json when present and not stale
    measured_tok_s: float | None = None
    measurement_stale: bool = False


@dataclass
class RuntimeConfig:
    ollama_url: str = "http://localhost:11434"
    request_timeout_s: float = 600.0
    temperature: float = 0.0
    seed: int = 42
    cold_load_threshold_ms: float = 250.0
    cost_w_in: float = 0.1
    cost_w_out: float = 1.0
    cache_path: str = "data/cache/responses.sqlite"
    trace_dir: str = "runs"
    swap_penalty_s: float | None = None


@dataclass
class HardwareConfig:
    gpu_vram_gb: float = 6.0
    usable_vram_gb: float = 5.2
    ram_gb: float = 16.0
    ram_budget_gb: float = 10.0
    q4_gb_per_bparam: float = 0.58
    kv_allowance_gb: float = 0.6
    heavy_gpu_model_gb: float = 3.0
    cpu_max_params_b: float = 2.0
    large_max_ctx: int = 4096


@dataclass
class EmbedderConfig:
    name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    size_gb: float = 0.1
    size_weight: float = 0.022   # params in billions, for the cost proxy


@dataclass
class Config:
    slots: dict[str, SlotConfig]
    runtime: RuntimeConfig
    hardware: HardwareConfig
    embedder: EmbedderConfig
    root: Path = REPO_ROOT

    def resolve_path(self, rel: str | Path) -> Path:
        """Paths in models.yaml are relative to the repo root, not the current directory."""
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    def resolve(self, slot: str) -> SlotConfig:
        """Return the slot that actually owns the weights (follows same_weights_as)."""
        if slot not in self.slots:
            raise KeyError(f"unknown slot {slot!r}; known: {sorted(self.slots)}")
        cfg = self.slots[slot]
        seen = {slot}
        while cfg.same_weights_as:
            nxt = cfg.same_weights_as
            if nxt in seen or nxt not in self.slots:
                raise ValueError(f"bad same_weights_as chain at slot {slot!r}")
            seen.add(nxt)
            cfg = self.slots[nxt]
        return cfg


def _build_slot(slot: str, raw: dict[str, Any]) -> SlotConfig:
    if "same_weights_as" in raw:
        return SlotConfig(
            slot=slot, name="", device="", ctx=0, max_new_tokens=0, size_weight=0.0,
            same_weights_as=raw["same_weights_as"], prompt=raw.get("prompt"),
        )
    missing = [k for k in ("name", "device", "ctx", "max_new_tokens", "size_weight") if k not in raw]
    if missing:
        raise ValueError(f"slot {slot!r} is missing fields: {missing}")
    if raw["device"] not in ("cpu", "gpu"):
        raise ValueError(f"slot {slot!r}: device must be 'cpu' or 'gpu', got {raw['device']!r}")
    return SlotConfig(
        slot=slot,
        name=str(raw["name"]),
        device=raw["device"],
        ctx=int(raw["ctx"]),
        max_new_tokens=int(raw["max_new_tokens"]),
        size_weight=float(raw["size_weight"]),
        keep_alive=raw.get("keep_alive", "5m"),
        think=raw.get("think"),
        prompt=raw.get("prompt"),
    )


def load_measurements(path: Path = DEFAULT_MEASUREMENTS) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def load_config(
    path: Path | str = DEFAULT_CONFIG,
    measurements_path: Path | str = DEFAULT_MEASUREMENTS,
) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    slots = {s: _build_slot(s, v) for s, v in (raw.get("slots") or {}).items()}
    runtime = RuntimeConfig(**(raw.get("runtime") or {}))
    hardware = HardwareConfig(**(raw.get("hardware") or {}))
    embedder = EmbedderConfig(**(raw.get("embedder") or {}))
    cfg = Config(slots=slots, runtime=runtime, hardware=hardware, embedder=embedder,
                 root=path.resolve().parent)

    # Merge measurements. Keyed by model name: a changed model makes them stale.
    meas = load_measurements(Path(measurements_path))
    per_model = meas.get("models", {})
    for s in slots.values():
        if s.same_weights_as:
            continue
        m = per_model.get(s.name)
        if m is None:
            s.measurement_stale = bool(per_model)  # measured something, but not this model
        else:
            s.measured_tok_s = m.get("tok_per_s")
    swap = meas.get("swap", {})
    pair = swap.get("pair")
    cur = {cfg.slots[k].name for k in ("medium", "large") if k in cfg.slots and not cfg.slots[k].same_weights_as}
    if swap and pair and set(pair) == cur:
        runtime.swap_penalty_s = swap.get("mean_s")
    return cfg
