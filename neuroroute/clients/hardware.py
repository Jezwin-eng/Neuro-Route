"""Static fit checks: does a slot lineup respect the hardware restrictions?

These are heuristics (Q4 weights ~= params * 0.58 GB + a flat KV allowance). They
catch obvious mistakes (a 14B model on 6 GB) when a model is swapped in models.yaml.
They do NOT replace measuring with nvidia-smi / htop.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config, SlotConfig

# The estimate is a heuristic (+-10%). Slightly over budget is a WARN (measure it);
# clearly over (e.g. a 14B model on 6 GB) is an ERROR.
OVERSHOOT_ERROR = 1.15


@dataclass
class Finding:
    level: str   # "ERROR" | "WARN" | "INFO"
    slot: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level}] {self.slot}: {self.message}"


def est_footprint_gb(cfg: Config, s: SlotConfig) -> float:
    """Estimated resident memory (weights + KV allowance) for a slot, in GB."""
    hw = cfg.hardware
    return s.size_weight * hw.q4_gb_per_bparam + hw.kv_allowance_gb


def check_slots(cfg: Config) -> list[Finding]:
    hw = cfg.hardware
    out: list[Finding] = []
    owners = {n: s for n, s in cfg.slots.items() if not s.same_weights_as}

    for n, s in owners.items():
        fp = est_footprint_gb(cfg, s)
        if s.device == "gpu":
            if fp > hw.usable_vram_gb * OVERSHOOT_ERROR:
                out.append(Finding("ERROR", n, f"est. {fp:.1f} GB (weights+KV) exceeds usable VRAM {hw.usable_vram_gb} GB by more than {OVERSHOOT_ERROR - 1:.0%}"))
            elif fp > 0.9 * hw.usable_vram_gb:
                out.append(Finding("WARN", n, f"est. {fp:.1f} GB vs {hw.usable_vram_gb} GB usable: borderline, layers may spill to CPU (slow). "
                                              f"Confirm gpu_fraction ~1.0 in scripts/measure.py output / nvidia-smi at ctx={s.ctx}"))
            if n == "large" and s.ctx > hw.large_max_ctx:
                out.append(Finding("ERROR", n, f"ctx {s.ctx} > {hw.large_max_ctx}; the KV cache will not fit"))
        else:
            if s.size_weight > hw.cpu_max_params_b:
                out.append(Finding("WARN", n, f"{s.size_weight}B on CPU is above ~{hw.cpu_max_params_b}B; expect slow tokens/s"))

    # Residency: which GPU models can co-exist?
    gpu = {n: est_footprint_gb(cfg, s) for n, s in owners.items() if s.device == "gpu"}
    heavy = [n for n, g in gpu.items() if g > hw.heavy_gpu_model_gb]
    if len(heavy) > 1:
        out.append(Finding("INFO", "+".join(heavy),
                           "multiple heavy GPU models cannot co-reside; expect swap cost between them (measure it)"))
    if gpu and sum(gpu.values()) > hw.usable_vram_gb:
        out.append(Finding("INFO", "gpu", f"combined GPU footprint {sum(gpu.values()):.1f} GB > {hw.usable_vram_gb} GB: swaps expected"))

    # System RAM budget: CPU-resident models + embedder (+ ~3 GB for OS/Python/index)
    cpu_gb = sum(est_footprint_gb(cfg, s) for s in owners.values() if s.device == "cpu") + cfg.embedder.size_gb + 3.0
    if cpu_gb > hw.ram_budget_gb:
        out.append(Finding("ERROR", "ram", f"est. {cpu_gb:.1f} GB > RAM budget {hw.ram_budget_gb} GB"))

    # Required roles exist
    for need in ("small", "large"):
        if need not in cfg.slots:
            out.append(Finding("ERROR", need, "required slot is missing"))
    if "verifier" in cfg.slots and cfg.slots["verifier"].same_weights_as:
        out.append(Finding("INFO", "verifier", f"separate role/prompt, same weights as {cfg.slots['verifier'].same_weights_as!r} (not an independent checkpoint)"))

    # Stale measurements (model changed since the last measure run)
    for n, s in owners.items():
        if s.measurement_stale:
            out.append(Finding("WARN", n, f"no valid measurement for {s.name!r}: re-run scripts/measure.py, redo baselines, calibration and thresholds (checklist step 6)"))
    return out
