"""generate_image: text to image with SD-Turbo (diffusers, GPU, a few steps), plus a verifier that rejects blank pictures.

Needs torch and diffusers (`uv add torch diffusers transformers accelerate`) and the weights (`python scripts/fetch_models.py --image`).
Neither is imported until the first picture is asked for. The engine is a Protocol so tests inject a fake and the tool never needs a GPU."""

from __future__ import annotations

import importlib.util
import re
import time
from pathlib import Path
from typing import Any, Protocol

from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolError, ToolResult, Value
from .common import out_path

# Pictures this tool will not make, whoever asks (a person, or text inside a file that a person confirmed).
BLOCKED = re.compile(r"\b(nude|naked|nudes|nsfw|porn\w*|erotic\w*|sexual\w*|explicit\s+sex|lingerie|topless|deepfakes?|"
                     r"(?:child|children|kid|kids|minor|teen|teenage|underage|loli\w*)\W+(?:\w+\W+){0,6}(?:nude|naked|sexual\w*|undress\w*))\b", re.I)


def libraries_present() -> bool:
    """Are torch and diffusers installed? (find_spec: nothing is imported, so this is instant and safe to call at start-up.)"""
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers"))


class ImageEngine(Protocol):
    last_load_ms: float

    def generate(self, prompt: str, seed: int, steps: int, size: int) -> Any: ...      # returns a PIL image


def unload_ollama_models(url: str, timeout: float = 4.0) -> list[str]:
    """Ask Ollama to drop every model it is holding in GPU memory (planner, vision...). They reload on their next use.
    On a 6 GB card the image model needs the room; returns the names that were unloaded ([] if Ollama is unreachable)."""
    import json
    import urllib.request
    base = url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/ps", timeout=timeout) as r:
            names = [m.get("name") or m.get("model") for m in json.load(r).get("models", [])]
        for n in filter(None, names):
            req = urllib.request.Request(f"{base}/api/generate", json.dumps({"model": n, "keep_alive": 0}).encode(), {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=timeout).read()
        return [n for n in names if n]
    except Exception:  # noqa: BLE001  best effort: if it cannot be done the generation just tries anyway
        return []


class DiffusersImageEngine:
    """SD-Turbo through diffusers. Offload keeps only the running part in GPU memory; if that still runs out of memory the pipeline is
    reloaded with sequential offload (slowest, smallest) and the picture is tried once more."""

    FETCH_CMD = "python scripts/fetch_models.py --image"          # shown when the weights are missing (the editing engine overrides it)
    LABEL = "image"

    def __init__(self, models_dir: Path, folder: str = "sd-turbo", offload: bool = True):
        self.path, self.offload = Path(models_dir) / folder, offload
        self.mode = "model" if offload else "gpu"            # gpu | model | sequential
        self._pipe = None
        self.last_load_ms = 0.0

    # -- the parts that need torch (kept small so the retry logic around them can be tested without it) ------------------------------
    def _build(self):
        import torch
        from diffusers import AutoPipelineForText2Image
        use_gpu = torch.cuda.is_available()
        dt = torch.float16 if use_gpu else torch.float32
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(str(self.path), dtype=dt, variant="fp16", local_files_only=True)
        except TypeError:                                      # an older diffusers that only knows torch_dtype
            pipe = AutoPipelineForText2Image.from_pretrained(str(self.path), torch_dtype=dt, variant="fp16", local_files_only=True)
        if use_gpu:
            if self.mode == "sequential":
                pipe.enable_sequential_cpu_offload()
            elif self.mode == "model":
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def _run(self, pipe, prompt: str, seed: int, steps: int, size: int):
        import torch
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0, height=size, width=size, generator=gen).images[0]

    def _free_gpu(self) -> None:
        import gc
        self._pipe = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @staticmethod
    def _is_oom(e: Exception) -> bool:
        return "out of memory" in str(e).lower() or e.__class__.__name__ == "OutOfMemoryError"

    # -- public ---------------------------------------------------------------------------------------------------------------------
    def _load(self):
        if self._pipe is None:
            if not (self.path / "model_index.json").exists():
                raise ToolError(f"the {self.LABEL} model is not downloaded ({self.path.name}); run: {self.FETCH_CMD}")
            t = time.perf_counter()
            try:
                self._pipe = self._build()
            except ImportError:
                raise ToolError("torch/diffusers are not installed (uv add torch diffusers transformers accelerate)") from None
            except ToolError:                                  # an engine that already wrote its own message (a subclass's _build)
                raise
            except Exception as e:  # noqa: BLE001
                if self._is_oom(e) and self.mode != "sequential":
                    self.mode = "sequential"
                    self._free_gpu()
                    return self._load()
                raise ToolError(f"could not start the {self.LABEL} model ({e.__class__.__name__}: {str(e)[:160]})") from None
            self.last_load_ms += (time.perf_counter() - t) * 1000
        return self._pipe

    def _record_failure(self, e: Exception) -> str:
        """Write the full traceback next to the models (last_error.txt) so a one-line message in the app can be diagnosed; returns ' at file:line'."""
        import traceback
        try:
            (self.path.parent / "last_error.txt").write_text(f"{self.LABEL}: {e.__class__.__name__}: {e}\n\n" + "".join(traceback.format_exception(e)))
            last = traceback.extract_tb(e.__traceback__)[-1]
            return f" at {Path(last.filename).name}:{last.lineno} (full trace: {self.path.parent / 'last_error.txt'})"
        except Exception:  # noqa: BLE001  diagnostics must never hide the real error
            return ""

    def _after_failure(self, e: Exception) -> None:
        """Hook: called after a failure that was not an out-of-memory error, before the error is raised. The base engine keeps its pipeline."""

    def _guarded(self, run):
        """run(pipe) with the out-of-memory ladder: on OOM reload with sequential offload (smallest footprint) and try once more."""
        self.last_load_ms = 0.0
        pipe = self._load()
        for attempt in (1, 2):
            try:
                result = run(pipe)
                self._free_gpu_cache()
                return result
            except Exception as e:  # noqa: BLE001
                if not self._is_oom(e):
                    where = self._record_failure(e)
                    self._after_failure(e)
                    raise ToolError(f"{self.LABEL} generation failed ({e.__class__.__name__}: {str(e)[:160]}){where}") from None
                if attempt == 2 or self.mode == "sequential":
                    self._free_gpu()
                    raise ToolError("the GPU ran out of memory even with the smallest setting (close other GPU programs, or use a smaller picture)") from None
                self.mode = "sequential"                       # reload with the smallest memory footprint and try once more
                self._free_gpu()
                t = time.perf_counter()
                pipe = self._load()
                self.last_load_ms += (time.perf_counter() - t) * 1000
        raise ToolError(f"{self.LABEL} generation failed")     # unreachable; keeps the return type honest

    def generate(self, prompt: str, seed: int, steps: int, size: int):
        return self._guarded(lambda pipe: self._run(pipe, prompt, seed, steps, size))

    def _free_gpu_cache(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def picture_spread(path: Path) -> float:
    """Standard deviation of the pixel values: a blank, black or flat picture is close to 0."""
    from PIL import Image, ImageStat
    with Image.open(path) as im:
        return float(ImageStat.Stat(im.convert("L")).stddev[0])


def make_generate_image(spec: ToolSpec, engine: ImageEngine, steps: int = 2, size: int = 512, before=None) -> Tool:
    """before: called just before a picture is made (the app passes a function that unloads Ollama's models to free GPU memory)."""
    seeds = {"seed1": 7, "seed2": 1234}

    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        prompt = re.sub(r"\s+", " ", str(params["prompt"])).strip()
        if not prompt:
            raise ToolError("there is nothing to draw: the description is empty")
        if BLOCKED.search(prompt):
            raise ToolError("I will not generate that kind of picture")
        unloaded = before() if before is not None else []
        img = engine.generate(prompt, seeds.get(variant, 7), steps, size)
        out = out_path(ctx, "image", "png")
        img.save(out)
        load = engine.last_load_ms
        return ToolResult(Value("image", path=out, meta={"prompt": prompt, "size": f"{img.size[0]}x{img.size[1]}"}), model="sd-turbo",
                          load_ms=load, cold=load > 250, meta={"prompt": prompt, "steps": steps, **({"unloaded": unloaded} if unloaded else {})})

    def verify(ctx: ToolContext, ins: list[Value], params: dict, out: Value) -> float:
        spread = picture_spread(out.path)
        return min(1.0, spread / 25.0)                 # a real picture has plenty of variation; black or flat output scores near 0 and is retried
    return Tool(spec, run, verify)