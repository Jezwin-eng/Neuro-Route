"""edit_image: change an uploaded picture by following a written instruction ("make it night", "give him a hat"), with InstructPix2Pix.

Needs the same libraries as generate_image (`uv add torch diffusers transformers accelerate`) and the weights
(`python scripts/fetch_models.py --edit`, about 2 GB). Nothing is imported until the first edit is asked for. The engine is a
Protocol, so tests inject a fake and the tool never needs a GPU.

Two engines sit behind the same interface (config imageedit.engine): "pix2pix" (InstructPix2Pix, 2 GB, the proven default) and "klein"
(FLUX.2 [klein] 4B, Apache 2.0, with its transformer and text encoder quantised to 4 bits so they fit a 6 GB card; python scripts/
fetch_models.py --edit-klein, then scripts/try_klein.py to see it work on your machine before switching). klein is NOT yet tested on a GPU.

What the check does and does not do: the verifier looks at the PICTURE, not at whether the edit is right. It scores low when the output
is flat/blank, when nothing visibly changed (the retry then asks for a stronger edit with a new seed), or when the picture changed
almost completely (the edit destroyed it). It cannot tell whether the hat is a hat.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Protocol

from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolError, ToolResult, Value
from .common import out_path
from .imagegen import BLOCKED, DiffusersImageEngine, picture_spread

MAX_INSTRUCTION_CHARS = 300      # the text encoder reads about 77 tokens; more is silently ignored, so cut it and say so

# ladder variant -> (seed, text guidance, image guidance). A LOWER image guidance lets the model move further from the original.
# Picked by eye with scripts/tune_edit.py on ONE photo, seed 7 and two prompts (so in-sample): below image guidance 2.0 the model often
# replaced the person's face; at 2.0-2.5 the face stayed and the hat appeared, with some colour spilling onto clothes and furniture.
# Higher image guidance may weaken whole-picture edits ("make it night"); re-run the tuner on your own pictures before relying on it.
VARIANTS = {"default": (7, 7.5, 2.5), "strong": (1234, 10.0, 2.0)}


class EditEngine(Protocol):
    last_load_ms: float

    def edit(self, image: Any, instruction: str, seed: int, steps: int, guidance: float, image_guidance: float) -> Any: ...   # PIL in, PIL out


def prepare_image(path: Path, max_side: int = 512, multiple: int = 8) -> tuple[Any, tuple[int, int]]:
    """(RGB picture shrunk so its longest side is at most max_side and both sides are multiples of `multiple` (8 for InstructPix2Pix, 16 for
    FLUX.2), the original (w, h)).
    EXIF rotation is applied. Small pictures are not enlarged. A transparent picture is flattened onto white."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        orig = im.size
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            flat = Image.new("RGB", im.size, (255, 255, 255))
            flat.paste(im, mask=im.getchannel("A"))
            im = flat
        else:
            im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        w, h = max(multiple, im.width // multiple * multiple), max(multiple, im.height // multiple * multiple)
        if (w, h) != im.size:
            im = im.resize((w, h))
        return im.copy(), orig


class DiffusersEditEngine(DiffusersImageEngine):
    """InstructPix2Pix through diffusers; the memory handling (offload, out-of-memory retry) is the image generator's."""

    FETCH_CMD = "python scripts/fetch_models.py --edit"
    LABEL = "image editing"

    def __init__(self, models_dir: Path, folder: str = "instruct-pix2pix", offload: bool = True):
        super().__init__(models_dir, folder, offload)

    def _build(self):
        import torch
        from diffusers import StableDiffusionInstructPix2PixPipeline
        use_gpu = torch.cuda.is_available()
        dt = torch.float16 if use_gpu else torch.float32
        kw = dict(safety_checker=None, requires_safety_checker=False, local_files_only=True)      # the word list in this file is the filter
        try:
            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(str(self.path), dtype=dt, **kw)
        except TypeError:                                      # an older diffusers that only knows torch_dtype
            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(str(self.path), torch_dtype=dt, **kw)
        if use_gpu:
            if self.mode == "sequential":
                pipe.enable_sequential_cpu_offload()
            elif self.mode == "model":
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def edit(self, image, instruction: str, seed: int, steps: int, guidance: float, image_guidance: float):
        def run(pipe):
            import torch
            gen = torch.Generator(device="cpu").manual_seed(seed)
            return pipe(prompt=instruction, image=image, num_inference_steps=steps, guidance_scale=guidance,
                        image_guidance_scale=image_guidance, generator=gen).images[0]
        return self._guarded(run)


class DiffusersKleinEngine(DiffusersImageEngine):
    """FLUX.2 [klein] 4B through diffusers, for a 6 GB card. The bf16 weights are 7.75 GB (transformer) + 8 GB (text encoder), far too big, so
    BOTH are quantised to 4-bit NF4 while loading (bitsandbytes; about 2.3 GB + 2.5 GB), parked on the CPU one after the other so they never
    sit in GPU memory together, and run one part at a time (model offload). It is a few-step distilled model: 4 steps, and it ignores the
    two guidance numbers. UNTESTED ON A GPU when written: run scripts/try_klein.py and read its memory and time numbers before relying on it.
    A failed start or an out-of-memory error is reported as a normal tool error (use imageedit.engine: pix2pix to go back)."""

    FETCH_CMD = "python scripts/fetch_models.py --edit-klein"
    LABEL = "image editing"
    MODEL_NAME = "flux2-klein-4b-nf4"
    MULTIPLE = 16                      # FLUX.2 packs 2x2 latent patches of an 8x-downscaled picture
    USES_GUIDANCE = False
    VARIANTS = {"default": (7, 1.0, 1.0), "strong": (1234, 1.0, 1.0)}      # only the seed differs: the retry is "another draw"

    def __init__(self, models_dir: Path, folder: str = "flux2-klein-4b", offload: bool = True):
        super().__init__(models_dir, folder, offload)

    @staticmethod
    def _park(model) -> None:
        """Move a quantised model to the CPU so the next one can be loaded; best effort (some versions refuse), never fatal."""
        import gc
        import torch
        try:
            model.to("cpu")
        except Exception:  # noqa: BLE001
            return
        gc.collect()
        torch.cuda.empty_cache()

    def _build(self):
        import torch
        if not torch.cuda.is_available():
            raise ToolError("FLUX.2 klein needs an NVIDIA GPU (the 4-bit weights run on CUDA); set imageedit.engine to pix2pix")
        try:
            import bitsandbytes  # noqa: F401
            from diffusers import BitsAndBytesConfig as DiffusersBnb
            from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
            from transformers import BitsAndBytesConfig as TransformersBnb
            from transformers import Qwen3ForCausalLM
        except ImportError as e:
            raise ToolError(f"FLUX.2 klein needs newer libraries ({str(e)[:100]}); run: uv add -U diffusers transformers accelerate bitsandbytes") from None
        dt = torch.bfloat16
        path, kw = str(self.path), dict(torch_dtype=dt, local_files_only=True)
        text_encoder = Qwen3ForCausalLM.from_pretrained(path, subfolder="text_encoder", **kw, quantization_config=TransformersBnb(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt))
        self._park(text_encoder)
        transformer = Flux2Transformer2DModel.from_pretrained(path, subfolder="transformer", **kw, quantization_config=DiffusersBnb(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt))
        self._park(transformer)
        pipe = Flux2KleinPipeline.from_pretrained(path, transformer=transformer, text_encoder=text_encoder, **kw)
        if self.mode == "gpu":
            pipe.to("cuda")
        else:                                                  # "model", and "sequential" too: layer-by-layer offload breaks 4-bit weights
            pipe.enable_model_cpu_offload()                    # (meta-tensor errors), so the out-of-memory retry just reloads the same way
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def _after_failure(self, e: Exception) -> None:
        self._free_gpu()                                       # never keep a pipeline that just failed: the next request rebuilds it clean

    def edit(self, image, instruction: str, seed: int, steps: int, guidance: float, image_guidance: float):
        def run(pipe):
            import torch
            gen = torch.Generator(device="cpu").manual_seed(seed)
            return pipe(image=image, prompt=instruction, height=image.height, width=image.width, num_inference_steps=steps,
                        guidance_scale=guidance, generator=gen).images[0]
        return self._guarded(run)


def change_amount(before: Path, after: Path) -> float:
    """Mean absolute difference between two pictures, 0 (identical) to 255, compared at the output's size on grey values."""
    from PIL import Image, ImageChops, ImageStat
    with Image.open(after) as a, Image.open(before) as b:
        a = a.convert("L")
        b = b.convert("L").resize(a.size)
        return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


def edit_score(spread: float, change: float) -> float:
    """0..1. Low = retry. A real edit changes the picture a little to a lot; nothing changed or everything changed is suspect."""
    base = min(1.0, spread / 25.0)                          # flat or black output
    if change < 3.0:                                         # (almost) nothing happened
        seen = 0.49 * change / 3.0
    elif change > 100.0:                                     # the original is gone
        seen = 0.3
    else:
        seen = 1.0
    return min(base, seen)


JUDGE_PROMPT = ("You are checking an image edit. The LEFT picture is the original. The RIGHT picture is the edited version. "
                'The instruction was: "{instruction}". Compare the two pictures carefully. Is the change that was asked for clearly '
                "visible in the RIGHT picture, and absent from the LEFT one? Answer with exactly one word: YES or NO.")
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def side_by_side(before, after, gap: int = 16):
    """The original on the left, the edit on the right, one picture, so a vision model can compare them in a single look."""
    from PIL import Image
    canvas = Image.new("RGB", (before.width + gap + after.width, max(before.height, after.height)), (255, 255, 255))
    canvas.paste(before, (0, 0))
    canvas.paste(after, (before.width + gap, 0))
    return canvas


def judge_edit(judge, before, after, instruction: str, tmp: Path) -> tuple[bool | None, str]:
    """(did the edit follow the instruction?, the model's raw words). None = no clear answer or the model could not be asked:
    the check then says nothing, it never fails an edit on its own mistake."""
    try:
        side_by_side(before, after).save(tmp)
        r = judge.ask(tmp, JUDGE_PROMPT.format(instruction=instruction))
        raw = _THINK.sub("", (r.get("message") or {}).get("content", "") or "").strip()
    except Exception:  # noqa: BLE001  Ollama down, model missing, unreadable picture: no verdict
        return None, ""
    finally:
        tmp.unlink(missing_ok=True)
    m = re.match(r"\W*(yes|no)\b", raw, re.I)
    return (None if not m else m.group(1).lower() == "yes"), raw


def make_edit_image(spec: ToolSpec, engine: EditEngine, steps: int = 20, max_side: int = 512, before=None, judge=None) -> Tool:
    """before: called just before an edit (the app passes a function that unloads Ollama's models to free GPU memory).
    judge: a vision engine (anything with .ask(path, question)). When given, a picture that did change is also shown, next to the original,
    to the vision model, which says whether the change asked for is visible. A pixel count alone cannot tell a real edit from a re-render."""

    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        v = ins[0]
        if v.path is None:
            raise ToolError("no image to edit")
        instruction = re.sub(r"\s+", " ", str(params["instruction"])).strip()
        if not instruction:
            raise ToolError("there is nothing to do: the instruction is empty")
        if BLOCKED.search(instruction):
            raise ToolError("I will not make that kind of edit")
        meta: dict[str, Any] = {"instruction": instruction}
        if len(instruction) > MAX_INSTRUCTION_CHARS:
            instruction = instruction[:MAX_INSTRUCTION_CHARS].rsplit(" ", 1)[0]
            meta["note"] = f"the instruction was long; only the first {len(instruction)} characters were used. Short, direct instructions work best"
        try:
            img, orig = prepare_image(v.path, max_side, getattr(engine, "MULTIPLE", 8))
        except Exception as e:  # noqa: BLE001  PIL raises several unrelated types on a bad file
            raise ToolError(f"could not open the image ({e.__class__.__name__})") from None
        if img.size != tuple(orig):
            extra = f"the picture was reduced from {orig[0]}x{orig[1]} to {img.size[0]}x{img.size[1]} to fit the GPU, so the edited copy is smaller"
            meta["note"] = f"{meta['note']}; {extra}" if "note" in meta else extra
        variants = getattr(engine, "VARIANTS", VARIANTS)
        seed, guidance, image_guidance = variants.get(variant, variants["default"])
        unloaded = before() if before is not None else []
        out_img = engine.edit(img, instruction, seed, steps, guidance, image_guidance)
        out = out_path(ctx, "image", "png")
        out_img.save(out)
        load = engine.last_load_ms
        meta.update(size=f"{out_img.size[0]}x{out_img.size[1]}", steps=steps, seed=seed,
                    **({"image_guidance": image_guidance, "guidance": guidance} if getattr(engine, "USES_GUIDANCE", True) else {}),
                    **({"unloaded": unloaded} if unloaded else {}))
        return ToolResult(Value("image", path=out, meta={k: meta[k] for k in ("instruction", "size") }),
                          model=getattr(engine, "MODEL_NAME", "instruct-pix2pix"),
                          load_ms=load, cold=load > 250, meta=meta)

    def verify(ctx: ToolContext, ins: list[Value], params: dict, out: Value) -> float:
        score = edit_score(picture_spread(out.path), change_amount(ins[0].path, out.path))
        if judge is None or score < 0.5:                       # already failing: no need to spend a model call
            return score
        try:
            from PIL import Image
            before_img, _ = prepare_image(ins[0].path, max_side, getattr(engine, "MULTIPLE", 8))
            with Image.open(out.path) as a:
                after_img = a.convert("RGB").copy()
        except Exception:  # noqa: BLE001
            return score
        verdict, _ = judge_edit(judge, before_img, after_img, re.sub(r"\s+", " ", str(params["instruction"])).strip(), out_path(ctx, "check", "png"))
        return min(score, 0.45) if verdict is False else score
    return Tool(spec, run, verify)