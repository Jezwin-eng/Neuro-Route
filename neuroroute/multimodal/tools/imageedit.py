"""edit_image: change an uploaded picture by following a written instruction ("make it night", "give him a hat"), with InstructPix2Pix.

Needs the same libraries as generate_image (`uv add torch diffusers transformers accelerate`) and the weights
(`python scripts/fetch_models.py --edit`, about 2 GB). Nothing is imported until the first edit is asked for. The engine is a
Protocol, so tests inject a fake and the tool never needs a GPU.

Two engines sit behind the same interface (config imageedit.engine): "pix2pix" (InstructPix2Pix, 2 GB, the proven default) and "klein"
(FLUX.2 [klein] 4B, Apache 2.0, with its transformer and text encoder quantised to 4 bits so they fit a 6 GB card; python scripts/
fetch_models.py --edit-klein, then scripts/try_klein.py to see it work on your machine before switching). klein is NOT yet tested on a GPU.

What the check does and does not do: the pixel check looks at the PICTURE, not at whether the edit is right. It scores low when the output
is flat/blank, when nothing visibly changed, or when the picture changed almost completely (the edit destroyed it). It cannot tell whether
the hat is a hat. So, when a vision model is given, it also looks at original and result side by side and says whether the change asked for
is visible, and when it says NO it writes a fix hint. The tool then edits again FROM THE ORIGINAL with that hint added, a new seed and the
bolder setting, up to max_rounds times and while the time budget allows; the best picture is kept and an unconvinced check is reported.
"""

from __future__ import annotations

import re
import time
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
                'The instruction was: "{instruction}". Compare the two pictures carefully and reply in exactly these four lines:\n'
                "LEFT: what the LEFT picture shows that matters for the instruction (for example how many of something).\n"
                "RIGHT: the same for the RIGHT picture.\n"
                "VERDICT: YES if the change that was asked for is clearly visible in the RIGHT picture and not in the LEFT one, otherwise NO.\n"
                "FIX: if the verdict is NO, one short direct instruction for the picture editor that would get it right "
                '(for example "Put a red hat on the man on the left, so that both men wear hats, and leave everything else as it is"). If YES, write NONE.')
DESCRIBE_PROMPT = ("Describe this ONE picture for someone who cannot see it. First list, one per line, every distinct person, animal and object, "
                   "each with where it is and what state it is in. Do not give coordinates. Do not count tails, shadows or reflections as separate items. "
                   "Then write one line about the lighting, colours and style. Finally write COUNTS: followed by how many there are of each kind of thing "
                   "(for example: 2 monkeys, 1 sign).")      # no instruction in it: a small model given one starts talking about the instruction instead of the picture
COMPARE_PROMPT = ('A picture editor was told: "{instruction}".\n\nDescription of the picture BEFORE the edit:\n{before}\n\n'
                  "Description of the picture AFTER the edit:\n{after}\n\n"
                  "The two descriptions were written separately, so ignore differences in wording and in exact position. Decide only from what they say: "
                  "did the edit make the change that was asked for? If both descriptions list the same things in the same state, the edit did NOT happen. "
                  "Reply in exactly this form:\nVERDICT: YES or NO\n"
                  "FIX: if NO, one short direct instruction for the picture editor that is MORE SPECIFIC than the original one: say exactly what to add or change, "
                  'where, and what must be in the picture afterwards (for example "Put a red hat on the man on the left, so that both men wear hats, and leave everything else as it is"). Do not just repeat the original instruction. If YES, write NONE.')
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_VERDICT = re.compile(r"verdict\W*(yes|no)\b", re.I)
_FIX = re.compile(r"^\W*fix\s*:\s*(.+)$", re.I | re.M)
MAX_FIX_CHARS = 160                  # the editor reads about 77 tokens in all: the hint must leave room for the original instruction
GENERIC_FIX = ("Make the change large, clear and in the foreground.",
               "Do exactly what is asked, clearly and in the foreground, and keep everything else in the picture the same.")


def side_by_side(before, after, gap: int = 16):
    """The original on the left, the edit on the right, one picture, so a vision model can compare them in a single look."""
    from PIL import Image
    canvas = Image.new("RGB", (before.width + gap + after.width, max(before.height, after.height)), (255, 255, 255))
    canvas.paste(before, (0, 0))
    canvas.paste(after, (before.width + gap, 0))
    return canvas


def parse_verdict(raw: str) -> bool | None:
    """The model's words -> yes / no / None. Looks for 'VERDICT: yes|no' first; a bare 'YES' or 'NO' at the start also counts."""
    m = _VERDICT.search(raw) or re.match(r"\W*(yes|no)\b", raw, re.I)
    return None if not m else m.group(1).lower() == "yes"


def parse_fix(raw: str) -> str:
    """The editor instruction the critic wrote, cleaned. '' when there is none (NONE, too short, too long to be an instruction, blocked)."""
    m = _FIX.search(raw)
    if not m:
        return ""
    fix = re.sub(r"\s+", " ", m.group(1)).strip().strip("\"'`*").strip()
    if len(fix) < 8 or fix.lower().rstrip(". ") in ("none", "n/a", "no fix", "nothing") or BLOCKED.search(fix):
        return ""
    if len(fix) > MAX_FIX_CHARS:
        fix = fix[:MAX_FIX_CHARS].rsplit(" ", 1)[0]
    return fix


_FILLER = {"a", "an", "the", "to", "of", "in", "on", "it", "scene", "picture", "image", "photo", "please", "and", "that", "this"}


def adds_nothing(original: str, fix: str) -> bool:
    """True when the critic's hint only repeats the instruction ('Add one more monkey to the scene' after 'add one more monkey'): it would not
    help the next try, so a stronger fixed wording is used instead."""
    words = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))  # noqa: E731
    return not (words(fix) - words(original) - _FILLER)


def next_instruction(original: str, fix: str, round_no: int) -> str:
    """The instruction for the round after round_no failed: the original plus the critic's hint, or, when it gave none, a stronger fixed
    wording. The critic's words come from a model that reads the picture, so the filter is applied to the result as well."""
    extra = fix if fix and not adds_nothing(original, fix) else GENERIC_FIX[min(round_no - 1, len(GENERIC_FIX) - 1)]
    room = MAX_INSTRUCTION_CHARS - len(extra) - 2
    base = original if len(original) <= room else original[:max(room, 0)].rsplit(" ", 1)[0]
    text = f"{base.rstrip('. ')}. {extra}".strip(". ") + "." if base else extra
    return text if not BLOCKED.search(text) else f"{original.rstrip('. ')}. {GENERIC_FIX[0]}"[:MAX_INSTRUCTION_CHARS]


def _words(r: dict) -> str:
    return _THINK.sub("", (r.get("message") or {}).get("content", "") or "").strip()


def usable_description(text: str) -> bool:
    """A description of a picture, not of the question: long enough, not echoing the instruction, not stuck repeating one line.
    (On a real run the model once answered with the instruction itself, over and over, and the comparison then said YES.)"""
    lines = [ln.strip().lower() for ln in text.splitlines() if ln.strip()]
    if len(text) < 40 or "instruction" in text[:120].lower():
        return False
    return not any(lines.count(ln) >= 3 for ln in set(lines))


def judge_edit(judge, before, after, instruction: str, tmp: Path, cache: dict | None = None) -> tuple[bool | None, str]:
    """(did the edit follow the instruction?, the model's raw words). None = no clear answer or the model could not be asked:
    the check then says nothing, it never fails an edit on its own mistake.
    A judge that can also answer without a picture (ask_text) is used in three steps: each picture is described ALONE, then the two written
    descriptions are compared. On a real test a 4B model shown both pictures side by side counted a monkey that was not there, while the same model
    shown each picture alone listed them correctly. Any other judge gets the side-by-side question.
    cache: a dict the caller keeps between rounds so the original is described only once."""
    try:
        if hasattr(judge, "ask_text"):
            descriptions = []
            for key, img in (("before", before), ("after", after)):
                known = (cache or {}).get(key)
                if known is None:
                    img.save(tmp)
                    known = _words(judge.ask(tmp, DESCRIBE_PROMPT))
                    if key == "before" and cache is not None and usable_description(known):
                        cache[key] = known                      # the original does not change between rounds: describe it once
                descriptions.append(known)
            if not all(usable_description(d) for d in descriptions):
                return None, "\n".join(f"{k.upper()}: {d}" for k, d in zip(("before", "after"), descriptions))[:600] + "\n(the description was not usable, so no verdict)"
            verdict_words = _words(judge.ask_text(COMPARE_PROMPT.format(instruction=instruction, before=descriptions[0], after=descriptions[1])))
            return parse_verdict(verdict_words), f"BEFORE: {descriptions[0]}\nAFTER: {descriptions[1]}\n{verdict_words}"
        side_by_side(before, after).save(tmp)
        raw = _words(judge.ask(tmp, JUDGE_PROMPT.format(instruction=instruction)))
    except Exception:  # noqa: BLE001  Ollama down, model missing, unreadable picture: no verdict
        return None, ""
    finally:
        tmp.unlink(missing_ok=True)
    return parse_verdict(raw), raw


def make_edit_image(spec: ToolSpec, engine: EditEngine, steps: int = 20, max_side: int = 512, before=None, judge=None,
                    max_rounds: int = 3) -> Tool:
    """before: called just before an edit (the app passes a function that unloads Ollama's models to free GPU memory).
    judge: a vision engine (anything with .ask(path, question)). When given, a picture that did change is also shown, next to the original,
    to the vision model, which says whether the change asked for is visible. A pixel count alone cannot tell a real edit from a re-render.
    max_rounds: the edit is a loop, generate -> check -> (if the check says no) generate again from the ORIGINAL with the critic's fix hint added,
    at most this many times and only while the request's time budget allows another round. The best picture is kept. Never 'until it is right':
    a small checking model is sometimes wrong, so an endless loop could burn minutes on a picture that was fine, or never end on one that is not."""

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
        started = time.perf_counter()
        left_ms = ctx.extras.get("time_left_ms")                # what is left of the request's time budget when this step began (None = no limit)
        log: list[dict[str, Any]] = []
        best: tuple[float, Path, str] | None = None
        current, unloaded, stopped = instruction, [], ""
        cache: dict[str, str] = {}                              # the critic always judges against the ORIGINAL instruction; the sharpened one is only for the editor
        load, seed, guidance, image_guidance, out_img = 0.0, 0, 0.0, 0.0, None
        for rn in range(1, max(1, int(max_rounds)) + 1):
            if rn > 1:
                spent = (time.perf_counter() - started) * 1000
                if left_ms is not None and left_ms - spent < log[-1]["latency_ms"]:        # another round would not fit: keep what we have
                    stopped = "the time budget ran out"
                    break
            t0 = time.perf_counter()
            vname = variant if rn == 1 else "strong"                   # later rounds also use the bolder setting, with a new seed each
            seed, guidance, image_guidance = variants.get(vname, variants["default"])
            seed += 17 * max(0, rn - 2)
            try:
                if before is not None:
                    unloaded = before() or unloaded
                made = engine.edit(img, current, seed, steps, guidance, image_guidance)
                out = out_path(ctx, "image", "png")
                made.save(out)
            except Exception as e:  # noqa: BLE001
                if best is None:
                    raise
                stopped = f"round {rn} failed ({e.__class__.__name__})"          # keep the picture we already have
                break
            out_img, load = made, engine.last_load_ms
            pixel = edit_score(picture_spread(out), change_amount(v.path, out))
            verdict, raw = None, ""
            if judge is not None and pixel >= 0.5:                      # a picture that failed the pixel check needs no second opinion
                try:
                    from PIL import Image
                    with Image.open(out) as a:
                        after_img = a.convert("RGB").copy()
                    verdict, raw = judge_edit(judge, img, after_img, instruction, out_path(ctx, "check", "png"), cache)
                except Exception:  # noqa: BLE001
                    verdict, raw = None, ""
            score = min(pixel, 0.45) if verdict is False else pixel
            fix = parse_fix(raw) if verdict is False else ""
            log.append({"variant": f"round {rn}", "score": round(score, 2), "latency_ms": round((time.perf_counter() - t0) * 1000),
                        "instruction": current,
                        "check": "unchecked" if judge is None else "ok" if verdict is True else "not as asked" if verdict is False
                                 else "pixels only" if pixel < 0.5 else "unsure",
                        "critic": re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t]+", " ", raw)).strip()[:1500], "fix": fix})
            if best is None or score >= best[0]:
                if best is not None:
                    best[1].unlink(missing_ok=True)
                best = (score, out, log[-1]["check"])
            else:
                out.unlink(missing_ok=True)
            if score >= 0.5:
                break
            current = next_instruction(instruction, fix, rn)
        assert best is not None and out_img is not None
        final = best[1]
        size = meta["size"] = f"{out_img.size[0]}x{out_img.size[1]}"
        n = len(log)
        meta.update(steps=steps, seed=seed, rounds=n,
                    **({"image_guidance": image_guidance, "guidance": guidance} if getattr(engine, "USES_GUIDANCE", True) else {}),
                    **({"unloaded": unloaded} if unloaded else {}))
        value_meta: dict[str, Any] = {"instruction": meta["instruction"], "size": size, "check_score": best[0], "rounds": log}
        if judge is not None and best[0] >= 0.5 and best[2] == "unsure":
            value_meta["note"] = "The checking model could not give a clear answer about this picture, so it is passed on the pixel check only. Look at it before you rely on it."
        if best[0] < 0.5:                                       # only a WARNING goes on the picture; a success after retries is told in the caveat line and DETAILS
            tail = f" ({stopped})" if stopped else ""
            value_meta["note"] = (f"Tried {n} time{'s' if n != 1 else ''}{tail} and the check still could not see the change that was asked for. "
                                  "This is the best of them; look at it before you rely on it.")
        return ToolResult(Value("image", path=final, meta=value_meta), model=getattr(engine, "MODEL_NAME", "instruct-pix2pix"),
                          load_ms=load, cold=load > 250, meta={**meta, "rounds_log": log})

    def verify(ctx: ToolContext, ins: list[Value], params: dict, out: Value) -> float:
        known = out.meta.get("check_score")                     # the loop already checked this picture (pixels and, when on, the vision model)
        if known is not None:
            return float(known)
        return edit_score(picture_spread(out.path), change_amount(ins[0].path, out.path))
    return Tool(spec, run, verify)