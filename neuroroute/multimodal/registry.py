"""The tool registry: what the planner is allowed to use, with typed inputs/outputs and parameter schemas.

A tool is only a SPEC here (name, types, params, latency estimate, scheduling group, escalation ladder, verifier
threshold). The implementations live elsewhere and are attached by the runner, so plans can be validated, scheduled
and tested without any model installed.

est_ms values are initial guesses until measured; replace them with ``Registry.with_timings({...})`` once
timings exist (they drive the budget check, not the results).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

DATA_TYPES = ("text", "image", "audio", "video", "document")


# Tools that produce something NEW (speech, effects, edits). An instruction that came out of a file never reaches them
# without the user's say-so.
ACTING_TOOLS = frozenset({"literal_text", "speak", "audio_effect", "generate_image", "enhance_image", "edit_image"})


@dataclass(frozen=True)
class Param:
    name: str
    kind: str                       # str | int | float | bool | enum
    required: bool = False
    default: Any = None
    choices: tuple = ()
    lo: float | None = None
    hi: float | None = None
    max_len: int = 4000

    def clean(self, v: Any) -> tuple[Any, str | None]:
        """(coerced value, error). LLM planners often send '2' for 2, so numbers and bools are coerced."""
        k = self.kind
        if k == "str":
            if not isinstance(v, str) or not v.strip():
                return None, f"{self.name} must be a non-empty string"
            if len(v) > self.max_len:
                return None, f"{self.name} is longer than {self.max_len} characters"
            return v.strip(), None
        if k == "enum":
            for c in self.choices:
                if str(c).lower() == str(v).strip().lower():
                    return c, None
            return None, f"{self.name} must be one of {list(self.choices)}"
        if k == "bool":
            if isinstance(v, bool):
                return v, None
            if str(v).lower() in ("true", "false"):
                return str(v).lower() == "true", None
            return None, f"{self.name} must be true or false"
        if k in ("int", "float"):
            if isinstance(v, bool):
                return None, f"{self.name} must be a number"
            try:
                x = float(v)
            except (TypeError, ValueError):
                return None, f"{self.name} must be a number"
            if k == "int":
                if x != int(x):
                    return None, f"{self.name} must be a whole number"
                x = int(x)
            if (self.lo is not None and x < self.lo) or (self.hi is not None and x > self.hi):
                return None, f"{self.name} must be between {self.lo} and {self.hi}"
            return x, None
        return None, f"unknown parameter kind {k}"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    inputs: tuple[tuple[str, ...], ...]      # accepted data types for each positional input slot
    output: str                              # one of DATA_TYPES
    params: tuple[Param, ...] = ()
    est_ms: float = 1000.0
    group: str = "cpu"                       # runs of the same group are scheduled together ("gpu:vlm", "gpu:image", ...)
    variadic: bool = False                   # the LAST input slot may repeat
    min_inputs: int | None = None            # fewest inputs accepted (default: all slots)
    ladder: tuple[str, ...] = ("default",)   # variants, cheapest first; escalation walks this
    threshold: float = 0.0                   # verifier score needed to accept the output (0 = no verifier)
    untrusted: bool = False                  # the output is text taken from a file's content: scanned for injection, fenced for LLMs

    @property
    def lo(self) -> int:
        return len(self.inputs) if self.min_inputs is None else self.min_inputs

    def input_types(self, i: int) -> tuple[str, ...]:
        return self.inputs[min(i, len(self.inputs) - 1)] if self.inputs else ()


class Registry:
    def __init__(self, specs: list[ToolSpec]):
        self._by_name = {s.name: s for s in specs}

    def __contains__(self, name: str) -> bool:
        return name in self._by_name

    def __getitem__(self, name: str) -> ToolSpec:
        return self._by_name[name]

    def names(self) -> list[str]:
        return list(self._by_name)

    def describe(self) -> list[str]:
        """One line per tool, for refusals and for the LLM planner's prompt."""
        out = []
        for s in self._by_name.values():
            ins = ", ".join("|".join(t) for t in s.inputs) + ("..." if s.variadic else "")
            ps = ", ".join(p.name + ("*" if p.required else "") for p in s.params)
            out.append(f"{s.name}({ins}) -> {s.output}" + (f" [{ps}]" if ps else "") + f": {s.description}")
        return out

    def with_timings(self, est_ms: dict[str, float]) -> "Registry":
        return Registry([replace(s, est_ms=float(est_ms.get(s.name, s.est_ms))) for s in self._by_name.values()])

    def check_params(self, tool: str, params: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        spec, errs, clean = self[tool], [], {}
        known = {p.name: p for p in spec.params}
        for k in params:
            if k not in known:
                errs.append(f"{tool}: unknown parameter '{k}'")
        for p in spec.params:
            if p.name in params and params[p.name] is not None:
                v, e = p.clean(params[p.name])
                if e:
                    errs.append(f"{tool}: {e}")
                else:
                    clean[p.name] = v
            elif p.required:
                errs.append(f"{tool}: missing required parameter '{p.name}'")
            elif p.default is not None:
                clean[p.name] = p.default
        return clean, errs


def default_registry() -> Registry:
    return Registry([
        ToolSpec("answer_text", "answer a question in text (the existing text router), optionally from given context",
                 ((("text",)),), "text", (Param("question", "str", required=True),), est_ms=2500, group="gpu:llm",
                 variadic=True, min_inputs=0, ladder=("auto",)),
        ToolSpec("literal_text", "emit the exact words given in the request (for text to speech)", (), "text",
                 (Param("text", "str", required=True, max_len=2000),), est_ms=1, group="cpu"),
        ToolSpec("extract_document", "get the text out of a PDF/DOCX/text file",
                 (("document", "text"),), "text", (Param("max_chars", "int", default=20000, lo=500, hi=200000),),
                 est_ms=400, group="cpu", ladder=("text",), untrusted=True),
        ToolSpec("transcribe", "speech to text", (("audio",),), "text", (Param("language", "str"),),
                 est_ms=8000, group="cpu", ladder=("small", "medium"), threshold=0.5, untrusted=True),
        ToolSpec("describe_image", "answer a question about an image, or describe it (vision model)",
                 (("image",),), "text", (Param("question", "str", default="Describe this image in detail, including any visible text."),),
                 est_ms=6000, group="gpu:vlm", untrusted=True),
        ToolSpec("ocr_image", "read all the text visible in an image (signs, screenshots, scans), exactly as written; empty if there is none",
                 (("image",),), "text", est_ms=4000, group="gpu:vlm", untrusted=True),
        ToolSpec("extract_audio", "pull the audio track out of a video", (("video",),), "audio", est_ms=800, group="cpu"),
        ToolSpec("video_contact_sheet", "tile evenly spaced frames of a video into one image", (("video",),), "image",
                 (Param("frames", "int", default=9, lo=4, hi=16),), est_ms=1500, group="cpu"),
        ToolSpec("speak", "text to speech with a chosen voice", (("text",),), "audio",
                 (Param("voice", "enum", default="female", choices=("female", "male")),
                  Param("speed", "float", default=1.0, lo=0.5, hi=2.0)),
                 est_ms=4000, group="cpu", ladder=("default", "alternate"), threshold=0.8),
        ToolSpec("audio_effect", "change how audio sounds: deeper, higher, chipmunk, monster, monkey (approximate), robot, echo, slower, faster, telephone",
                 (("audio",),), "audio",
                 (Param("effect", "enum", required=True, choices=("deep", "high", "chipmunk", "monster", "monkey", "robot", "echo",
                                                                  "slow", "fast", "telephone")),),
                 est_ms=900, group="cpu"),
        ToolSpec("generate_image", "create a NEW picture from a text description (not an edit of an uploaded image)", (), "image",
                 (Param("prompt", "str", required=True, max_len=500),), est_ms=6000, group="gpu:image",
                 ladder=("seed1", "seed2"), threshold=0.5),
        ToolSpec("enhance_image", "upscale and sharpen an image", (("image",),), "image",
                 (Param("scale", "int", default=2, lo=2, hi=4),), est_ms=15000, group="gpu:image",
                 ladder=("default", "tiled"), threshold=0.5),
        ToolSpec("edit_image", "change an uploaded picture by following a short written instruction ('make it night', 'add a hat'); the result is at most 512 px on its longest side", (("image",),), "image",
                 (Param("instruction", "str", required=True),), est_ms=60000, group="gpu:image",
                 ladder=("default",), threshold=0.5),      # one rung: the tool retries inside itself (generate, check, sharpen, again), see imageedit.py
        ToolSpec("combine", "merge several texts into one coherent text", (("text",),), "text",
                 (Param("instruction", "str", default="Combine these into one coherent answer."),),
                 est_ms=3500, group="gpu:llm", variadic=True, min_inputs=1),
    ])