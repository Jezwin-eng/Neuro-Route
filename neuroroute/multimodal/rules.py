"""Deterministic rule planner: request text + file kinds -> a plan (or an honest refusal).

This is the fallback for the LLM planner and also the reference for what a correct plan looks like. It never raises:
a request it cannot serve comes back as a ``Refusal`` that lists what the app can do.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .graph import Node, Plan, file_ref
from .registry import ACTING_TOOLS
from .registry import Registry


@dataclass
class Refusal:
    reason: str
    supported: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FileFact:
    id: str
    kind: str          # image | audio | video | document | text
    name: str = ""
    has_audio: bool = True     # False for a video with no sound track (nothing to transcribe)


def file_facts(files) -> list[FileFact]:
    """From ingest results (anything with .id, .kind, .name)."""
    return [FileFact(f.id, f.kind, getattr(f, "name", ""), (getattr(f, "meta", None) or {}).get("has_audio") is not False) for f in files]


_ENHANCE = re.compile(r"\b(enhanc\w*|up-?scal\w*|sharpen\w*|deblur\w*|denois\w*|restor\w*|super[- ]?resolution|"
                      r"(increase|improve|boost)\s+(the\s+)?(image\s+)?(resolution|quality|sharpness)|"
                      r"make\s+(it|this|the\s+(image|photo|picture|pic))\s+(sharper|clearer|crisper|higher[- ]res\w*))\b", re.I)
_LEFTOVER = re.compile(r"^\W*(?:(?:the|this|my|that|an?)\s+)?(?:(?:image|photo|picture|pic|one)\s*)?(?:,|and|then|also|&|\.)*\s*", re.I)
_EDIT = re.compile(r"\b(add|give|put|place|remove|erase|delete|replace|swap|paint|colou?rize|change|turn\s+\w+\s+into)\b"
                   r"|\bmake\b.{0,40}\b(wear|have|hold|look|smile|younger|older|bigger|smaller|red|blue|green|black|white|"
                   r"brighter|darker)\b", re.I)
_NOT_EDIT = re.compile(r"\bgive\s+(me|us)\b|\bput\s+(together|into words)\b", re.I)
_SPEAK_START = re.compile(r"^\W*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:say|speak|narrate|pronounce|"
                          r"read\s+(?:\w+\s+)?(?:out|aloud))\b", re.I)
_SPEAK_ANY = re.compile(r"\b(text[- ]to[- ]speech|tts|voice[- ]?over|as\s+an?\s+(?:audio|voice)\s+(?:file|clip|recording)|"
                        r"read\s+(?:\w+\s+){0,3}aloud)\b", re.I)
_TRANSCRIBE = re.compile(r"\b(transcri\w*|subtitles?|captions?|speech[- ]to[- ]text|dictat\w*|"
                         r"what\s+(?:is|was|does|did)\s+.{0,30}\b(?:say|said)|text\s+of\s+(?:the\s+)?(?:audio|recording|clip|video))\b", re.I)
_UNSUPPORTED = [
    (re.compile(r"(?i:\b(?:clone|mimic|imitate)\b.{0,30}\bvoice\b|\bvoice\s+of\s+(?!an?\b|the\b))(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)?"
                r"|\bsound\s+like\b.{0,20}\b(?:him|her|them|[A-Z]\w+)\b"
                r"|\b(?!(?:My|Your|His|Her|Their|Our|Its|The)\b)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+['\u2019]s\s+voice\b"),
     "I can pick a female or male voice, but I cannot clone or imitate a specific person's voice."),
    (re.compile(r"\b(generate|create|make|produce|render)\b.{0,25}\b(?:a|an|the|me)?\s*(?:new\s+)?(video|animation|movie|clip)\b", re.I),
     "I cannot generate video."),
    (re.compile(r"\b(generate|create|compose|write|make|produce)\b.{0,25}\b(song|music|melody|soundtrack|beat)\b", re.I),
     "I cannot generate music."),
]
_GEN_IMAGE = re.compile(r"\b(generate|create|draw|paint|render|make)\b.{0,25}\b(?:a|an|me)\s+(?:new\s+)?(image|picture|photo|painting|logo|illustration)\b", re.I)
_DRAW_START = re.compile(r"^\W*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:draw|paint|sketch|illustrate)\b", re.I)
_GEN_PREFIX = re.compile(r"^\W*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:generate|create|draw|paint|sketch|illustrate|render|make|produce)\s+(?:me\s+)?"
                         r"(?:(?:an?|the|some)\s+(?:new\s+)?(?:image|picture|photo|painting|logo|illustration|drawing)s?\s*(?:of|with|showing|depicting)?\s*)?", re.I)
_GEN_TAIL = re.compile(r"\s+in\s+(?:it|them|the\s+(?:image|picture|photo))\W*$|[.!?\s]+$", re.I)
NO_IMAGEGEN = ("I cannot generate an image yet: image generation is not set up on this computer "
               "(uv add torch diffusers transformers accelerate, then python scripts/fetch_models.py --image). I can still answer questions about an image you upload.")


def image_prompt(req: str) -> str:
    """'create an image of two monkeys' -> 'two monkeys'; 'draw a cat' -> 'a cat'; the whole request if nothing is left."""
    p = _GEN_TAIL.sub("", _GEN_PREFIX.sub("", req.strip(), count=1)).strip()
    return p or req.strip()


_FEMALE = re.compile(r"\b(girl\w*|female|woman|women|lady|feminine|she|her)\b", re.I)
_MALE = re.compile(r"\b(boy\w*|male|man|men|guy|gentleman|masculine|he|his)\b", re.I)
_VOICE_TAIL = re.compile(r"\s+(?:in|with|using|as|by)\s+(?:an?|the|my)?\s*([\w\s,'’-]{0,40}?)\s*voice\b.*$", re.I)
_QUOTED = re.compile(r"[\"“‘`]\s*(.+?)\s*[\"”’`]", re.S)
_OCR = re.compile(r"\b(ocr|extract\s+(?:the\s+)?text|read\s+(?:out\s+)?(?:the\s+)?(?:text|words|writing)|"
                  r"text\s+(?:in|on|from)\s+(?:the|this)\s+(?:image|photo|picture|screenshot|scan)|what(?:'s|\s+is|\s+does)\s+(?:written|the\s+text))\b", re.I)
_SUMMARISE = re.compile(r"\b(summar\w*|tl;?dr|overview|key points|main points)\b", re.I)


class _Build:
    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.notes: list[str] = []
        self.caveats: list[str] = []

    def add(self, tool: str, inputs: list[str], **params) -> str:
        nid = f"n{len(self.nodes) + 1}"
        self.nodes.append(Node(nid, tool, list(inputs), {k: v for k, v in params.items() if v is not None}))
        return nid

    def plan(self, outputs: list[str]) -> Plan:
        return Plan(self.nodes, outputs, None, "rules", self.notes, self.caveats)


def _strip_enhance(text: str) -> str:
    rest = _ENHANCE.sub(" ", text)
    rest = _LEFTOVER.sub("", rest.strip())
    return re.sub(r"\s+", " ", rest).strip(" ,.;")


_EFFECT_WORDS: list[tuple[str, re.Pattern]] = [
    ("monkey", re.compile(r"\b(monkeys?|chimp\w*|apes?|gorillas?|primates?)\b", re.I)),
    ("chipmunk", re.compile(r"\b(chipmunks?|squirrels?|mouse|mice|helium|squeaky|squeaking)\b", re.I)),
    ("monster", re.compile(r"\b(monsters?|demon\w*|ogres?|trolls?|giants?|villain\w*|orcs?|dragons?|zombies?|devils?)\b", re.I)),
    ("robot", re.compile(r"\b(robots?|robotic|androids?|cyborgs?|daleks?)\b", re.I)),
    ("deep", re.compile(r"\b(deep\w*|bass\w*|low[- ]pitch\w*|booming|lower|gravell?y)\b", re.I)),
    ("high", re.compile(r"\b(high[- ]pitch\w*|higher|shrill)\b", re.I)),
    ("echo", re.compile(r"\b(echo\w*|caves?|reverb\w*|stadium|canyon)\b", re.I)),
    ("slow", re.compile(r"\b(slow\w*)\b", re.I)),
    ("fast", re.compile(r"\b(fast\w*|quick\w*|hurried|rushed|sped|speed\w*\s+up)\b", re.I)),
    ("telephone", re.compile(r"\b(telephone|phone|radio|walkie[- ]talkie|intercom)\b", re.I)),
]
_EFFECT_VERB = re.compile(r"\b(make|turn|change|apply|add|give|put|sound\w*|voice|pitch|speed|slow\w*|faster|deeper|higher|lower)\b", re.I)


def effects_in(text: str, limit: int = 2) -> list[str]:
    """Audio effects named in `text`, in the order they appear, at most `limit`."""
    hits = sorted((m.start(), name) for name, rx in _EFFECT_WORDS if (m := rx.search(text)))
    out: list[str] = []
    for _, name in hits:
        if name not in out:
            out.append(name)
    return out[:limit]


def _classify(descs: list[str], voice: str) -> tuple[list[str], list[str]]:
    """Split voice descriptors ('deep robot', 'pirate', "a man's") into (effects to apply, descriptors nobody can do)."""
    effects: list[str] = []
    unsupported: list[str] = []
    for d in descs:
        es = [e for e in effects_in(d) if not (e == "deep" and voice == "male") and not (e == "high" and voice == "female")]
        if es:
            effects += [e for e in es if e not in effects]
        elif not (_MALE.search(d) or _FEMALE.search(d)):
            unsupported.append(d)
    return effects[:2], unsupported


_READ_BACK = re.compile(r"\b(?:read|say|speak|play)\b.{0,25}\b(?:back|out|aloud)\b|\bin\s+(?:an?|the)\s+[\w' -]{0,25}?voice\b", re.I)
_STYLE_TAIL = re.compile(r"[\s,;]*(?:\b(?:but|and)\s+)?\b(?:as|like|in\s+the\s+(?:style|manner)\s+of|sounding\s+like)\s+(?:an?|the)\s+"
                         r"([\w'’-]+(?:\s+[\w'’-]+){0,2}?)\s*[.!?]*\s*$", re.I)


def _speech_text(request: str) -> tuple[str | None, str, list[str]]:
    """(text to speak, voice, descriptors) from e.g. 'Say Hello world in a deep robot voice'.

    The descriptors ('deep robot', 'monkey', "man's") are whatever the request says about HOW to speak. The caller turns the
    ones it can do into audio effects and reports the rest: a style is never read out as words and never silently dropped."""
    voice, descs = "female", []
    m = _VOICE_TAIL.search(request)
    if m and m.group(1).strip():
        descs.append(m.group(1).strip())
        if _MALE.search(descs[0]) and not _FEMALE.search(descs[0]):
            voice = "male"
    q = _QUOTED.search(request)
    if q:
        rest = (request[:q.start()] + " " + request[q.end():]).strip()
        sm = _STYLE_TAIL.search(rest)
        if sm:
            descs.append(sm.group(1))
        text = q.group(1)
    else:
        body = _SPEAK_START.sub("", request, count=1)
        body = _VOICE_TAIL.sub("", body)
        body = re.sub(r"\s+(?:and|then)\s+(?:give|send|save)\b.*$|\s+as\s+an?\s+(?:audio|voice)\b.*$", "", body, flags=re.I)
        sm = _STYLE_TAIL.search(body)
        if sm and sm.start() > 0:
            descs.append(sm.group(1))
            body = body[:sm.start()]
        body = re.sub(r"^\W*(?:that|this|the\s+(?:following|words?)|for\s+me)\W*\s*", "", body, flags=re.I).strip(" :,-")
        text = body or None
    for d in descs:                                       # a gender word anywhere ('like a man', "a man's voice") picks the voice
        if _MALE.search(d) and not _FEMALE.search(d):
            voice = "male"
    return text, voice, descs


def _chain(b: _Build, src: str, effects: list[str]) -> str:
    for e in effects:
        src = b.add("audio_effect", [src], effect=e)
    return src


def _speech_notes(b: _Build, what: str, voice: str, effects: list[str], unsupported: list[str]) -> None:
    from .tools.audiofx import APPROXIMATE
    b.notes.append(f"speak {what} with a {voice} voice" + (f", then apply: {', '.join(effects)}" if effects else ""))
    for e in effects:
        if e in APPROXIMATE:
            b.caveats.append(APPROXIMATE[e])
    for u in unsupported:
        b.caveats.append(f'I cannot speak as "{u}": my voices are a female and a male human voice plus effects like deep, high, '
                         f'chipmunk, monster, robot, echo, slow, fast and telephone, so {what} was spoken plainly with the {voice} voice.'
                         + (" (If those words were part of the sentence, put the text in quotes.)" if what.startswith('"') else ""))


_SPEECH_Q = re.compile(r"\b(said|says?|saying|spoken|speak\w*|talk\w*|audio|sounds?|hear|heard|voices?|words|conversation|dialogue|narrat\w*|transcri\w*|"
                       r"mention\w*|discuss\w*|announce\w*|lyrics)\b", re.I)
_VISUAL_Q = re.compile(r"\b(see|seen|shows?|showing|visible|looks?|looking|appears?|frames?|wear\w*|wore|colou?rs?|scene|screen|picture|image|person|people|"
                       r"objects?|holding|doing|written|signs?|displays?\w*|on screen)\b", re.I)


def video_need(req: str) -> str:
    """Which part of a video a typed question is about: 'audio' (what was said), 'visual' (what can be seen) or 'both' (unclear)."""
    sp, vi = bool(_SPEECH_Q.search(req)), bool(_VISUAL_Q.search(req))
    return "audio" if sp and not vi else "visual" if vi and not sp else "both"


def _context(b: _Build, f: FileFact) -> str:
    """Turn one uploaded file into a text node (its content as words)."""
    ref = file_ref(f.id)
    if f.kind == "image":
        return b.add("describe_image", [ref])
    if f.kind == "audio":
        return b.add("transcribe", [ref])
    if f.kind == "video":
        q = "These are evenly spaced frames from a video. Describe what happens."
        if not f.has_audio:
            b.notes.append("the video has no sound track: frames only")
            return b.add("describe_image", [b.add("video_contact_sheet", [ref])], question=q)
        t = b.add("transcribe", [b.add("extract_audio", [ref])])
        d = b.add("describe_image", [b.add("video_contact_sheet", [ref])], question=q)
        return b.add("combine", [d, t], instruction="Describe the video using the frame description and the transcript of its audio.")
    return b.add("extract_document", [ref])


def rule_plan(request: str, files: list[FileFact], registry: Registry, available: set[str] | None = None) -> Plan | Refusal:
    """available: the tools that are installed. Only generate_image depends on it here (None = assume it is not installed)."""
    req = (request or "").strip()
    supported = registry.describe()
    images = [f for f in files if f.kind == "image"]
    b = _Build()

    for pat, why in _UNSUPPORTED:
        if pat.search(req):
            return Refusal(why, supported)
    if (_GEN_IMAGE.search(req) or _DRAW_START.search(req)) and not images:
        if available is None or "generate_image" not in available:
            return Refusal(NO_IMAGEGEN, supported)
        b.notes.append("a new picture was asked for: generate it from the description")
        return b.plan([b.add("generate_image", [], prompt=image_prompt(req))])

    # -- intents that produce a file ---------------------------------------------------------------------------
    wants_enhance = bool(_ENHANCE.search(req))
    rest = _strip_enhance(req) if wants_enhance else req
    wants_edit = bool(images) and bool(_EDIT.search(rest)) and not _NOT_EDIT.search(rest)
    if wants_enhance or wants_edit:
        if not images:
            return Refusal("That needs an image; none was uploaded.", supported)
        outs = []
        for f in images:
            cur = file_ref(f.id)
            if wants_edit:
                cur = b.add("edit_image", [cur], instruction=rest)
                b.notes.append(f"edit {f.id}: \"{rest}\"")
            if wants_enhance:
                cur = b.add("enhance_image", [cur])
                b.notes.append(f"enhance {f.id}")
            outs.append(cur)
        others = [f for f in files if f.kind != "image"]
        if others:
            b.notes.append("ignored non-image files for this request: " + ", ".join(f.id for f in others))
        return b.plan(outs)

    if _SPEAK_START.search(req) or _SPEAK_ANY.search(req):
        text, voice, descs = _speech_text(req)
        effects, unsupported = _classify(descs, voice)
        docs = [f for f in files if f.kind in ("document", "text")]
        about_file = text is None or re.fullmatch(r"(?i)(it|this|that|the (document|file|text|pdf))", text.strip(" .!?")) is not None
        if docs and about_file:
            t = b.add("extract_document", [file_ref(docs[0].id)])
            _speech_notes(b, "the document", voice, effects, unsupported)
            return b.plan([_chain(b, b.add("speak", [t], voice=voice), effects)])
        if text and not about_file:
            t = b.add("literal_text", [], text=text)
            _speech_notes(b, f'"{text}"', voice, effects, unsupported)
            return b.plan([_chain(b, b.add("speak", [t], voice=voice), effects)])
        return Refusal("What should I say? Put the words in the request, for example: Say \"hello world\" in a girl voice.", supported)

    # -- change how an uploaded audio clip sounds ------------------------------------------------------------------
    audio = [f for f in files if f.kind == "audio"]
    if audio and not _TRANSCRIBE.search(req) and _EFFECT_VERB.search(req) and effects_in(req):
        effects = effects_in(req)
        outs = [_chain(b, file_ref(f.id), effects) for f in audio]
        b.notes.append(f"apply {', '.join(effects)} to {len(audio)} audio file(s)")
        from .tools.audiofx import APPROXIMATE
        b.caveats += [APPROXIMATE[e] for e in effects if e in APPROXIMATE]
        others = [f for f in files if f.kind != "audio"]
        if others:
            b.notes.append("ignored non-audio files for this request: " + ", ".join(f.id for f in others))
        return b.plan(outs)

    # -- say what a recording says in another voice ('write it down, then read it back in a man's voice') -------------
    if len(files) == 1 and files[0].kind == "audio" and _READ_BACK.search(req):
        _, voice, descs = _speech_text(req)
        effects, unsupported = _classify(descs, voice)
        t = b.add("transcribe", [file_ref(files[0].id)])
        spoken = _chain(b, b.add("speak", [t], voice=voice), effects)
        _speech_notes(b, "the transcript of the recording", voice, effects, unsupported)
        return b.plan([t, spoken] if _TRANSCRIBE.search(req) else [spoken])

    # -- questions about / transformations of the content ------------------------------------------------------
    if not files:
        if not req:
            return Refusal("Type a question or upload a file.", supported)
        b.notes.append("text only: the existing text router answers it")
        return b.plan([b.add("answer_text", [], question=req)])

    if len(files) == 1:
        f = files[0]
        ref = file_ref(f.id)
        if f.kind == "image" and _OCR.search(req):
            b.notes.append("text in the image requested: OCR")
            return b.plan([b.add("ocr_image", [ref])])
        if f.kind == "image":
            b.notes.append("one image: ask the vision model directly")
            return b.plan([b.add("describe_image", [ref], question=req or None)])
        if f.kind == "audio":
            t = b.add("transcribe", [ref])
            if not req or _TRANSCRIBE.search(req):
                b.notes.append("transcript requested")
                return b.plan([t])
            b.notes.append("transcribe, then answer the question about it")
            return b.plan([b.add("answer_text", [t], question=req)])
        if f.kind == "video" and req and f.has_audio and video_need(req) == "audio":
            t = b.add("transcribe", [b.add("extract_audio", [ref])])
            b.notes.append("the question is about what is said: only the audio track is read, not the frames")
            return b.plan([t] if _TRANSCRIBE.search(req) else [b.add("answer_text", [t], question=req)])
        if f.kind == "video" and req and video_need(req) == "visual":
            b.notes.append("the question is about what can be seen: only the frames are read, not the audio track")
            return b.plan([b.add("describe_image", [b.add("video_contact_sheet", [ref])],
                                 question=req)])         # describe_image itself tells the model it is looking at frames of one video
        if f.kind == "video":
            c = _context(b, f)
            b.notes.append("video: frames + audio track, combined")
            return b.plan([c] if not req else [b.add("answer_text", [c], question=req)])
        t = b.add("extract_document", [ref])
        if re.search(r"\b(extract|raw text|text of|plain text)\b", req, re.I) and not _SUMMARISE.search(req):
            b.notes.append("text extraction requested")
            return b.plan([t])
        b.notes.append("extract the text, then answer from it")
        return b.plan([b.add("answer_text", [t], question=req or "Summarise this document concisely.")])

    ctx = [_context(b, f) for f in files]
    b.notes.append(f"{len(files)} files: each turned into text, then one answer over all of them")
    return b.plan([b.add("answer_text", ctx, question=req or "Summarise each item, then give an overall summary.")])


def instruction_from_text(text: str, registry: Registry) -> str | None:
    """Does text found in a file read like a request for the assistant to DO something (speak, edit, generate...)?
    Used only when the language-model planner is unavailable. Returns the instruction or None. Questions and plain
    sentences are not instructions: only requests the rule planner would act on or explicitly refuse."""
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t or len(t) > 300:
        return None
    p = rule_plan(t, [], registry)
    if isinstance(p, Refusal):
        return None if p.reason.startswith(("Type a question", "What should I say")) else t
    return t if any(n.tool in ACTING_TOOLS for n in p.nodes) else None