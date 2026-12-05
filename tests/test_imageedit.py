"""edit_image: the tool, its picture check and retry, the engine's memory handling, and the whole path from a sentence to an edited picture.
No GPU: a fake engine stands in for InstructPix2Pix."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from PIL import Image  # noqa: E402

from neuroroute.multimodal.graph import Node, Plan  # noqa: E402
from neuroroute.multimodal.pipeline import build_system, run_request  # noqa: E402
from neuroroute.multimodal.registry import default_registry  # noqa: E402
from neuroroute.multimodal.runner import GraphRunner, ToolContext, ToolError, Value  # noqa: E402
from neuroroute.multimodal.tools.imageedit import (DiffusersEditEngine, change_amount, edit_score, make_edit_image,  # noqa: E402
                                                   prepare_image)
from test_tools import MM, FakeAsr, FakeClient, FakeRouter, FakeTts, FakeVision  # noqa: E402

R = default_registry()


def picture(path: Path, size=(160, 120), kind="noise") -> Path:
    im = Image.effect_noise(size, 80).convert("RGB") if kind == "noise" else Image.new("RGB", size, (200, 30, 30))
    im.save(path)
    return path


class FakeEdit:
    """Stands in for InstructPix2Pix. mode: 'change' paints a visible change, 'same' returns the input untouched (to exercise the retry),
    'black' returns a flat black picture. The first call may behave differently from later ones (first=...)."""
    last_load_ms = 0.0

    def __init__(self, mode="change", first=None):
        self.mode, self.first, self.calls = mode, first, []

    def edit(self, image, instruction, seed, steps, guidance, image_guidance):
        self.calls.append(dict(size=image.size, instruction=instruction, seed=seed, steps=steps, guidance=guidance, image_guidance=image_guidance))
        mode = self.first if (self.first and len(self.calls) == 1) else self.mode
        if mode == "same":
            return image.copy()
        if mode == "black":
            return Image.new("RGB", image.size, (0, 0, 0))
        out = image.copy()
        out.paste((255, 255, 0), (0, 0, image.width // 2, image.height))             # a big visible change
        return out


def real_png(size=(96, 64)) -> bytes:
    """A picture PIL can fully decode (the ingest tests' real_png() is only a valid header)."""
    import io
    buf = io.BytesIO()
    Image.effect_noise(size, 80).convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def run(tool, tmp_path, src, instruction="make it yellow", variant="default"):
    return tool.run(ToolContext(tmp_path / "job"), [Value("image", path=src)], {"instruction": instruction}, variant)


# ---- preparing the picture ---------------------------------------------------------------------------------------------------------
def test_a_large_picture_is_shrunk_to_the_limit_with_sides_that_are_multiples_of_eight(tmp_path):
    img, orig = prepare_image(picture(tmp_path / "a.png", (1999, 1001)), 512)
    assert orig == (1999, 1001) and max(img.size) <= 512 and img.width % 8 == 0 and img.height % 8 == 0 and img.mode == "RGB"
    assert img.width / img.height == pytest.approx(1999 / 1001, rel=0.05)                  # shape is kept


def test_a_small_picture_is_not_enlarged_and_a_transparent_one_is_flattened_onto_white(tmp_path):
    img, _ = prepare_image(picture(tmp_path / "a.png", (203, 101)), 512)
    assert img.size == (200, 96)                                                           # rounded down to multiples of 8, never up
    rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    rgba.save(tmp_path / "t.png")
    flat, _ = prepare_image(tmp_path / "t.png")
    assert flat.mode == "RGB" and flat.getpixel((5, 5)) == (255, 255, 255)


# ---- the picture check ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("spread,change,passes", [(60, 40, True), (60, 0.2, False), (60, 130, False), (2, 40, False), (60, 3.0, True)])
def test_the_score_passes_a_real_change_and_fails_nothing_changed_everything_changed_or_a_flat_picture(spread, change, passes):
    assert (edit_score(spread, change) >= 0.5) is passes


def test_change_amount_is_zero_for_the_same_picture_and_large_for_a_different_one(tmp_path):
    a, b = picture(tmp_path / "a.png"), picture(tmp_path / "b.png", kind="flat")
    assert change_amount(a, a) == 0.0 and change_amount(a, b) > 20


# ---- the tool --------------------------------------------------------------------------------------------------------------------------
def test_the_tool_gives_the_model_a_shrunk_picture_and_returns_a_png_with_a_note_about_the_size(tmp_path):
    eng = FakeEdit()
    tool = make_edit_image(R["edit_image"], eng, steps=7, max_side=64)
    res = run(tool, tmp_path, picture(tmp_path / "in.png", (400, 200)), "give him a hat")
    assert eng.calls[0]["size"] == (64, 32) and eng.calls[0]["steps"] == 7 and eng.calls[0]["instruction"] == "give him a hat"
    assert res.value.type == "image" and Path(res.value.path).exists() and res.value.meta["size"] == "64x32"
    assert "reduced from 400x200 to 64x32" in res.meta["note"] and res.model == "instruct-pix2pix"


def test_the_strong_variant_asks_for_a_bigger_move_and_a_new_seed(tmp_path):
    eng = FakeEdit()
    tool = make_edit_image(R["edit_image"], eng, max_side=64)
    src = picture(tmp_path / "in.png", (64, 64))
    run(tool, tmp_path, src, variant="default")
    run(tool, tmp_path, src, variant="strong")
    a, b = eng.calls
    assert b["image_guidance"] < a["image_guidance"] and b["guidance"] > a["guidance"] and a["seed"] != b["seed"]


def test_blocked_and_empty_instructions_never_reach_the_model(tmp_path):
    eng = FakeEdit()
    tool = make_edit_image(R["edit_image"], eng, max_side=64)
    src = picture(tmp_path / "in.png", (64, 64))
    with pytest.raises(ToolError, match="will not make that kind of edit"):
        run(tool, tmp_path, src, "make her naked")
    with pytest.raises(ToolError, match="empty"):
        run(tool, tmp_path, src, "   ")
    assert eng.calls == []


def test_a_long_instruction_is_cut_and_the_result_says_so(tmp_path):
    eng = FakeEdit()
    tool = make_edit_image(R["edit_image"], eng, max_side=64)
    res = run(tool, tmp_path, picture(tmp_path / "in.png", (64, 64)), "make it more and more colourful " * 30)
    assert len(eng.calls[0]["instruction"]) <= 300 and "only the first" in res.meta["note"]


def test_a_file_that_is_not_a_picture_is_an_error_not_a_crash(tmp_path):
    bad = tmp_path / "x.png"
    bad.write_bytes(b"not a picture")
    with pytest.raises(ToolError, match="could not open the image"):
        run(make_edit_image(R["edit_image"], FakeEdit()), tmp_path, bad)


def test_memory_is_freed_before_the_edit(tmp_path):
    order = []
    eng = FakeEdit()
    real = eng.edit
    eng.edit = lambda *a: (order.append("edit"), real(*a))[1]
    tool = make_edit_image(R["edit_image"], eng, max_side=64, before=lambda: (order.append("free"), ["qwen3:4b"])[1])
    res = run(tool, tmp_path, picture(tmp_path / "in.png", (64, 64)))
    assert order == ["free", "edit"] and res.meta["unloaded"] == ["qwen3:4b"]


# ---- the retry ------------------------------------------------------------------------------------------------------------------------
def runner_for(eng, max_side=64):
    return GraphRunner(R, {"edit_image": make_edit_image(R["edit_image"], eng, max_side=max_side)}, max_escalations=1)


def test_an_edit_that_changed_nothing_is_retried_stronger_and_the_better_try_is_kept(tmp_path):
    eng = FakeEdit(mode="change", first="same")
    src = Value("image", path=picture(tmp_path / "in.png", (64, 64)))
    res = runner_for(eng).run(Plan([Node("n1", "edit_image", ["file:f1"], {"instruction": "add a hat"})], ["n1"]), {"f1": src}, ToolContext(tmp_path / "job"))
    n = res.nodes[0]
    assert res.ok and n.status == "passed" and [a["variant"] for a in n.attempts] == ["round 1", "round 2"]
    assert (n.attempts[0]["score"] or 0) < 0.5 <= (n.score or 0) and eng.calls[1]["image_guidance"] < eng.calls[0]["image_guidance"]


def test_when_every_try_fails_the_check_the_job_still_returns_the_best_picture_and_says_low_confidence(tmp_path):
    eng = FakeEdit(mode="black")
    src = Value("image", path=picture(tmp_path / "in.png", (64, 64)))
    res = runner_for(eng).run(Plan([Node("n1", "edit_image", ["file:f1"], {"instruction": "add a hat"})], ["n1"]), {"f1": src}, ToolContext(tmp_path / "job"))
    n = res.nodes[0]
    assert n.status == "low_confidence" and n.stop_reason == "top_of_ladder" and len(eng.calls) == 3 and len(n.attempts) == 3 and res.outputs


# ---- the engine's memory handling (same ladder as the generator) -----------------------------------------------------------------------
def test_the_edit_engine_retries_once_with_the_smallest_memory_setting_and_names_the_right_download_command(tmp_path):
    (tmp_path / "instruct-pix2pix").mkdir()
    (tmp_path / "instruct-pix2pix" / "model_index.json").write_text("{}")
    log = []

    class Eng(DiffusersEditEngine):
        def __init__(self, *a, fail_times=1, **k):
            super().__init__(*a, **k)
            self.fail = fail_times

        def _build(self): log.append(("build", self.mode)); return object()
        def _free_gpu(self): self._pipe = None
        def _free_gpu_cache(self): pass

        def edit(self, image, instruction, seed, steps, guidance, image_guidance):
            def go(pipe):
                log.append(("run", self.mode))
                if self.fail > 0:
                    self.fail -= 1
                    raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
                return "edited"
            return self._guarded(go)

    assert Eng(tmp_path).edit(None, "x", 1, 1, 1.0, 1.0) == "edited"
    assert log == [("build", "model"), ("run", "model"), ("build", "sequential"), ("run", "sequential")]
    with pytest.raises(ToolError, match="smallest setting"):
        Eng(tmp_path, fail_times=5).edit(None, "x", 1, 1, 1.0, 1.0)
    with pytest.raises(ToolError, match="fetch_models.py --edit"):
        DiffusersEditEngine(tmp_path / "nowhere").edit(None, "x", 1, 1, 1.0, 1.0)


# ---- the whole path: a sentence and a picture in, an edited picture out -------------------------------------------------------------------
def make_system(edit=None):
    engines = {"tts": FakeTts(), "asr": FakeAsr([]), "vision": FakeVision({})}
    if edit is not None:
        engines["imageedit"] = edit
    return build_system(MM, with_llm=False, client=FakeClient(), router=FakeRouter(), trace_dir=None, engines=engines)


def test_a_sentence_and_a_picture_become_an_edit_plan_and_an_edited_picture(tmp_path):
    eng = FakeEdit()
    out = run_request(make_system(eng), "give the man a hat", [("man.png", real_png())], tmp_path)
    assert out.ok and [n.tool for n in out.plan.nodes] == ["edit_image"] and out.job.outputs[0].type == "image"
    assert eng.calls and eng.calls[0]["instruction"] == "give the man a hat" and Path(out.job.outputs[0].path).exists()
    assert out.job.nodes[0].status == "passed" and out.job.nodes[0].score >= 0.5


def test_without_the_model_the_request_is_refused_with_the_command_to_run_and_nothing_runs(tmp_path):
    out = run_request(make_system(None), "give the man a hat", [("man.png", real_png())], tmp_path)
    assert not out.ok and out.job is None and out.unavailable == ["edit_image"]
    assert "fetch_models.py --edit" in out.message


def test_enhancing_is_still_not_implemented_and_the_message_says_so(tmp_path):
    out = run_request(make_system(FakeEdit()), "make it sharper", [("man.png", real_png())], tmp_path)
    assert not out.ok and out.unavailable == ["enhance_image"] and "not implemented" in out.message


def test_the_readiness_list_has_an_editing_row_that_says_what_to_run(tmp_path, monkeypatch):
    import importlib
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
    ml = importlib.import_module("mm_logic")
    import neuroroute.multimodal.tools.imagegen as ig
    mm = {**MM, "models_dir": tmp_path, "imageedit": {**MM["imageedit"], "engine": "pix2pix"}}
    monkeypatch.setattr(ig, "libraries_present", lambda: True)
    row = {c.name: c for c in ml.readiness(mm)}["image editing (InstructPix2Pix)"]
    assert not row.ok and "fetch_models.py --edit" in row.fix
    (tmp_path / "instruct-pix2pix").mkdir()
    (tmp_path / "instruct-pix2pix" / "model_index.json").write_text("{}")
    assert {c.name: c for c in ml.readiness(mm)}["image editing (InstructPix2Pix)"].ok


# ---- FLUX.2 klein: the second engine behind the same tool (no GPU: fakes stand in for torch and the libraries) --------------------------
import importlib.util as _ilu  # noqa: E402

from neuroroute.multimodal.tools.imageedit import DiffusersKleinEngine  # noqa: E402


class FakeKlein(FakeEdit):
    MULTIPLE, USES_GUIDANCE, MODEL_NAME = 16, False, "fake-klein"
    VARIANTS = {"default": (7, 1.0, 1.0), "strong": (99, 1.0, 1.0)}


def test_prepare_image_can_round_sides_to_multiples_of_sixteen_and_never_below_that(tmp_path):
    img, orig = prepare_image(picture(tmp_path / "a.png", (203, 117)), max_side=512, multiple=16)
    assert orig == (203, 117) and img.size == (192, 112)
    img, _ = prepare_image(picture(tmp_path / "b.png", (1000, 500)), max_side=100, multiple=16)
    assert img.size == (96, 48) and all(side % 16 == 0 for side in img.size)
    img, _ = prepare_image(picture(tmp_path / "c.png", (10, 9)), max_side=512, multiple=16)
    assert img.size == (16, 16)


def test_the_tool_uses_the_engines_own_picture_grid_seeds_and_name_and_reports_no_guidance_for_a_model_that_ignores_it(tmp_path):
    eng = FakeKlein()
    res = run(make_edit_image(R["edit_image"], eng, steps=4, max_side=512), tmp_path, picture(tmp_path / "p.png", (203, 117)))
    assert eng.calls[0]["size"] == (192, 112) and eng.calls[0]["seed"] == 7 and eng.calls[0]["steps"] == 4
    assert res.model == "fake-klein" and res.meta["seed"] == 7 and res.meta["steps"] == 4
    assert "guidance" not in res.meta and "image_guidance" not in res.meta
    run(make_edit_image(R["edit_image"], eng), tmp_path, picture(tmp_path / "p.png", (203, 117)), variant="strong")
    assert eng.calls[1]["seed"] == 99
    plain = run(make_edit_image(R["edit_image"], FakeEdit()), tmp_path, picture(tmp_path / "q.png"))
    assert plain.model == "instruct-pix2pix" and plain.meta["image_guidance"] == 2.5 and plain.meta["guidance"] == 7.5


def test_klein_without_its_weights_names_the_command_that_downloads_them(tmp_path):
    with pytest.raises(ToolError, match="fetch_models.py --edit-klein"):
        DiffusersKleinEngine(tmp_path / "nowhere").edit(None, "x", 1, 4, 1.0, 1.0)


def test_klein_says_plainly_what_is_missing_instead_of_a_traceback(tmp_path, monkeypatch):
    import types
    (tmp_path / "flux2-klein-4b").mkdir()
    (tmp_path / "flux2-klein-4b" / "model_index.json").write_text("{}")
    cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, bfloat16="bf16"))
    with pytest.raises(ToolError, match="needs an NVIDIA GPU"):
        DiffusersKleinEngine(tmp_path).edit(None, "x", 1, 4, 1.0, 1.0)
    cuda.is_available = lambda: True
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)                  # None in sys.modules makes `import bitsandbytes` fail
    with pytest.raises(ToolError, match=r"newer libraries.*uv add -U diffusers transformers accelerate bitsandbytes"):
        DiffusersKleinEngine(tmp_path).edit(None, "x", 1, 4, 1.0, 1.0)


def test_the_engine_setting_picks_klein_and_its_own_folder_steps_and_size(tmp_path, monkeypatch):
    import neuroroute.multimodal.tools as T
    made = {}

    class Spy(FakeEdit):
        def __init__(self, models_dir, folder, offload):
            super().__init__()
            made.update(models_dir=models_dir, folder=folder, offload=offload)

    monkeypatch.setattr(T, "libraries_present", lambda: True)
    monkeypatch.setattr(T, "DiffusersKleinEngine", Spy)
    monkeypatch.setattr(T, "DiffusersEditEngine", lambda *a: pytest.fail("pix2pix must not be built when engine is klein"))
    mm = {**MM, "imageedit": {**MM["imageedit"], "engine": "klein"}}
    tools = T.build_tools(R, mm, engines={})
    assert "edit_image" in tools and made["folder"] == "flux2-klein-4b"
    from neuroroute.multimodal.config import DEFAULTS
    assert mm["imageedit"]["klein"]["steps"] == 4 and DEFAULTS["imageedit"]["engine"] == "pix2pix"   # without a yaml the safe engine is used


def test_the_readiness_row_follows_the_engine_and_names_the_klein_download(tmp_path, monkeypatch):
    import importlib
    _sys = sys
    _sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
    ml = importlib.import_module("mm_logic")
    import neuroroute.multimodal.tools.imagegen as ig
    monkeypatch.setattr(ig, "libraries_present", lambda: True)
    mm = {**MM, "models_dir": tmp_path, "imageedit": {**MM["imageedit"], "engine": "klein"}}
    row = {c.name: c for c in ml.readiness(mm)}["image editing (FLUX.2 klein 4B)"]
    assert not row.ok and "fetch_models.py --edit-klein" in row.fix
    (tmp_path / "flux2-klein-4b").mkdir()
    (tmp_path / "flux2-klein-4b" / "model_index.json").write_text("{}")
    assert {c.name: c for c in ml.readiness(mm)}["image editing (FLUX.2 klein 4B)"].ok


def _load_script(name):
    spec = _ilu.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_download_skips_the_unused_single_file_copy_and_fails_loudly_when_no_weights_arrive(tmp_path, monkeypatch):
    import types
    fm = _load_script("fetch_models")
    calls = []
    dest = tmp_path / "flux2-klein-4b"

    def hub(lands: bool):
        def snapshot_download(repo, **kw):
            calls.append((repo, kw))
            if lands:
                for d in ("transformer", "text_encoder"):
                    (dest / d).mkdir(parents=True, exist_ok=True)
                    (dest / d / "model.safetensors").write_bytes(b"x")
                (dest / "model_index.json").write_text("{}")
        return types.SimpleNamespace(snapshot_download=snapshot_download)

    mm = {"imageedit": MM["imageedit"]}
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub(lands=False))
    with pytest.raises(SystemExit, match="weights were not found"):
        fm.fetch_klein_model(mm, tmp_path)
    repo, kw = calls[0]
    assert repo == "black-forest-labs/FLUX.2-klein-4B" and "*" not in kw["allow_patterns"] and "*.safetensors" not in kw["allow_patterns"]
    assert {"transformer/*", "text_encoder/*", "vae/*", "tokenizer/*", "scheduler/*", "model_index.json"} <= set(kw["allow_patterns"])
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub(lands=True))
    fm.fetch_klein_model(mm, tmp_path)                                         # the files land: success
    n = len(calls)
    fm.fetch_klein_model(mm, tmp_path)                                         # a second run finds them and downloads nothing
    assert len(calls) == n


def test_a_half_downloaded_text_encoder_is_not_reported_as_complete_and_the_download_resumes(tmp_path, monkeypatch):
    import json
    import types
    fm = _load_script("fetch_models")
    dest = tmp_path / "flux2-klein-4b"
    for d in ("transformer", "text_encoder"):
        (dest / d).mkdir(parents=True)
    (dest / "model_index.json").write_text("{}")
    (dest / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"x" * 10)
    (dest / "text_encoder" / "model-00002-of-00002.safetensors").write_bytes(b"x" * 30)          # shard 1 is missing, shard 2 is there
    index = {"metadata": {"total_size": 80}, "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
    (dest / "text_encoder" / "model.safetensors.index.json").write_text(json.dumps(index))
    assert not fm.klein_complete(dest)
    calls = []

    def snapshot_download(repo, **kw):
        calls.append(repo)
        (dest / "text_encoder" / "model-00001-of-00002.safetensors").write_bytes(b"x" * 60)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    fm.fetch_klein_model({"imageedit": MM["imageedit"]}, tmp_path)
    assert calls and fm.klein_complete(dest)
    (dest / "text_encoder" / "model-00001-of-00002.safetensors").write_bytes(b"x" * 5)           # a truncated shard is also not complete
    assert not fm.klein_complete(dest)


def test_the_probe_edits_twice_logs_time_and_memory_and_writes_a_before_after_sheet(tmp_path):
    kl = _load_script("try_klein")
    eng, lines = FakeKlein(), []
    saved = kl.run_probe(eng, picture(tmp_path / "p.png", (203, 117)), "put a hat on", steps=4, seed=3, max_side=512, runs=2, out=tmp_path / "o", log=lines.append)
    assert len(saved) == 2 and all(p.exists() for p in saved) and (tmp_path / "o" / "before_after.png").exists()
    assert [c["seed"] for c in eng.calls] == [3, 3] and all(c["size"] == (192, 112) for c in eng.calls)
    text = "\n".join(lines)
    assert "run 1:" in text and "run 2:" in text and "GPU peak" in text and "app check score" in text
    with Image.open(tmp_path / "o" / "before_after.png") as im:
        assert im.size == (192 * 2, 112)


def test_a_failed_edit_keeps_its_traceback_in_a_file_says_where_it_failed_and_drops_the_pipeline_so_the_next_request_rebuilds(tmp_path):
    (tmp_path / "flux2-klein-4b").mkdir()
    (tmp_path / "flux2-klein-4b" / "model_index.json").write_text("{}")
    built = []

    class Eng(DiffusersKleinEngine):
        def _build(self): built.append(1); return object()
        def _free_gpu(self): self._pipe = None
        def _free_gpu_cache(self): pass

    eng = Eng(tmp_path)

    def boom(pipe):
        raise NotImplementedError("Cannot copy out of meta tensor; no data!")
    with pytest.raises(ToolError, match=r"NotImplementedError.*meta tensor.* at test_imageedit.py:\d+ \(full trace: .*last_error.txt\)"):
        eng._guarded(boom)
    text = (tmp_path / "last_error.txt").read_text()
    assert "meta tensor" in text and "Traceback" in text and "boom" in text
    assert eng._pipe is None                                   # the failed pipeline is gone
    assert eng._guarded(lambda pipe: "ok") == "ok" and len(built) == 2


def test_klein_never_uses_layer_by_layer_offload_which_breaks_four_bit_weights():
    import inspect
    assert "enable_sequential_cpu_offload" not in inspect.getsource(DiffusersKleinEngine._build)


# ---- the vision judge: a picture that changed is also shown, next to the original, to a vision model ---------------------------------------
class Judge:
    def __init__(self, *answers, boom=False):
        self.answers, self.asked, self.boom = list(answers), [], boom

    def ask(self, path, question):
        self.asked.append((path.exists(), question))
        if self.boom:
            raise RuntimeError("ollama is down")
        return {"message": {"content": self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]}}


def judged_run(eng, judge, tmp_path):
    from neuroroute.multimodal.graph import Node, Plan
    runner = GraphRunner(R, {"edit_image": make_edit_image(R["edit_image"], eng, max_side=64, judge=judge)}, max_escalations=1)
    src = Value("image", path=picture(tmp_path / "in.png", (64, 64)))
    return runner.run(Plan([Node("n1", "edit_image", ["file:f1"], {"instruction": "add one more monkey"})], ["n1"]), {"f1": src}, ToolContext(tmp_path / "job"))


@pytest.mark.parametrize("raw,verdict", [("YES", True), ("yes.", True), ("No", False), ("<think>hmm</think>NO, it is the same", False), ("Maybe", None), ("", None),
                                         ("LEFT: two monkeys\nRIGHT: two monkeys\nVERDICT: NO\nFIX: add a third monkey", False),
                                         ("LEFT: two monkeys\nRIGHT: three monkeys\nVERDICT: YES\nFIX: NONE", True),
                                         ("LEFT: one\nRIGHT: one\nVERDICT: unclear", None)])
def test_the_judges_words_become_yes_no_or_no_verdict(tmp_path, raw, verdict):
    from neuroroute.multimodal.tools.imageedit import judge_edit
    a = Image.new("RGB", (32, 32), (10, 10, 10))
    got, text = judge_edit(Judge(raw), a, a, "add a hat", tmp_path / "c.png")
    assert got is verdict and not (tmp_path / "c.png").exists()                        # the comparison picture is cleaned up


def test_the_judge_sees_both_pictures_side_by_side_and_the_instruction(tmp_path):
    from neuroroute.multimodal.tools.imageedit import side_by_side
    assert side_by_side(Image.new("RGB", (40, 30)), Image.new("RGB", (40, 30))).size == (96, 30)
    j = Judge("YES")
    judged_run(FakeEdit(), j, tmp_path)
    exists, question = j.asked[0]
    assert exists and "add one more monkey" in question and "LEFT" in question and "RIGHT" in question


def test_a_picture_that_changed_but_does_not_show_what_was_asked_is_retried_and_flagged_if_it_never_does(tmp_path):
    eng, j = FakeEdit(), Judge("NO")
    res = judged_run(eng, j, tmp_path)
    n = res.nodes[0]
    assert len(eng.calls) == 3 and n.status == "low_confidence" and n.score == 0.45 and res.outputs      # tried three times, kept the best, said so
    assert len(j.asked) == 3 and len(list((tmp_path / "job").glob("image_*.png"))) == 1                 # only the kept picture is left behind


def test_a_second_try_that_the_judge_accepts_is_kept(tmp_path):
    res = judged_run(FakeEdit(), Judge("NO", "YES"), tmp_path)
    n = res.nodes[0]
    assert n.status == "passed" and n.score == 1.0 and [a["variant"] for a in n.attempts] == ["round 1", "round 2"]


def test_a_judge_that_is_down_or_unsure_never_fails_an_edit_on_its_own(tmp_path):
    for i, judge in enumerate((Judge("I cannot tell"), Judge("x", boom=True))):
        (tmp_path / str(i)).mkdir()
        res = judged_run(FakeEdit(), judge, tmp_path / str(i))
        assert res.nodes[0].status == "passed" and res.nodes[0].score == 1.0 and len(res.nodes[0].attempts) == 1


def test_no_model_call_is_spent_judging_a_picture_that_already_failed_the_pixel_check(tmp_path):
    j = Judge("YES")
    res = judged_run(FakeEdit(mode="same"), j, tmp_path)
    assert res.nodes[0].status == "low_confidence" and j.asked == []


# ---- the loop: generate -> check -> sharpen the instruction with the critic's hint -> again, from the original -----------------------------
def tool_for(eng, judge, rounds=3, size=64):
    return make_edit_image(R["edit_image"], eng, max_side=size, judge=judge, max_rounds=rounds)


def test_the_critics_fix_hint_is_added_to_the_next_round_which_starts_again_from_the_original_with_a_new_seed(tmp_path):
    eng = FakeEdit()
    critic = Judge("LEFT: two monkeys\nRIGHT: two monkeys\nVERDICT: NO\nFIX: Add a third monkey on the right branch and keep the two others",
                   "LEFT: two monkeys\nRIGHT: three monkeys\nVERDICT: YES\nFIX: NONE")
    res = run(tool_for(eng, critic), tmp_path, picture(tmp_path / "in.png", (64, 64)), "add one more monkey")
    assert len(eng.calls) == 2
    first, second = eng.calls
    assert first["instruction"] == "add one more monkey"
    assert second["instruction"].startswith("add one more monkey.") and "Add a third monkey on the right branch" in second["instruction"]
    assert second["size"] == first["size"] and second["seed"] != first["seed"] and second["image_guidance"] < first["image_guidance"]
    rounds = res.value.meta["rounds"]
    assert [r["check"] for r in rounds] == ["not as asked", "ok"] and rounds[0]["fix"].startswith("Add a third monkey")
    assert "note" not in res.value.meta and res.meta["rounds"] == 2                          # a success is not a warning
    # the second check is asked about the SHARPENED instruction
    assert "Add a third monkey" not in critic.asked[1][1] and "add one more monkey" in critic.asked[1][1]        # the critic never sees the sharpened wording


def test_a_critic_that_says_no_without_a_usable_hint_gets_a_stronger_fixed_wording_and_each_round_a_new_seed(tmp_path):
    eng = FakeEdit()
    res = run(tool_for(eng, Judge("VERDICT: NO\nFIX: NONE")), tmp_path, picture(tmp_path / "in.png", (64, 64)), "add a hat")
    assert len(eng.calls) == 3 and len({c["seed"] for c in eng.calls}) == 3
    assert "in the foreground" in eng.calls[1]["instruction"] and "everything else" in eng.calls[2]["instruction"]
    assert all(c["instruction"].startswith("add a hat") for c in eng.calls)
    assert "still could not see the change" in res.value.meta["note"] and res.value.meta["check_score"] == 0.45


def test_the_round_limit_is_honoured_and_one_means_no_retry(tmp_path):
    for limit in (1, 2):
        eng, j = FakeEdit(), Judge("NO")
        d = tmp_path / str(limit)
        d.mkdir()
        run(tool_for(eng, j, rounds=limit), d, picture(d / "in.png", (64, 64)))
        assert len(eng.calls) == limit == len(j.asked)


def test_a_round_that_does_not_fit_in_the_time_left_is_not_started_and_the_best_so_far_is_kept(tmp_path):
    eng = FakeEdit()
    ctx = ToolContext(tmp_path / "job", extras={"time_left_ms": 0.0})
    res = tool_for(eng, Judge("NO")).run(ctx, [Value("image", path=picture(tmp_path / "in.png", (64, 64)))], {"instruction": "add a hat"}, "default")
    assert len(eng.calls) == 1 and "time budget ran out" in res.value.meta["note"] and Path(res.value.path).exists()
    eng2 = FakeEdit()
    tool_for(eng2, Judge("NO")).run(ToolContext(tmp_path / "job2"), [Value("image", path=picture(tmp_path / "in.png", (64, 64)))], {"instruction": "add a hat"}, "default")
    assert len(eng2.calls) == 3                                                                      # no limit given = all the rounds


def test_the_runner_hands_the_time_left_to_the_tool(tmp_path):
    seen = []
    eng = FakeEdit()
    tool = tool_for(eng, None)
    inner = tool.run
    tool.run = lambda ctx, *a: (seen.append(ctx.extras.get("time_left_ms")), inner(ctx, *a))[1]
    runner = GraphRunner(R, {"edit_image": tool}, max_escalations=1)
    src = Value("image", path=picture(tmp_path / "in.png", (64, 64)))
    runner.run(Plan([Node("n1", "edit_image", ["file:f1"], {"instruction": "add a hat"})], ["n1"]), {"f1": src}, ToolContext(tmp_path / "job"), budget_ms=90000)
    assert len(seen) == 1 and 0 < seen[0] <= 90000


def test_a_round_that_crashes_after_a_good_first_picture_keeps_the_first_picture(tmp_path):
    class Flaky(FakeEdit):
        def edit(self, *a):
            if len(self.calls) == 1:
                self.calls.append({})
                raise RuntimeError("out of memory")
            return super().edit(*a)
    res = run(tool_for(Flaky(), Judge("NO")), tmp_path, picture(tmp_path / "in.png", (64, 64)))
    assert Path(res.value.path).exists() and "round 2 failed" in res.value.meta["note"] and len(res.value.meta["rounds"]) == 1
    with pytest.raises(RuntimeError):                                                                  # a crash in round 1 is still an error
        class Bad(FakeEdit):
            def edit(self, *a):
                raise RuntimeError("boom")
        run(tool_for(Bad(), Judge("NO")), tmp_path, picture(tmp_path / "in.png", (64, 64)))


def test_the_hint_is_cleaned_cut_and_filtered_because_it_comes_from_a_model_that_read_the_picture(tmp_path):
    from neuroroute.multimodal.tools.imageedit import MAX_FIX_CHARS, MAX_INSTRUCTION_CHARS, next_instruction, parse_fix
    assert parse_fix('VERDICT: NO\nFIX: "Add a third monkey on the branch."') == "Add a third monkey on the branch."
    assert parse_fix("FIX: NONE") == "" and parse_fix("FIX: none.") == "" and parse_fix("FIX: ok") == "" and parse_fix("no fix line") == ""
    assert parse_fix("FIX: make the person naked") == ""                                              # the same word list that guards the user's own text
    assert len(parse_fix("FIX: " + "word " * 100)) <= MAX_FIX_CHARS
    long = "make the whole beach look like a stormy night " * 8
    got = next_instruction(long, "Add lightning over the sea", 1)
    assert len(got) <= MAX_INSTRUCTION_CHARS and "Add lightning over the sea" in got and got.endswith(".")
    assert "naked" not in next_instruction("add a hat", parse_fix("FIX: add a naked man"), 1)
    assert next_instruction("add a hat", "", 1).endswith("in the foreground.") and "everything else" in next_instruction("add a hat", "", 2)


def test_without_a_vision_model_a_picture_that_barely_changed_is_still_retried_inside_the_tool(tmp_path):
    eng = FakeEdit(mode="change", first="same")
    res = run(tool_for(eng, None), tmp_path, picture(tmp_path / "in.png", (64, 64)))
    assert len(eng.calls) == 2 and [r["check"] for r in res.value.meta["rounds"]] == ["unchecked", "unchecked"] and res.value.meta["check_score"] == 1.0


def test_the_rounds_count_as_attempts_so_the_escalation_count_and_the_page_graph_show_them(tmp_path):
    res = judged_run(FakeEdit(), Judge("NO", "NO", "YES"), tmp_path)
    n = res.nodes[0]
    assert n.status == "passed" and len(n.attempts) == 3 and [a["check"] for a in n.attempts] == ["not as asked", "not as asked", "ok"]
    assert sum(1 for x in res.nodes if len(x.attempts) > 1) == 1


def test_a_separate_critic_model_can_be_named_and_otherwise_the_picture_reading_model_checks(tmp_path, monkeypatch):
    import copy
    from neuroroute.multimodal import tools as T
    made = []
    monkeypatch.setattr(T, "make_edit_image", lambda spec, eng, steps, side, before=None, judge=None, max_rounds=3: made.append((judge, max_rounds)) or None)
    class V:
        def __init__(self, url, model, *a): self.model = model
        def ask(self, *a): return {}
    monkeypatch.setattr(T, "OllamaVision", V)
    for critic, expect in (("", "qwen"), ("big:8b", "big:8b")):
        mm = copy.deepcopy(MM)
        mm["vision"]["model"], mm["imageedit"]["critic_model"], mm["imageedit"]["max_rounds"] = "qwen", critic, 2
        made.clear()
        T.build_tools(R, mm, client=FakeClient(), router=FakeRouter(), engines={"imageedit": FakeEdit(), "asr": object(), "tts": object()})
        assert made and made[0][0].model == expect and made[0][1] == 2


# ---- describe each picture alone, then compare the two descriptions ---------------------------------------------------------------------
class TextJudge:
    """A judge that can also answer without a picture. describe: the answers for the two single-picture questions; compare: the text answer."""
    def __init__(self, describe, compare, boom_text=False):
        self.describe, self.compare, self.boom_text = list(describe), list(compare), boom_text
        self.pictures, self.texts = [], []

    def ask(self, path, question):
        self.pictures.append((Image.open(path).size, question))
        return {"message": {"content": self.describe.pop(0) if len(self.describe) > 1 else self.describe[0]}}

    def ask_text(self, question):
        self.texts.append(question)
        if self.boom_text:
            raise RuntimeError("down")
        return {"message": {"content": self.compare.pop(0) if len(self.compare) > 1 else self.compare[0]}}


def test_a_judge_that_can_answer_without_a_picture_sees_each_picture_alone_and_then_only_the_two_descriptions(tmp_path):
    from neuroroute.multimodal.tools.imageedit import judge_edit
    same = "A monkey on the left of the branch and a monkey on the right of it, with a sign below. COUNT: 2"
    j = TextJudge([same, same],
                  ["VERDICT: NO\nFIX: Add a third monkey on the right branch"])
    a, b = Image.new("RGB", (40, 30)), Image.new("RGB", (40, 30))
    verdict, raw = judge_edit(j, a, b, "add one more monkey", tmp_path / "c.png")
    assert verdict is False and [size for size, _ in j.pictures] == [(40, 30), (40, 30)]          # one picture each time, never the pair
    assert len(j.texts) == 1 and "BEFORE" in j.texts[0] and j.texts[0].count("A monkey on the left") == 2 and "add one more monkey" in j.texts[0]
    assert raw.startswith("BEFORE: A monkey on the left") and "AFTER:" in raw and "FIX: Add a third monkey" in raw and not (tmp_path / "c.png").exists()


def test_the_described_check_gives_no_verdict_rather_than_a_wrong_one_when_a_step_fails(tmp_path):
    from neuroroute.multimodal.tools.imageedit import judge_edit
    a = Image.new("RGB", (40, 30))
    long_text = "A monkey on the left of the branch and a monkey on the right of it, with a sign below."
    assert judge_edit(TextJudge([long_text], ["VERDICT: NO"], boom_text=True), a, a, "add a hat", tmp_path / "c.png")[0] is None
    assert judge_edit(TextJudge([""], ["VERDICT: NO"]), a, a, "add a hat", tmp_path / "c.png")[0] is None            # an empty description: nothing to compare
    assert judge_edit(TextJudge([long_text], ["unclear"]), a, a, "add a hat", tmp_path / "c.png")[0] is None


def test_the_loop_uses_the_described_check_and_shows_both_descriptions_on_the_page(tmp_path):
    two = "Two monkeys sit on a branch above a wooden sign in a green forest. COUNT: 2"
    j = TextJudge([two, two, "Three monkeys sit on a branch above a wooden sign in a green forest. COUNT: 3"],
                  ["VERDICT: NO\nFIX: Add a third monkey on the right branch", "VERDICT: YES\nFIX: NONE"])
    res = judged_run(FakeEdit(), j, tmp_path)
    n = res.nodes[0]
    assert n.status == "passed" and [a["check"] for a in n.attempts] == ["not as asked", "ok"]
    assert len(j.pictures) == 3 and len(j.texts) == 2                                       # the original is described once, the edit once per round
    assert "BEFORE: Two monkeys" in n.attempts[0]["critic"] and all("add one more monkey" not in q for _, q in j.pictures)               # the pictures are described without the instruction
    assert all("add one more monkey" in q and "Add a third" not in q.split("Description")[0] for q in j.texts)


def test_the_vision_engine_can_be_asked_without_a_picture(monkeypatch):
    from neuroroute.multimodal.tools.vision import OllamaVision
    seen = []
    eng = OllamaVision("http://x", "m")
    monkeypatch.setattr(eng, "_post", lambda body: (seen.append(body), {"message": {"content": "VERDICT: NO"}})[1])
    assert eng.ask_text("compare these")["message"]["content"] == "VERDICT: NO"
    assert "images" not in seen[0]["messages"][0] and seen[0]["messages"][0]["content"] == "compare these"


def test_a_hint_that_only_repeats_the_instruction_is_replaced_by_the_stronger_wording_but_a_real_hint_is_kept():
    from neuroroute.multimodal.tools.imageedit import adds_nothing, next_instruction
    assert adds_nothing("add one more monkey", "Add one more monkey to the scene.") and not adds_nothing("add one more monkey", "Add a third monkey on the right branch")
    assert "scene" not in next_instruction("add one more monkey", "Add one more monkey to the scene.", 1) and "foreground" in next_instruction("add one more monkey", "Add one more monkey to the scene.", 1)
    assert "right branch" in next_instruction("add one more monkey", "Add a third monkey on the right branch", 1)


def test_a_description_that_echoes_the_instruction_or_repeats_itself_is_not_used_and_gives_no_verdict(tmp_path):
    from neuroroute.multimodal.tools.imageedit import judge_edit, usable_description
    good = "Two monkeys sit on a branch above a wooden sign in a green forest."
    echo = "The instruction is about adding one more monkey. The monkey must be large, clear, and in the foreground."
    stuck = "One more monkey.\n" + "The monkey is to be large and clear, not small or blurry.\n" * 4
    assert usable_description(good) and not usable_description(echo) and not usable_description(stuck) and not usable_description("ok")
    a = Image.new("RGB", (40, 30))
    j = TextJudge([good, stuck], ["VERDICT: YES"])
    verdict, raw = judge_edit(j, a, a, "add one more monkey", tmp_path / "c.png")
    assert verdict is None and not j.texts and "not usable" in raw                              # the comparison is never asked on junk


def test_an_unusable_check_is_marked_unsure_in_the_details_and_leaves_the_pixel_check_to_decide(tmp_path):
    good = "Two monkeys sit on a branch above a wooden sign in a green forest. COUNT: 2"
    j = TextJudge([good, "The instruction is about monkeys, it says add one."], ["VERDICT: YES"])
    res = judged_run(FakeEdit(), j, tmp_path)
    n = res.nodes[0]
    assert [a["check"] for a in n.attempts] == ["unsure"] and "note" not in res.values["n1"].meta      # said in DETAILS, not as a warning on the picture