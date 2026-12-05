"""The tuning script's grid and contact sheet, with a fake edit engine (no GPU)."""
import importlib.util
import sys
from pathlib import Path

from PIL import Image

from test_imageedit import FakeEdit, picture

spec = importlib.util.spec_from_file_location("tune_edit", Path(__file__).resolve().parents[1] / "scripts" / "tune_edit.py")
tune = importlib.util.module_from_spec(spec)
sys.modules["tune_edit"] = tune
spec.loader.exec_module(tune)


def test_the_grid_edits_once_per_combination_and_writes_one_labelled_contact_sheet(tmp_path):
    eng, lines = FakeEdit(), []
    sheet = tune.run_grid(eng, picture(tmp_path / "p.png", (200, 100)), "make it night", steps=3, seed=5, max_side=64, out=tmp_path / "o", log=lines.append)
    combos = {(c["image_guidance"], c["guidance"]) for c in eng.calls}
    assert len(eng.calls) == 12 and combos == {(ig, g) for ig in tune.IMAGE_GUIDANCE for g in tune.TEXT_GUIDANCE}
    assert all(c["seed"] == 5 and c["steps"] == 3 and c["instruction"] == "make it night" for c in eng.calls)
    w, h = 64, 32 + tune.LABEL_H                                    # a 200x100 picture shrunk to 64x32 (+ the label strip)
    with Image.open(sheet) as im:
        assert im.size == ((len(tune.IMAGE_GUIDANCE) + 1) * w, len(tune.TEXT_GUIDANCE) * h)
    assert len(lines) == 12 and all("check" in l and "changed" in l for l in lines)
    assert len(list((tmp_path / "o").glob("edit_ig*_g*.png"))) == 12


def test_a_missing_tile_leaves_a_blank_cell_not_a_crash(tmp_path):
    base = Image.new("RGB", (32, 32), (9, 9, 9))
    sheet = tune.build_sheet(base, {})
    assert sheet.getpixel((sheet.width - 1, sheet.height - 1)) == (0, 0, 0)