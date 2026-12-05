"""Tests must not depend on what happens to be installed on the machine running them: pretend torch/diffusers are absent unless a test
injects its own image engine (a fake). Otherwise a computer WITH image generation set up would build the real engine in every test."""
import pytest


@pytest.fixture(autouse=True)
def _no_real_image_engine(monkeypatch):
    import neuroroute.multimodal.tools as tools
    monkeypatch.setattr(tools, "libraries_present", lambda: False)