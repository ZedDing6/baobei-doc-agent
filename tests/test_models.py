from pathlib import Path
from types import SimpleNamespace

import pytest

from document_agent.errors import DocumentInputError
from document_agent.models import LFM, OXR


def test_oxr_different_directories_do_not_reuse_module(tmp_path):
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "modeling_oxr.py").write_text(
            "class OXRConfig:\n"
            "    @classmethod\n"
            "    def from_pretrained(cls, path): return cls()\n"
            "class OXR:\n"
            "    @classmethod\n"
            "    def from_pretrained(cls, path, **kwargs): return cls()\n"
            "    def eval(self): return self\n"
            f"    marker = {name!r}\n"
        )
    first, second = OXR(tmp_path / "first"), OXR(tmp_path / "second")
    assert first.model.marker == "first"
    assert second.model.marker == "second"


def test_lfm_context_limit_is_checked_before_generation():
    import torch
    model = LFM.__new__(LFM)
    model.processor = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: {"input_ids": torch.zeros((1, 32768))}
    )
    with pytest.raises(DocumentInputError, match="上下文"):
        model.answer("long")
