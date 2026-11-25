import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_agent.errors import DocumentInputError
from document_agent.service import ask_document


@pytest.fixture
def fake_models(monkeypatch):
    state = {"released": 0, "loaded": []}

    class OXR:
        def __init__(self, path):
            state["loaded"].append("ocr")

        def parse(self, path):
            if state.get("fail_ocr"):
                raise RuntimeError("OCR failed")
            return "recognized text"

    class LFM:
        def __init__(self, path):
            state["loaded"].append("lfm")

        def answer(self, prompt):
            if state.get("fail_answer"):
                raise RuntimeError("generation failed")
            assert "recognized text" in prompt
            return "answer"

    def release():
        state["released"] += 1

    monkeypatch.setitem(sys.modules, "document_agent.models",
                        SimpleNamespace(OXR=OXR, LFM=LFM, release=release))
    return state


def test_text_flow(tmp_path, fake_models):
    file = tmp_path / "a.md"
    file.write_text("recognized text", encoding="utf-8")
    assert ask_document(file, "question", tmp_path)["answer"] == "answer"
    assert fake_models == {"loaded": ["lfm"], "released": 1}


@pytest.mark.parametrize("question", [" ", "q" * 4001])
def test_invalid_question(tmp_path, question):
    with pytest.raises(DocumentInputError):
        ask_document(tmp_path / "missing.txt", question, tmp_path)


@pytest.mark.parametrize("name,data", [
    ("a.pdf", b"broken pdf"),
    ("a.png", b"broken image"),
    ("a.txt", b""),
    ("a.txt", b"\xff"),
    ("a.exe", b"test"),
    ("a.txt", b"\xef\xbb\xbf"),
])
def test_invalid_documents_before_model_load(tmp_path, fake_models, name, data):
    file = tmp_path / name
    file.write_bytes(data)
    with pytest.raises(DocumentInputError):
        ask_document(file, "question", tmp_path)
    assert fake_models["loaded"] == []


def test_ocr_failure_releases(tmp_path, fake_models):
    from PIL import Image
    file = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(file)
    fake_models["fail_ocr"] = True
    with pytest.raises(RuntimeError, match="OCR failed"):
        ask_document(file, "question", tmp_path)
    assert fake_models["released"] == 1
    assert fake_models["loaded"] == ["ocr"]


def test_generation_failure_releases(tmp_path, fake_models):
    file = tmp_path / "a.txt"
    file.write_text("recognized text")
    fake_models["fail_answer"] = True
    with pytest.raises(RuntimeError, match="generation failed"):
        ask_document(file, "question", tmp_path)
    assert fake_models["released"] == 1


def test_pdf_flow(tmp_path, fake_models):
    import pymupdf
    file = tmp_path / "a.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page()
        pdf.save(file)
    result = ask_document(file, "question", tmp_path)
    assert result["chunks"] == 2
    assert fake_models["loaded"] == ["ocr", "lfm"]
    assert fake_models["released"] == 2


def test_password_pdf_before_model_load(tmp_path, fake_models):
    import pymupdf
    file = tmp_path / "locked.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(file, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader")
    with pytest.raises(DocumentInputError, match="密码"):
        ask_document(file, "question", tmp_path)
    assert fake_models["loaded"] == []


def test_file_limit_before_reading(tmp_path, fake_models):
    from document_agent.service import MAX_FILE_BYTES
    file = tmp_path / "large.txt"
    with file.open("wb") as output:
        output.truncate(MAX_FILE_BYTES + 1)
    with pytest.raises(DocumentInputError, match="20 MB"):
        ask_document(file, "question", tmp_path)
    assert fake_models["loaded"] == []


def test_missing_file(tmp_path, fake_models):
    with pytest.raises(DocumentInputError, match="不存在"):
        ask_document(tmp_path / "missing.txt", "question", tmp_path)
    assert fake_models["loaded"] == []
