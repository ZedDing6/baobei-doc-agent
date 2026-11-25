import sys

import pytest

from document_agent.cli import main


def test_output_cannot_overwrite_document(tmp_path, monkeypatch):
    file = tmp_path / "policy.txt"
    file.write_text("original")
    monkeypatch.setattr(sys, "argv", ["document-agent", str(file), "question", "--output", str(file)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert file.read_text() == "original"
