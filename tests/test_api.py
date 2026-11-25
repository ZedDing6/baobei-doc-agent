from fastapi.testclient import TestClient
from document_agent import api

client = TestClient(api.app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_upload_contract(monkeypatch):
    def answer(path, question, models):
        assert path.read_text() == "条款"
        assert question == "问题"
        return {"answer": "回答", "chunks": 1, "source": str(path)}
    monkeypatch.setattr(api, "ask_document", answer)
    result = client.post("/ask", files={"file": ("policy.txt", "条款")},
                         data={"question": "问题"})
    assert result.status_code == 200
    assert result.json()["source"] == "policy.txt"


def test_invalid_uploads():
    assert client.post("/ask", files={"file": ("a.exe", b"x")},
                       data={"question": "q"}).status_code == 415
    assert client.post("/ask", files={"file": ("a.txt", b"")},
                       data={"question": "q"}).status_code == 422
    assert client.post("/ask", files={"file": ("a.txt", b"x")},
                       data={"question": " "}).status_code == 422


def test_inference_error(monkeypatch):
    def fail(*args):
        raise RuntimeError("private server path")
    monkeypatch.setattr(api, "ask_document", fail)
    result = client.post("/ask", files={"file": ("a.txt", b"x")}, data={"question": "q"})
    assert result.status_code == 500
    assert "private" not in result.text


def test_oversize_upload(monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD", 3)
    result = client.post("/ask", files={"file": ("a.txt", b"1234")}, data={"question": "q"})
    assert result.status_code == 413


def test_input_error_is_422(monkeypatch):
    from document_agent.errors import DocumentInputError
    def fail(*args):
        raise DocumentInputError("PDF 文件无效")
    monkeypatch.setattr(api, "ask_document", fail)
    response = client.post("/ask", files={"file": ("a.pdf", b"bad")}, data={"question": "q"})
    assert response.status_code == 422


def test_temp_file_removed_after_failure(monkeypatch):
    paths = []
    def fail(path, *args):
        paths.append(path)
        raise RuntimeError("failed")
    monkeypatch.setattr(api, "ask_document", fail)
    client.post("/ask", files={"file": ("a.txt", b"sample")}, data={"question": "q"})
    assert paths and not paths[0].exists()
