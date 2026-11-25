"""HTTP entry point for local document questions."""
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from document_agent.errors import DocumentInputError
from document_agent.service import MAX_FILE_BYTES, SUPPORTED, ask_document

app = FastAPI(title="Local Document Agent", version="0.1.0")
inference_lock = Lock()
models = Path(os.environ.get("MODEL_DIR", "models")).resolve()
MAX_UPLOAD = MAX_FILE_BYTES


@app.get("/health")
def health():
    return {"status": "ok", "version": "0.1.0"}


@app.post("/ask")
def ask(file: UploadFile = File(...), question: str = Form(..., min_length=1, max_length=4000)):
    if not question.strip():
        raise HTTPException(422, "问题不能为空")
    filename = Path(file.filename or "").name
    if "\x00" in filename:
        raise HTTPException(422, "文件名无效")
    if Path(filename).suffix.lower() not in SUPPORTED:
        raise HTTPException(415, "支持 txt、md、pdf、png、jpg、jpeg、webp")
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / filename
        size = 0
        with path.open("wb") as output:
            while data := file.file.read(1024 * 1024):
                size += len(data)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "文件不能超过 20 MB")
                output.write(data)
        if size == 0:
            raise HTTPException(422, "文件不能为空")
        with inference_lock:
            try:
                result = ask_document(path, question, models)
            except DocumentInputError as error:
                raise HTTPException(422, str(error)) from None
            except Exception:
                logging.exception("Document inference failed")
                raise HTTPException(500, "文档处理失败，请查看服务日志") from None
        result["source"] = filename
        return result
