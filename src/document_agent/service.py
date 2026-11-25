from pathlib import Path
from tempfile import TemporaryDirectory

from document_agent.errors import DocumentInputError
from document_agent.pipeline import build_chain, chunks, load_text

SUPPORTED = {".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg", ".webp"}
MAX_FILE_BYTES = 20 * 1024 * 1024


def extract_documents(file, oxr_path):
    suffix = file.suffix.lower()
    if suffix in {".txt", ".md"}:
        try:
            return load_text(file)
        except UnicodeError as error:
            raise DocumentInputError("文本文件需要使用 UTF-8 编码") from error

    import pymupdf
    from PIL import Image, UnidentifiedImageError

    # Validate the document before allocating model memory.
    if suffix == ".pdf":
        try:
            with pymupdf.open(file) as pdf:
                if pdf.needs_pass or len(pdf) == 0:
                    raise DocumentInputError("PDF 为空或需要密码")
        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
            raise DocumentInputError("PDF 文件无效") from error
    else:
        try:
            with Image.open(file) as picture:
                picture.verify()
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            raise DocumentInputError("图片文件无效") from error

    from document_agent.models import OXR, release
    ocr = None
    try:
        ocr = OXR(oxr_path)
        if suffix != ".pdf":
            return chunks(ocr.parse(file), file.name)
        docs = []
        with TemporaryDirectory() as temporary, pymupdf.open(file) as pdf:
            for page in pdf:
                image = Path(temporary) / f"{page.number}.png"
                page.get_pixmap(dpi=120).save(image)
                docs.extend(chunks(ocr.parse(image), f"{file.name}:p{page.number + 1}"))
        return docs
    finally:
        del ocr
        release()


def ask_document(file: Path, question: str, models: Path):
    file, models = Path(file), Path(models)
    if not question.strip() or len(question) > 4000:
        raise DocumentInputError("问题需要包含 1 至 4000 个字符")
    if not file.is_file():
        raise DocumentInputError("文件不存在")
    if file.suffix.lower() not in SUPPORTED:
        raise DocumentInputError("不支持的文件类型")
    if not 0 < file.stat().st_size <= MAX_FILE_BYTES:
        raise DocumentInputError("文件不能为空，且不能超过 20 MB")
    docs = extract_documents(file, models / "OXR-1.0")
    if not docs:
        raise DocumentInputError("文档未提取到文本")
    from document_agent.models import LFM, release
    model = None
    try:
        model = LFM(models / "LFM3-Omni-2B")
        return {"answer": build_chain(docs, model.answer).invoke(question),
                "chunks": len(docs), "source": str(file)}
    finally:
        del model
        release()
