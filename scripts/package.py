"""Build a source archive from an explicit list of project files."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
name = "local-multimodal-document-agent-v0.1.0"
destination = root / "dist" / f"{name}.zip"
destination.parent.mkdir(exist_ok=True)
files = [root / item for item in (
    "README.md", "pyproject.toml", "requirements.lock.txt",
    "model-revisions.json", ".gitignore")]
for folder in ("src", "scripts", "tests", "examples"):
    files.extend(path for path in (root / folder).rglob("*")
                 if path.is_file() and "__pycache__" not in path.parts
                 and path.suffix != ".pyc")
staging = destination.with_suffix(".zip.tmp")
with ZipFile(staging, "w", ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, Path(name) / path.relative_to(root))
with ZipFile(staging) as archive:
    assert archive.testzip() is None
staging.replace(destination)
print(destination)
