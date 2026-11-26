from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root=Path(__file__).resolve().parents[1]
destination=root/"dist/omni-align-lab-v0.2.0.zip"
destination.parent.mkdir(exist_ok=True)
files=[root/name for name in ("README.md","pyproject.toml","requirements.lock.txt","model-revisions.json",".gitignore")]
for folder in ("src","scripts","tests","data","configs",".vscode","docs"):
    files.extend(path for path in (root/folder).rglob("*") if path.is_file()
                 and not path.is_symlink() and "__pycache__" not in path.parts
                 and not any(part.endswith(".egg-info") for part in path.parts))
staging=destination.with_suffix(".zip.tmp")
with ZipFile(staging,"w",ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path,Path("omni-align-lab")/path.relative_to(root))
with ZipFile(staging) as archive:
    if archive.testzip() is not None:
        raise RuntimeError("Archive verification failed")
staging.replace(destination)
print(destination)
