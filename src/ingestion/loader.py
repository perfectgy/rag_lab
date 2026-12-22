from pathlib import Path
from typing import Iterator

from pypdf import PdfReader

from src.configs.config import settings


def iter_raw_files() -> Iterator[Path]:
    raw_dir = Path(settings.DATA_RAW_DIR)
    for p in sorted(raw_dir.glob("*")):
        if p.suffix.lower() in {".txt", ".md", ".pdf"}:
            yield p


def load_text_file(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{
        "text": text,
        "source": path.name,
        "page": None,
    }]


def load_pdf_file(path: Path) -> list[dict]:
    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append({
                "text": text,
                "source": path.name,
                "page": i,
            })
    return docs


def load_all_documents() -> list[dict]:
    docs = []
    for path in iter_raw_files():
        print(f"[loader] reading {path.name}")
        if path.suffix.lower() == ".pdf":
            docs.extend(load_pdf_file(path))
        else:
            docs.extend(load_text_file(path))
    return docs