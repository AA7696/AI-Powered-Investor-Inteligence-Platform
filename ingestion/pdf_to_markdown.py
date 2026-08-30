"""Turn a PDF into markdown, and cache the result on disk."""

from pathlib import Path

import pymupdf4llm


def load_markdown(pdf_path, md_path, pages):
    """Convert the PDF to markdown, or read it back if we already did that."""
    md_file = Path(md_path)

    if md_file.exists():
        print("Loaded markdown from cache")
        return md_file.read_text(encoding="utf-8")

    markdown = pymupdf4llm.to_markdown(pdf_path, pages=pages)
    md_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.write_text(markdown, encoding="utf-8")
    print("Converted the PDF and saved the markdown")
    return markdown
