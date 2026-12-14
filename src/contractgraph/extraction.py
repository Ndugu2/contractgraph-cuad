from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()

    if suffix in {".txt", ".md"}:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Text files must use UTF-8 encoding") from exc
    elif suffix == ".pdf":
        from pypdf import PdfReader

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "contract.pdf"
            source.write_bytes(content)
            text = "\n".join(
                page_text
                for page in PdfReader(source).pages
                if (page_text := page.extract_text()) is not None
            )
    elif suffix in {".doc", ".docx"}:
        if suffix == ".doc":
            text = _extract_legacy_doc(content)
        else:
            from docx import Document

            with tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "contract.docx"
                source.write_bytes(content)
                text = "\n".join(
                    paragraph.text
                    for paragraph in Document(source).paragraphs
                    if paragraph.text.strip()
                )
    else:
        raise ValueError("Unsupported file type. Upload a .txt, .md, .pdf, .doc, or .docx file.")

    text = text.strip()
    if not text:
        if suffix == ".pdf":
            raise ValueError(
                "This PDF contains no selectable text. It may be scanned or "
                "image-only; run OCR to make it searchable, then upload it again."
            )
        raise ValueError("The selected file contains no readable text")
    return text


def _extract_legacy_doc(content: bytes) -> str:
    antiword = shutil.which("antiword")
    if antiword:
        with tempfile.NamedTemporaryFile(suffix=".doc") as source:
            source.write(content)
            source.flush()
            result = subprocess.run(
                [antiword, source.name],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "contract.doc"
            source.write_bytes(content)
            result = subprocess.run(
                [
                    soffice,
                    "--headless",
                    "--convert-to",
                    "txt:Text",
                    "--outdir",
                    directory,
                    str(source),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            output = source.with_suffix(".txt")
            if result.returncode == 0 and output.is_file():
                return output.read_text(encoding="utf-8", errors="replace")

    raise ValueError(
        "Legacy .doc extraction requires antiword or LibreOffice. "
        "For a simpler setup, save the document as .docx or PDF."
    )
