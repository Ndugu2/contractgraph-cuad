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
        import fitz
        import numpy as np
        from pypdf import PdfReader

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "contract.pdf"
            source.write_bytes(content)
            reader = PdfReader(source)
            ocr_engine = None
            page_texts = []
            with fitz.open(source) as pdf:
                for page_number, page in enumerate(reader.pages):
                    page_text = (page.extract_text() or "").strip()
                    if not page_text:
                        if ocr_engine is None:
                            from rapidocr_onnxruntime import RapidOCR

                            ocr_engine = RapidOCR()
                        rendered = pdf[page_number].get_pixmap(
                            matrix=fitz.Matrix(2, 2),
                            colorspace=fitz.csRGB,
                            alpha=False,
                        )
                        image = np.frombuffer(
                            rendered.samples, dtype=np.uint8
                        ).reshape(rendered.height, rendered.width, rendered.n)
                        recognized, _ = ocr_engine(image)
                        if recognized:
                            page_text = "\n".join(
                                line[1] for line in recognized if line[1].strip()
                            )
                    if page_text:
                        page_texts.append(page_text)
            text = "\n\n".join(page_texts)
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
                "No readable text could be extracted from this PDF, even with "
                "OCR. It may be blank, low-resolution, or protected."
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
