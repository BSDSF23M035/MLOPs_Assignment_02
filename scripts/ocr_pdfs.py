#!/usr/bin/env python3
"""Build page-tagged text sidecars for the policy PDFs.

Three UBL policy PDFs (Home, Motor, Personal Accident) are scans, so plain PDF
text extraction returns almost nothing. This script uses PyMuPDF to render the
scanned pages and RapidOCR to recognise them, then writes one
``data/text/<name>.txt`` file per PDF with ``--- page N ---`` markers.

The generated sidecars are committed to the repository, so the ingestion
service never needs OCR or its heavy dependencies at runtime. Re-run this
script only when the source PDFs change.

Local requirements (not runtime requirements):

    pip install pymupdf==1.24.14 rapidocr-onnxruntime==1.4.4 onnxruntime==1.19.2
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path


def extract_text_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(page.extract_text() or "") for page in reader.pages]


def ocr_pages(path: Path, dpi: int) -> list[str]:
    import pymupdf
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    document = pymupdf.open(path)
    pages: list[str] = []
    try:
        for index, page in enumerate(document):
            started = time.perf_counter()
            pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            result, _ = engine(pixmap.tobytes("png"))
            text = "\n".join(line[1] for line in result) if result else ""
            pages.append(text)
            print(
                f"  page {index + 1}/{len(document)}: {len(text):,} chars "
                f"in {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        document.close()
    return pages


def write_sidecar(path: Path, pages: list[str], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    body = []
    for number, text in enumerate(pages, start=1):
        body.append(f"--- page {number} ---")
        body.append((text or "").replace("\x00", " ").strip())
        body.append("")
    output.write_text("\n".join(body).strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/policies"))
    parser.add_argument("--output", type=Path, default=Path("data/text"))
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--force", action="store_true", help="overwrite existing sidecars")
    parser.add_argument(
        "--engine",
        choices=["auto", "text", "ocr"],
        default="auto",
        help="auto uses embedded text when every page has enough text, otherwise OCR",
    )
    args = parser.parse_args()

    pdfs = sorted(args.input.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDFs found in {args.input}")

    for pdf in pdfs:
        output = args.output / f"{pdf.stem}.txt"
        if output.exists() and not args.force:
            print(f"skip {pdf.name}: {output} exists (use --force to rebuild)")
            continue

        print(f"process {pdf.name}", flush=True)
        pages: list[str] | None = None
        if args.engine in {"auto", "text"}:
            pages = extract_text_pages(pdf)
            average = statistics.mean(len(page.strip()) for page in pages) if pages else 0
            print(f"  embedded text: {average:.0f} chars/page")
            if args.engine == "auto" and average < 80:
                print("  looks scanned; falling back to OCR", flush=True)
                pages = None
        if pages is None:
            pages = ocr_pages(pdf, args.dpi)

        write_sidecar(pdf, pages, output)
        total = sum(len(page) for page in pages)
        print(f"  wrote {output} ({total:,} chars, {len(pages)} pages)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        raise SystemExit(f"missing OCR dependency: {exc}; see the docstring") from exc
    except KeyboardInterrupt:
        sys.exit(130)
