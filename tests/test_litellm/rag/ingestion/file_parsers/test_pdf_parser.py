import pytest

from litellm.rag.ingestion.file_parsers.pdf_parser import extract_text_from_pdf


def _single_page_pdf(text: str) -> bytes:
    stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    )
    header = b"%PDF-1.4\n"
    bodies = tuple(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n" for i, obj in enumerate(objects, start=1))
    offsets = tuple(len(header) + sum(len(b) for b in bodies[:i]) for i in range(len(bodies)))
    xref_offset = len(header) + sum(len(b) for b in bodies)
    xref = (
        f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
        + b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
        + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return header + b"".join(bodies) + xref


def test_extract_text_from_pdf_reads_page_text_with_pypdf():
    pytest.importorskip("pypdf")

    assert extract_text_from_pdf(_single_page_pdf("Hello LiteLLM")) == "Hello LiteLLM"


def test_extract_text_from_pdf_returns_none_for_non_pdf_bytes():
    assert extract_text_from_pdf(b"not a pdf") is None
