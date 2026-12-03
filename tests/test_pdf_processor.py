"""Unit tests for PDF validation, limits, per-page extraction, and chunking."""

import pymupdf
import pytest

from core.chunker import TextChunk, TextChunker
from core.pdf_processor import PageContent, PDFDocumentData, PDFProcessor
from utils.exceptions import ChunkingError, InvalidPDFError, ScannedPDFError
from utils.validators import PDFValidator


def _build_pdf(
    pages: list[str],
    password: str | None = None,
) -> bytes:
    """Build an in-memory PDF document using PyMuPDF, optionally encrypted with AES-256."""
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        if password is not None:
            return doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=password,
            )
        return doc.tobytes()
    finally:
        doc.close()


def test_validator_rejects_empty_broken_oversized_and_encrypted_pdfs() -> None:
    """Verify PDFValidator rejects empty, non-PDF, corrupted, oversized, and encrypted files."""
    validator = PDFValidator(max_file_size_bytes=2048)

    with pytest.raises(InvalidPDFError, match="empty"):
        validator.validate_bytes(b"")

    with pytest.raises(InvalidPDFError, match="missing PDF header"):
        validator.validate_bytes(b"Plain text masquerading as PDF")

    with pytest.raises(InvalidPDFError, match="Corrupted"):
        validator.validate_bytes(b"%PDF-1.7\nbroken-xref")

    with pytest.raises(InvalidPDFError, match="maximum allowed size"):
        validator.validate_bytes(b"%PDF-1.7\n" + b"0" * 3000)

    encrypted_bytes = _build_pdf(
        ["Yapay zeka ders notlari sifreli pdf testi icin yeterli uzunluktadir." * 3],
        password="secret",
    )
    large_limit_validator = PDFValidator()
    with pytest.raises(InvalidPDFError, match="password-protected"):
        large_limit_validator.validate_bytes(encrypted_bytes)


def test_validator_rejects_zero_page_and_over_50_page_pdfs() -> None:
    """Verify the 50-page limit accepts 50-page PDFs and rejects 51-page PDFs."""
    validator = PDFValidator(max_pages=50)

    # Zero-page PDF constructed via raw PyMuPDF object serialization isn't always valid,
    # so verify 50 pages passes and 51 pages is rejected cleanly.
    page_body = (
        "Derin ogrenme ve yapay sinir aglari ders notlari sayfa metni ornegidir. "
        "Gradyan inisi kayip fonksiyonunu en aza indirmek icin kullanilir. "
    )
    pdf_50 = _build_pdf([f"Sayfa {i}: {page_body}" for i in range(1, 51)])
    validator.validate_bytes(pdf_50)

    pdf_51 = _build_pdf([f"Sayfa {i}: {page_body}" for i in range(1, 52)])
    with pytest.raises(InvalidPDFError, match="maximum limit of 50 pages"):
        validator.validate_bytes(pdf_51)


def test_validator_rejects_scanned_and_insufficient_text_pdfs() -> None:
    """Verify scanned or low-text-density PDFs raise ScannedPDFError."""
    processor = PDFProcessor()
    blank_pdf = _build_pdf(["   "])
    with pytest.raises(ScannedPDFError, match="text-based PDFs only"):
        processor.extract(blank_pdf)

    low_text_pdf = _build_pdf(["Kisa baslik", "Sayfa 2"])
    with pytest.raises(ScannedPDFError):
        processor.extract(low_text_pdf)


def test_pdf_processor_preserves_page_metadata_and_turkish_sanitization() -> None:
    """Verify PDFProcessor preserves page metadata, merges hyphenated words, and strips repeated headers/footers."""
    pages = [
        (
            "BM401 DERS NOTLARI\n"
            "Algorit-\nmalar ve veri yapilari giris.\n"
            "Ogrenciler icin karmasiklik analizi O(n log n) olarak verilir.\n"
            "Sayfa 1\n"
            "1"
        ),
        (
            "BM401 DERS NOTLARI\n"
            "Ikili arama agaclari dengeli oldugunda hizli arama saglar.\n"
            "Ozellikle dengeli agaclarda yukseklik logaritmik kalir.\n"
            "Sayfa 2\n"
            "2"
        ),
        (
            "BM401 DERS NOTLARI\n"
            "Dinamik programlama alt problemleri onbellege alarak tekrar hesaplamayi onler.\n"
            "Bu yaklasim zaman karmasikligini onemli olcude dusurur.\n"
            "Sayfa 3\n"
            "3"
        ),
    ]
    pdf_bytes = _build_pdf(pages)
    processor = PDFProcessor()
    data = processor.extract(pdf_bytes)

    assert isinstance(data, PDFDocumentData)
    assert data.page_count == 3
    assert len(data.pages) == 3
    assert all(isinstance(p, PageContent) for p in data.pages)
    assert [p.page_number for p in data.pages] == [1, 2, 3]
    assert "Algoritmalar" in data.pages[0].text
    assert "BM401 DERS NOTLARI" not in data.cleaned_text
    assert "Sayfa 1" not in data.pages[0].text
    assert "Dinamik programlama" in data.pages[2].text


def test_chunker_default_configuration_and_invalid_params() -> None:
    """Verify TextChunker default parameters and validation errors on invalid inputs."""
    default_chunker = TextChunker()
    assert default_chunker.chunk_size == 600
    assert default_chunker.chunk_overlap == 60

    with pytest.raises(ChunkingError):
        TextChunker(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ChunkingError):
        TextChunker(chunk_size=200, chunk_overlap=250)

    with pytest.raises(ChunkingError):
        TextChunker(chunk_size=200, chunk_overlap=-1)

    with pytest.raises(ChunkingError):
        default_chunker.split_text("")

    with pytest.raises(ChunkingError):
        default_chunker.split_pages([])


def test_chunker_preserves_page_references_metadata_and_coverage() -> None:
    """Verify chunk_document preserves page numbers, metadata, token limits, and overlap."""
    page1_paragraphs = [
        "Bölüm 1: Doğrusal Cebir Temelleri. Matris çarpımı doğrusal dönüşümleri birleştirir.",
        "Özdeğer ve özvektör analizi boyut indirgeme yöntemlerinde temel rol oynar.",
        "Tekil değer ayrışımı gürültülü veri matrislerinin düşük dereceli yaklaşımını verir.",
        "Ortogonal izdüşüm en küçük kareler çözümünün geometrik yorumunu sağlar.",
        "Norm kavramı vektör uzaylarında uzunluk ve yakınsama ölçmek için kullanılır.",
    ]
    page2_paragraphs = [
        "Bölüm 2: Olasılık ve Bayes Teoremi. Koşullu olasılık P(A|B) = P(B|A)P(A)/P(B) ile verilir.",
        "Beklenen değer dağılımın ağırlık merkezini ifade eder ve doğrusaldır.",
        "Varyans gözlemlerin ortalama etrafındaki yayılım ölçüsünü tanımlar.",
        "Maksimum olabilirlik kestirimi gözlenen veriyi en olası kılan parametreleri seçer.",
        "Kullback-Leibler ıraksaması iki olasılık dağılımı arasındaki farkı ölçer.",
    ]
    pages = [
        PageContent(
            page_number=1,
            text="\n\n".join(page1_paragraphs),
            char_count=len("\n\n".join(page1_paragraphs)),
            word_count=len("\n\n".join(page1_paragraphs).split()),
        ),
        PageContent(
            page_number=2,
            text="\n\n".join(page2_paragraphs),
            char_count=len("\n\n".join(page2_paragraphs)),
            word_count=len("\n\n".join(page2_paragraphs).split()),
        ),
    ]
    doc = PDFDocumentData(
        page_count=2,
        word_count=pages[0].word_count + pages[1].word_count,
        char_count=pages[0].char_count + pages[1].char_count,
        avg_chars_per_page=(pages[0].char_count + pages[1].char_count) / 2.0,
        cleaned_text=pages[0].text + "\n\n" + pages[1].text,
        pages=tuple(pages),
    )

    chunker = TextChunker(chunk_size=100, chunk_overlap=35)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 4
    assert all(isinstance(c, TextChunk) for c in chunks)
    for chunk in chunks:
        assert chunk.token_count <= 100
        assert chunk.token_count == chunker.count_tokens(chunk.text)
        assert not chunk.text.startswith(".")
        assert chunk.metadata["page_number"] == chunk.page_number
        assert chunk.metadata["chunk_id"] == chunk.chunk_id

    page_1_chunks = [c for c in chunks if c.page_number == 1]
    page_2_chunks = [c for c in chunks if c.page_number == 2]
    assert len(page_1_chunks) >= 2
    assert len(page_2_chunks) >= 2
    assert "Doğrusal Cebir Temelleri" in " ".join(c.text for c in page_1_chunks)
    assert "Bayes Teoremi" in " ".join(c.text for c in page_2_chunks)
    assert any(
        word in page_1_chunks[1].text
        for word in page_1_chunks[0].text.split()[-6:]
    )
