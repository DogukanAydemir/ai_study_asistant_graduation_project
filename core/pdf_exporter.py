"""Turkish UTF-8 PDF exporter for short and detailed lecture summaries."""

import html
import io
from pathlib import Path
import re
import threading

import pymupdf

from core.summarizer import DetailedSummaryResult, ShortSummaryResult
from utils.exceptions import LectureSummarizerError

_PDF_RENDER_LOCK = threading.Lock()


class SummaryPDFExporter:
    """Exports generated short or detailed summaries to UTF-8 embedded PDF bytes."""

    _FONT_CANDIDATES: tuple[tuple[str, str], ...] = (
        ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf"),
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ),
    )

    _BOLD_PATTERN = re.compile(r"\*\*(.+?)\*\*")
    _CODE_PATTERN = re.compile(r"`([^`]+)`")
    _ORDERED_LIST_PATTERN = re.compile(r"^\d+\.\s+(.+)$")

    def __init__(self, font_path: Path | None = None, bold_font_path: Path | None = None) -> None:
        """Initialize the PDF exporter and locate a UTF-8 TrueType font."""
        self._font_path, self._bold_font_path = self._resolve_fonts(font_path, bold_font_path)
        self._font_entries: list[tuple[bytes, str]] = []
        if self._font_path is not None:
            self._font_entries.append((self._font_path.read_bytes(), self._font_path.name))
            if self._bold_font_path is not None and self._bold_font_path != self._font_path:
                self._font_entries.append((self._bold_font_path.read_bytes(), self._bold_font_path.name))

    @classmethod
    def _resolve_fonts(
        cls,
        font_path: Path | None,
        bold_font_path: Path | None,
    ) -> tuple[Path | None, Path | None]:
        """Locate regular and bold TrueType fonts supporting Turkish characters."""
        if font_path is not None and font_path.exists():
            resolved_bold = bold_font_path if (bold_font_path and bold_font_path.exists()) else font_path
            return font_path, resolved_bold

        for regular_str, bold_str in cls._FONT_CANDIDATES:
            reg = Path(regular_str)
            if reg.exists():
                bold = Path(bold_str) if Path(bold_str).exists() else reg
                return reg, bold
        return None, None

    @classmethod
    def _inline_markdown_to_html(cls, text: str) -> str:
        """Escape HTML and convert inline `code` and **bold** markers safely."""
        escaped = html.escape(text)
        escaped = cls._CODE_PATTERN.sub(r"<code>\1</code>", escaped)
        return cls._BOLD_PATTERN.sub(r"<strong>\1</strong>", escaped)

    @classmethod
    def _body_text_to_html(cls, text: str) -> str:
        """Convert plain or lightly Markdown-formatted summary text to clean HTML."""
        html_parts: list[str] = []
        list_tag: str | None = None
        heading_prefixes = (("### ", "h4"), ("## ", "h3"), ("# ", "h3"))

        def switch_list(target_tag: str | None) -> None:
            nonlocal list_tag
            if list_tag == target_tag:
                return
            if list_tag is not None:
                html_parts.append(f"</{list_tag}>")
            if target_tag is not None:
                html_parts.append(f"<{target_tag}>")
            list_tag = target_tag

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                switch_list(None)
                continue

            heading_match = next(
                ((tag, line[len(prefix) :]) for prefix, tag in heading_prefixes if line.startswith(prefix)),
                None,
            )
            if heading_match is not None:
                switch_list(None)
                tag, content = heading_match
                html_parts.append(f"<{tag}>{cls._inline_markdown_to_html(content)}</{tag}>")
                continue

            if line.startswith("- ") or line.startswith("* "):
                switch_list("ul")
                html_parts.append(f"<li>{cls._inline_markdown_to_html(line[2:])}</li>")
                continue

            ordered_match = cls._ORDERED_LIST_PATTERN.match(line)
            if ordered_match:
                switch_list("ol")
                html_parts.append(f"<li>{cls._inline_markdown_to_html(ordered_match.group(1))}</li>")
                continue

            switch_list(None)
            html_parts.append(f"<p>{cls._inline_markdown_to_html(line)}</p>")

        switch_list(None)
        return "\n".join(html_parts)

    def _build_css_and_archive(self) -> tuple[str, pymupdf.Archive | None]:
        """Build CSS font-face rules and an Archive embedding the UTF-8 TrueType font."""
        if self._font_path is not None and self._font_entries:
            archive = pymupdf.Archive(self._font_entries)
            reg_name = self._font_path.name
            bold_name = self._bold_font_path.name if self._bold_font_path else reg_name
            css = f"""
                @font-face {{
                    font-family: "TurkishSans";
                    src: url("{reg_name}");
                    font-weight: normal;
                }}
                @font-face {{
                    font-family: "TurkishSans";
                    src: url("{bold_name}");
                    font-weight: bold;
                }}
                body {{ font-family: "TurkishSans", sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1f2937; }}
                h1 {{ font-size: 17pt; color: #0f172a; margin-bottom: 4pt; }}
                .meta {{ font-size: 9pt; color: #475569; margin-bottom: 14pt; border-bottom: 1px solid #cbd5e1; padding-bottom: 6pt; }}
                h2 {{ font-size: 13pt; color: #1e3a8a; margin-top: 14pt; margin-bottom: 6pt; }}
                h3 {{ font-size: 11.5pt; color: #1e40af; margin-top: 10pt; margin-bottom: 4pt; }}
                h4 {{ font-size: 10.5pt; color: #334155; margin-top: 8pt; margin-bottom: 3pt; }}
                p {{ margin-top: 0; margin-bottom: 7pt; }}
                ul, ol {{ margin-top: 2pt; margin-bottom: 8pt; padding-left: 16pt; }}
                li {{ margin-bottom: 3pt; }}
                code {{ font-family: monospace; background: #f1f5f9; padding: 1pt 3pt; border-radius: 2pt; font-size: 9.5pt; }}
            """
            return css, archive

        css = """
            body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1f2937; }
            h1 { font-size: 17pt; color: #0f172a; margin-bottom: 4pt; }
            .meta { font-size: 9pt; color: #475569; margin-bottom: 14pt; }
            h2 { font-size: 13pt; color: #1e3a8a; margin-top: 14pt; margin-bottom: 6pt; }
            h3 { font-size: 11.5pt; color: #1e40af; margin-top: 10pt; margin-bottom: 4pt; }
            ul, ol { margin-top: 2pt; margin-bottom: 8pt; padding-left: 16pt; }
            code { font-family: monospace; background: #f1f5f9; padding: 1pt 3pt; font-size: 9.5pt; }
        """
        return css, None

    def _render_html_to_pdf_bytes(self, body_html: str) -> bytes:
        """Paginate HTML content into a compact A4 PDF byte buffer using PyMuPDF Story."""
        css, archive = self._build_css_and_archive()
        full_html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body_html}</body></html>"

        buffer = io.BytesIO()
        try:
            with _PDF_RENDER_LOCK:
                story = pymupdf.Story(html=full_html, archive=archive)
                writer = pymupdf.DocumentWriter(buffer)
                mediabox = pymupdf.paper_rect("a4")
                where = mediabox + (48, 48, -48, -48)

                more = True
                page_guard = 0
                try:
                    while more and page_guard < 200:
                        device = writer.begin_page(mediabox)
                        more, _ = story.place(where)
                        story.draw(device, None)
                        writer.end_page()
                        page_guard += 1
                finally:
                    writer.close()

                raw_bytes = buffer.getvalue()
                with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
                    pdf_doc.subset_fonts()
                    return pdf_doc.tobytes(garbage=4, deflate=True)
        except Exception as exc:
            raise LectureSummarizerError(f"PDF dışa aktarma hatası: {exc}") from exc

    _LABELS: dict[str, dict[str, str]] = {
        "tr": {
            "source_doc": "Kaynak Belge",
            "page_count": "Sayfa Sayısı",
            "latency": "Üretim Süresi",
            "unit": "sn",
            "short_title": "Kısa Ders Özeti",
            "overview": "Genel Bakış",
            "short_points": "Öne Çıkan Noktalar",
            "detailed_title": "Detaylı Ders Özeti",
            "detailed_body": "Kapsamlı Akademik Özet",
            "detailed_points": "Temel Çıkarımlar",
            "detailed_defs": "Temel Kavramlar ve Tanımlar",
        },
        "en": {
            "source_doc": "Source Document",
            "page_count": "Page Count",
            "latency": "Generation Time",
            "unit": "sec",
            "short_title": "Quick Lecture Summary",
            "overview": "Overview",
            "short_points": "Key Points",
            "detailed_title": "Detailed Study Notes",
            "detailed_body": "Comprehensive Academic Summary",
            "detailed_points": "Essential Takeaways",
            "detailed_defs": "Key Concepts & Definitions",
        },
    }

    @classmethod
    def _labels_for(cls, language: str = "tr") -> dict[str, str]:
        return cls._LABELS["en"] if (language or "tr").strip().lower() == "en" else cls._LABELS["tr"]

    @classmethod
    def _build_meta_html(
        cls,
        source_filename: str,
        page_count: int | None,
        latency_s: float,
        language: str = "tr",
    ) -> str:
        """Format the document metadata subtitle line."""
        labels = cls._labels_for(language)
        parts = [f"{labels['source_doc']}: {html.escape(source_filename)}"]
        if page_count is not None:
            parts.append(f"{labels['page_count']}: {page_count}")
        parts.append(f"{labels['latency']}: {latency_s:.2f} {labels['unit']}")
        return f"<div class='meta'>{' | '.join(parts)}</div>"

    @classmethod
    def _build_bullet_section(cls, heading: str, items_html: list[str]) -> str:
        """Render a headed unordered list section when items are present."""
        if not items_html:
            return ""
        joined = "".join(f"<li>{item}</li>" for item in items_html)
        return f"<h2>{html.escape(heading)}</h2><ul>{joined}</ul>"

    def export_short_summary(
        self,
        summary: ShortSummaryResult,
        source_filename: str,
        page_count: int | None = None,
        language: str = "tr",
    ) -> bytes:
        """Export a ``ShortSummaryResult`` to UTF-8 PDF bytes."""
        labels = self._labels_for(language)
        points_section = self._build_bullet_section(
            labels["short_points"],
            [self._inline_markdown_to_html(pt) for pt in summary.key_points],
        )
        body_html = (
            f"<h1>{html.escape(labels['short_title'])}</h1>"
            f"{self._build_meta_html(source_filename, page_count, summary.latency_s, language=language)}"
            f"<h2>{html.escape(labels['overview'])}</h2>"
            f"{self._body_text_to_html(summary.summary)}"
            f"{points_section}"
        )
        return self._render_html_to_pdf_bytes(body_html)

    def export_detailed_summary(
        self,
        summary: DetailedSummaryResult,
        source_filename: str,
        page_count: int | None = None,
        language: str = "tr",
    ) -> bytes:
        """Export a ``DetailedSummaryResult`` to UTF-8 PDF bytes."""
        labels = self._labels_for(language)
        points_section = self._build_bullet_section(
            labels["detailed_points"],
            [self._inline_markdown_to_html(pt) for pt in summary.key_points],
        )
        defs_section = self._build_bullet_section(
            labels["detailed_defs"],
            [
                f"<strong>{html.escape(term)}:</strong> {self._inline_markdown_to_html(defn)}"
                for term, defn in summary.key_definitions.items()
            ],
        )
        body_html = (
            f"<h1>{html.escape(labels['detailed_title'])}</h1>"
            f"{self._build_meta_html(source_filename, page_count, summary.latency_s, language=language)}"
            f"<h2>{html.escape(labels['detailed_body'])}</h2>"
            f"{self._body_text_to_html(summary.summary)}"
            f"{points_section}"
            f"{defs_section}"
        )
        return self._render_html_to_pdf_bytes(body_html)
