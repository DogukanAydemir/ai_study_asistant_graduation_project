"""AI Study Assistant — Streamlit entrypoint integrated with core backend services."""

import hashlib
import html
from pathlib import Path
import time
from typing import Any, Callable, Iterator

from dotenv import load_dotenv
import streamlit as st
import streamlit.components.v1 as components

from core.llm import GeminiProvider
from core.metrics import PDFIndexPipeline
from core.pdf_exporter import SummaryPDFExporter
from core.question_answering import QAAnswer, RAGQuestionAnswerer
from core.quiz_generator import QuizEvaluationResult, QuizGenerator, QuizResult
from core.session_manager import DocumentSessionState, SessionManager
from core.summarizer import DetailedSummaryResult, LectureSummarizer, ShortSummaryResult
from ui_config import SETTINGS, get_text
from ui_styles import inject_custom_css
from utils.exceptions import LectureSummarizerError, SummarizationAPIError

_BUSY_KEY = "is_busy"
_PENDING_KEY = "pending_action"
_THEME_KEY = "theme_mode"
_LANG_KEY = "ui_language"
_MODEL_KEY = "selected_model"
_UPLOAD_ERR_KEY = "upload_error"
_UPLOADER_ID_KEY = "uploader_key_id"
_QUIZ_GEN_ID_KEY = "quiz_generation_id"
_QUIZ_EVAL_KEY = "active_quiz_evaluation"
_STREAM_TARGET_KEY = "stream_target"
_ACTION_ERR_KEY = "action_error"
_EXPORT_CACHE_KEY = "summary_export_cache"
_CONFIRM_ACTION_KEY = "confirm_destructive_action"
_PENDING_TOAST_KEY = "pending_toast"
_QUIZ_DIFF_CLASSES: tuple[str, ...] = (
    "asa-diff-easy",
    "asa-diff-medium",
    "asa-diff-medium",
    "asa-diff-easy",
    "asa-diff-hard",
)


def _sync_language_state() -> str:
    """Keep active UI language and language selectbox synchronized as a single source of truth."""
    supported = tuple(SETTINGS["supported_languages"])
    default_lang = str(SETTINGS["default_language"])
    selected_widget = st.session_state.get("select_language")
    if selected_widget in supported:
        lang = str(selected_widget)
    else:
        raw_lang = st.session_state.get(_LANG_KEY, default_lang)
        lang = str(raw_lang) if raw_lang in supported else default_lang
    st.session_state[_LANG_KEY] = lang
    if st.session_state.get("select_language") != lang:
        st.session_state["select_language"] = lang
    return lang


def _get_active_language() -> str:
    """Return the active UI language code from session state."""
    return str(st.session_state.get(_LANG_KEY, SETTINGS["default_language"]))


def _t(key: str) -> Any:
    """Look up a localized UI string for the active language."""
    return get_text(key, _get_active_language())


def _sync_gemini_model_state() -> str:
    """Synchronize the selected Gemini model in session state with allowed options."""
    allowed_models: tuple[str, ...] = SETTINGS["gemini_models"]
    model = st.session_state.get(_MODEL_KEY)
    selected_widget = st.session_state.get("select_model")
    if model in allowed_models and selected_widget in allowed_models and model != selected_widget:
        model = selected_widget
        st.session_state[_MODEL_KEY] = model
    if model not in allowed_models:
        env_model = ""
        try:
            env_model = GeminiProvider().model_info().model_name.strip()
        except LectureSummarizerError:
            pass
        model = env_model if env_model in allowed_models else allowed_models[0]
        st.session_state[_MODEL_KEY] = model
    if st.session_state.get("select_model") not in allowed_models:
        st.session_state.pop("select_model", None)
    return str(model)


def _create_gemini_provider() -> GeminiProvider:
    """Instantiate GeminiProvider using the active model from session state."""
    return GeminiProvider(model=_sync_gemini_model_state())


def _on_model_change() -> None:
    """Sync the selected model when the header model selectbox changes."""
    chosen = st.session_state.get("select_model")
    if chosen in SETTINGS["gemini_models"]:
        st.session_state[_MODEL_KEY] = chosen


def _on_language_change() -> None:
    """Sync the active UI language when the header language selectbox changes."""
    chosen = st.session_state.get("select_language")
    if chosen in SETTINGS["supported_languages"]:
        st.session_state[_LANG_KEY] = chosen


def _localize_upload_error(message: str, language: str) -> str:
    """Translate PDF validation error messages into Turkish when Turkish mode is active."""
    if (language or "tr").strip().lower() != "tr":
        return message
    lowered = message.lower()
    if "missing pdf header signature" in lowered:
        return "Geçersiz dosya biçimi: PDF başlık imzası (%PDF-) bulunamadı."
    if "uploaded file is empty" in lowered:
        return "Yüklenen dosya boş. Lütfen geçerli bir PDF dosyası yükleyin."
    if "exceeds the maximum allowed size" in lowered:
        return "Yüklenen PDF izin verilen azami dosya boyutunu (25 MB) aşıyor."
    if "password-protected" in lowered:
        return "Yüklenen PDF şifre korumalı olduğu için okunamıyor."
    if "contains no pages" in lowered:
        return "Yüklenen PDF dosyasında hiç sayfa bulunamadı."
    if "exceeding the maximum limit" in lowered:
        return f"Yüklenen PDF izin verilen azami sayfa sınırını ({SETTINGS['max_pdf_pages']}) aşıyor."
    if "scanned or image-only pdf" in lowered or "detected low text density" in lowered:
        return "Düşük metin yoğunluğu algılandı. Taranmış veya yalnızca görsel içeren PDF'ler desteklenmiyor; lütfen metin tabanlı bir PDF yükleyin."
    if "corrupted or unreadable pdf structure" in lowered:
        return "Bozuk veya okunamayan PDF yapısı. Lütfen farklı bir PDF dosyası deneyin."
    return message


def _format_action_error(exc: Exception, language: str) -> str:
    """Map API exceptions to localized user-friendly error messages."""
    if not isinstance(exc, SummarizationAPIError):
        return str(exc)
    lowered = str(exc).lower()
    if any(tok in lowered for tok in ("503", "unavailable", "overloaded", "high demand", "500")):
        return str(get_text("err_api_unavailable", language))
    if any(tok in lowered for tok in ("429", "quota", "rate limit", "resource_exhausted")):
        return str(get_text("err_api_quota", language))
    if any(tok in lowered for tok in ("401", "403", "authentication", "api key")):
        return str(get_text("err_api_auth", language))
    if any(tok in lowered for tok in ("timeout", "timed out", "connection")):
        return str(get_text("err_api_timeout", language))
    return str(get_text("err_api_generic", language))


def _compute_file_hash(file_bytes: bytes) -> str:
    """Compute the SHA-256 hex digest of raw PDF bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


@st.cache_resource(show_spinner=False)
def _get_pdf_exporter() -> SummaryPDFExporter:
    """Return a cached SummaryPDFExporter instance."""
    return SummaryPDFExporter()


def _get_cached_export_pdf(
    doc_state: DocumentSessionState,
    dl_key: str,
    result: ShortSummaryResult | DetailedSummaryResult,
    export_fn: Callable[..., bytes],
) -> bytes:
    """Return cached exported PDF bytes for a summary result and language."""
    lang = _get_active_language()
    cache: dict[tuple[str, str, int, str], bytes] = st.session_state.setdefault(_EXPORT_CACHE_KEY, {})
    cache_key = (doc_state.file_hash, dl_key, id(result), lang)
    if cache_key not in cache:
        page_count = doc_state.pdf_data.page_count if doc_state.pdf_data is not None else None
        cache[cache_key] = export_fn(result, doc_state.filename, page_count, language=lang)
    return cache[cache_key]


def _clear_document_ui_caches() -> None:
    """Clear transient UI caches tied to the active document."""
    st.session_state.pop(_QUIZ_EVAL_KEY, None)
    st.session_state.pop(_STREAM_TARGET_KEY, None)
    st.session_state.pop(_EXPORT_CACHE_KEY, None)
    st.session_state.pop(_CONFIRM_ACTION_KEY, None)
    st.session_state[_ACTION_ERR_KEY] = ""


def _reset_workspace_state(session_manager: SessionManager) -> None:
    """Reset the active document session, UI caches, and file uploader state."""
    session_manager.cleanup()
    _clear_document_ui_caches()
    st.session_state[_UPLOAD_ERR_KEY] = ""
    st.session_state[_UPLOADER_ID_KEY] = st.session_state.get(_UPLOADER_ID_KEY, 0) + 1


def _word_stream(text: str) -> Iterator[str]:
    """Yield words with a small delay for Streamlit write_stream rendering."""
    delay = float(SETTINGS.get("stream_delay_s", 0.012))
    words = text.split(" ")
    for idx, word in enumerate(words):
        yield word + (" " if idx < len(words) - 1 else "")
        if delay > 0:
            time.sleep(delay)


def _queue_action(action_name: str, payload: Any = None) -> None:
    """Queue an action, lock the UI with busy state, and trigger a rerun."""
    st.session_state[_ACTION_ERR_KEY] = ""
    action_lang = _get_active_language()
    st.session_state[_PENDING_KEY] = (action_name, payload, action_lang)
    st.session_state[_BUSY_KEY] = True
    st.rerun()


def _run_pdf_ingestion(
    file_bytes: bytes,
    file_hash: str,
    session_manager: SessionManager,
) -> None:
    """Extract, chunk, and index a PDF document and store results in session state."""
    steps = _t("processing_steps")
    with st.status(_t("processing_status_title"), expanded=True) as status:
        pipeline = PDFIndexPipeline()
        bundle = pipeline.process_and_index(
            file_bytes=file_bytes,
            file_hash=file_hash,
            on_step=lambda idx: st.write(steps[idx]),
        )
        status.update(label=_t("toast_pdf_ready"), state="complete", expanded=False)

    doc_state = session_manager.get_active_document()
    if doc_state is not None:
        doc_state.pdf_data = bundle.pdf_data
        doc_state.chunks = list(bundle.chunks)
        doc_state.search_index = bundle.search_index
        doc_state.metrics = {
            "extraction_time_s": bundle.metrics.validation_and_extraction_s,
            "chunking_time_s": bundle.metrics.chunking_s,
            "index_build_time_s": bundle.metrics.indexing_s,
            "total_processing_time_s": bundle.metrics.total_pdf_processing_s,
        }
        session_manager.set_cached_entry(
            file_hash,
            {
                "pdf_data": bundle.pdf_data,
                "chunks": list(bundle.chunks),
                "search_index": bundle.search_index,
                "metrics": dict(doc_state.metrics),
            },
        )
    st.toast(_t("toast_pdf_ready"))


def _dispatch_action(
    action_name: str,
    payload: Any,
    action_lang: str,
    session_manager: SessionManager,
) -> None:
    """Execute a queued action against the appropriate backend service."""
    doc_state = session_manager.get_active_document()
    if action_name == "ingest_pdf":
        file_bytes, file_hash, filename = payload
        _clear_document_ui_caches()
        session_manager.switch_document(file_hash=file_hash, filename=filename)
        _run_pdf_ingestion(file_bytes, file_hash, session_manager)
        st.session_state[_UPLOAD_ERR_KEY] = ""
        return

    if doc_state is None or doc_state.pdf_data is None:
        return

    if action_name == "short_summary":
        doc_state.short_summary = LectureSummarizer(provider=_create_gemini_provider()).generate_short_summary(
            doc_state.chunks or doc_state.pdf_data, language=action_lang
        )
        st.session_state[_STREAM_TARGET_KEY] = "short"
        st.toast(_t("toast_short_ready"))
    elif action_name == "detailed_summary":
        doc_state.detailed_summary = LectureSummarizer(provider=_create_gemini_provider()).generate_detailed_summary(
            doc_state.chunks or doc_state.pdf_data, language=action_lang
        )
        st.session_state[_STREAM_TARGET_KEY] = "detailed"
        st.toast(_t("toast_detailed_ready"))
    elif action_name == "ask_pdf" and doc_state.search_index is not None:
        qa: QAAnswer = RAGQuestionAnswerer(
            search_index=doc_state.search_index, provider=_create_gemini_provider()
        ).answer_question(question=str(payload), document_hash=doc_state.file_hash, language=action_lang)
        doc_state.qa_history.append(
            {
                "question": qa.question,
                "answer": qa.answer,
                "has_sufficient_context": qa.has_sufficient_context,
                "page_numbers": qa.page_numbers,
                "language": qa.language,
                "citations": [
                    {"page_number": c.page_number, "score": c.score, "excerpt": c.excerpt}
                    for c in qa.citations
                ],
            }
        )
        st.session_state[_STREAM_TARGET_KEY] = f"qa_{len(doc_state.qa_history) - 1}"
        st.toast(_t("toast_qa_ready"))
    elif action_name == "generate_quiz":
        doc_state.quiz = QuizGenerator(provider=_create_gemini_provider()).generate_quiz(
            doc_state.chunks or doc_state.pdf_data, language=action_lang
        )
        doc_state.quiz_answers.clear()
        st.session_state[_QUIZ_GEN_ID_KEY] = st.session_state.get(_QUIZ_GEN_ID_KEY, 0) + 1
        st.session_state.pop(_QUIZ_EVAL_KEY, None)
        st.toast(_t("toast_quiz_ready"))


def _execute_pending_action(session_manager: SessionManager) -> None:
    """Run the queued action while the UI is locked, then clear the busy state."""
    pending = st.session_state.get(_PENDING_KEY)
    if pending is None:
        return

    if len(pending) == 3:
        action_name, payload, action_lang = pending
    else:
        action_name, payload = pending
        action_lang = _get_active_language()
    try:
        _dispatch_action(action_name, payload, action_lang, session_manager)
    except LectureSummarizerError as exc:
        if action_name == "ingest_pdf":
            _reset_workspace_state(session_manager)
            st.session_state[_UPLOAD_ERR_KEY] = _localize_upload_error(str(exc), action_lang)
        else:
            st.session_state[_ACTION_ERR_KEY] = _format_action_error(exc, action_lang)
    except Exception as exc:
        if action_name == "ingest_pdf":
            _reset_workspace_state(session_manager)
            st.session_state[_UPLOAD_ERR_KEY] = _localize_upload_error(str(exc), action_lang)
        else:
            st.session_state[_ACTION_ERR_KEY] = _format_action_error(
                SummarizationAPIError(str(exc)), action_lang
            )
    finally:
        st.session_state[_BUSY_KEY] = False
        st.session_state[_PENDING_KEY] = None

    st.rerun()


def _render_header(provider_ready: bool, provider_name: str, is_busy: bool) -> None:
    """Render the top header with brand title, provider status, and controls."""
    if is_busy:
        dot_cls = "asa-dot-warn"
        status_text = _t("status_busy_fmt").format(provider=provider_name)
    elif provider_ready:
        dot_cls = "asa-dot-ok"
        status_text = _t("status_ready_fmt").format(provider=provider_name)
    else:
        dot_cls = "asa-dot-err"
        status_text = _t("status_offline_fmt").format(provider=provider_name)

    col_head, col_model, col_lang, col_theme = st.columns(
        [4.1, 2.35, 1.65, 1.2], vertical_alignment="center"
    )
    with col_head:
        st.markdown(
            f'<header class="asa-header"><div class="asa-header-left">'
            f'<div class="asa-logo">{html.escape(_t("brand_logo_glyph"))}</div>'
            f'<div><p class="asa-brand-title">{html.escape(_t("brand_title"))}</p>'
            f'<p class="asa-brand-sub">{html.escape(_t("brand_subtitle"))}</p></div></div>'
            f'<span class="asa-status-pill"><span class="asa-dot {dot_cls}"></span>'
            f'{html.escape(status_text)}</span></header>',
            unsafe_allow_html=True,
        )
    allowed_models: tuple[str, ...] = SETTINGS["gemini_models"]
    current_model = _sync_gemini_model_state()
    with col_model:
        st.selectbox(
            _t("model_label"),
            options=allowed_models,
            index=allowed_models.index(current_model),
            label_visibility="collapsed",
            disabled=is_busy,
            key="select_model",
            on_change=_on_model_change,
        )
    with col_lang:
        current_lang = _sync_language_state()
        lang_options = tuple(SETTINGS["supported_languages"])
        lang_labels = _t("lang_options")
        st.selectbox(
            _t("lang_label"),
            options=lang_options,
            index=lang_options.index(current_lang),
            format_func=lambda code: lang_labels.get(code, code.upper()),
            label_visibility="collapsed",
            disabled=is_busy,
            key="select_language",
            on_change=_on_language_change,
        )
    with col_theme:
        theme = st.session_state.get(_THEME_KEY, SETTINGS["default_theme"])
        btn_label = _t("theme_to_light") if theme == "dark" else _t("theme_to_dark")
        if st.button(btn_label, use_container_width=True, disabled=is_busy, key="btn_theme"):
            st.session_state[_THEME_KEY] = "light" if theme == "dark" else "dark"
            st.rerun()
    st.markdown('<hr class="asa-header-divider"/>', unsafe_allow_html=True)


def _render_hero(is_compact: bool) -> None:
    """Render the hero banner in full or compact mode."""
    cls = "asa-hero asa-hero-compact" if is_compact else "asa-hero"
    sub_html = "" if is_compact else f'<p class="asa-hero-sub">{html.escape(_t("hero_subtitle"))}</p>'
    st.markdown(
        f'<section class="{cls}"><h1 class="asa-hero-title">{html.escape(_t("hero_title"))}</h1>'
        f"{sub_html}</section>",
        unsafe_allow_html=True,
    )


def _render_section_heading(title: str, desc: str, anchor_id: str = "") -> None:
    """Render a consistent section heading and subtitle."""
    id_attr = f' id="{html.escape(anchor_id)}"' if anchor_id else ""
    st.markdown(
        f'<div class="asa-section-head"><div{id_attr} role="heading" aria-level="2" class="asa-section-title">{html.escape(title)}</div>'
        f'<p class="asa-section-desc">{html.escape(desc)}</p></div>',
        unsafe_allow_html=True,
    )


def _render_upload_section(session_manager: SessionManager, is_busy: bool) -> None:
    """Render the PDF upload dropzone, active document card, or error state."""
    upload_err = st.session_state.get(_UPLOAD_ERR_KEY, "")
    active = session_manager.get_active_document()

    if upload_err:
        st.markdown(
            f'<div class="asa-error-card"><p class="asa-error-title">{html.escape(_t("error_title"))}</p>'
            f'<p class="asa-hero-sub">{html.escape(upload_err)}</p></div>',
            unsafe_allow_html=True,
        )
        if st.button(_t("retry_upload_btn"), type="primary", disabled=is_busy, key="btn_retry_pdf"):
            st.session_state[_UPLOAD_ERR_KEY] = ""
            st.session_state[_UPLOADER_ID_KEY] = st.session_state.get(_UPLOADER_ID_KEY, 0) + 1
            st.rerun()
        return

    if active is not None and active.pdf_data is not None:
        c_info, c_btn = st.columns([4.6, 1.4], vertical_alignment="center")
        with c_info:
            st.markdown(
                f'<div class="asa-ready-card"><div><strong>{html.escape(_t("upload_icon"))} '
                f'{html.escape(active.filename)}</strong><div class="asa-brand-sub">'
                f'{html.escape(_t("ready_sub"))}</div></div>'
                f'<span class="asa-pill-success">{html.escape(_t("ready_badge"))}</span></div>',
                unsafe_allow_html=True,
            )
        with c_btn:
            if st.button(_t("replace_pdf_btn"), use_container_width=True, disabled=is_busy, key="btn_replace"):
                st.session_state[_CONFIRM_ACTION_KEY] = "replace_pdf"
                st.rerun()
        if st.session_state.get(_CONFIRM_ACTION_KEY) == "replace_pdf":
            st.warning(_t("confirm_replace_msg"))
            c_yes, c_no, _ = st.columns([1.2, 1.2, 3.6])
            with c_yes:
                if st.button(_t("confirm_yes_btn"), type="primary", use_container_width=True, disabled=is_busy, key="btn_confirm_replace"):
                    _reset_workspace_state(session_manager)
                    st.session_state[_PENDING_TOAST_KEY] = _t("toast_pdf_replaced")
                    st.rerun()
            with c_no:
                if st.button(_t("confirm_cancel_btn"), use_container_width=True, disabled=is_busy, key="btn_cancel_replace"):
                    st.session_state.pop(_CONFIRM_ACTION_KEY, None)
                    st.rerun()
        return

    upload_hint = _t("upload_hint").format(max_pages=SETTINGS["max_pdf_pages"])
    uploader_key = f"pdf_uploader_{st.session_state.get(_UPLOADER_ID_KEY, 0)}"
    with st.container(border=True, key="asa_card_upload"):
        st.markdown(
            f'<div class="asa-upload-header"><span class="asa-float-icon">{html.escape(_t("upload_icon"))}</span>'
            f'<div><p class="asa-upload-title">{html.escape(_t("upload_title"))}</p>'
            f'<p class="asa-upload-hint">{html.escape(upload_hint)}</p></div></div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            _t("upload_label"), type=["pdf"], label_visibility="collapsed", disabled=is_busy, key=uploader_key
        )
    if uploaded is not None and not is_busy:
        file_bytes = uploaded.getvalue()
        file_hash = _compute_file_hash(file_bytes)
        cached = session_manager.get_cached_entry(file_hash)
        if cached is not None:
            _clear_document_ui_caches()
            st.session_state[_UPLOAD_ERR_KEY] = ""
            doc_state = session_manager.switch_document(file_hash=file_hash, filename=uploaded.name)
            doc_state.pdf_data = cached["pdf_data"]
            doc_state.chunks = list(cached["chunks"])
            doc_state.search_index = cached["search_index"]
            doc_state.metrics = dict(cached["metrics"])
            st.rerun()
        else:
            _queue_action("ingest_pdf", (file_bytes, file_hash, uploaded.name))


def _render_overview(doc_state: DocumentSessionState) -> None:
    """Render document page, word, chunk, and processing time metric cards."""
    if doc_state.pdf_data is None:
        return
    _render_section_heading(_t("overview_title"), _t("overview_desc"), anchor_id="section-overview")
    proc_s = doc_state.metrics.get("total_processing_time_s", 0.0)
    items = [
        (_t("metric_pages"), f"{doc_state.pdf_data.page_count}"),
        (_t("metric_words"), f"{doc_state.pdf_data.word_count:,}"),
        (_t("metric_chunks"), f"{len(doc_state.chunks)}"),
        (_t("metric_processing"), f"{proc_s:.1f} {_t('metric_time_unit')}"),
    ]
    cards = "".join(
        f'<div class="asa-metric-card"><span class="asa-metric-label">{html.escape(lbl)}</span>'
        f'<span class="asa-metric-value">{html.escape(val)}</span></div>'
        for lbl, val in items
    )
    st.markdown(f'<div class="asa-metric-grid">{cards}</div>', unsafe_allow_html=True)


def _render_export_button(
    doc_state: DocumentSessionState | None,
    result: ShortSummaryResult | DetailedSummaryResult,
    dl_label: str,
    dl_suffix: str,
    dl_key: str,
    export_fn: Callable[..., bytes],
    is_busy: bool,
) -> None:
    """Render a PDF download button for a generated summary."""
    if doc_state is None or doc_state.pdf_data is None:
        return
    try:
        pdf_bytes = _get_cached_export_pdf(doc_state, dl_key, result, export_fn)
    except Exception:
        st.error(_t("export_error_msg"))
        return
    stem = Path(doc_state.filename).stem or "lecture"
    st.download_button(
        label=dl_label,
        data=pdf_bytes,
        file_name=f"{stem}_{dl_suffix}.pdf",
        mime="application/pdf",
        use_container_width=True,
        disabled=is_busy,
        key=dl_key,
        on_click="ignore",
    )


def _render_summary_card(
    *,
    doc_state: DocumentSessionState | None,
    can_run: bool,
    is_busy: bool,
    pending_name: str,
    title: str,
    desc: str,
    btn_label: str,
    btn_key: str,
    empty_text: str,
    lock_reason: str,
    result: ShortSummaryResult | DetailedSummaryResult | None,
    stream_tag: str,
    points_heading: str,
    dl_label: str,
    dl_suffix: str,
    dl_key: str,
    export_fn: Callable[..., bytes],
    anchor_id: str = "",
) -> None:
    pending = st.session_state.get(_PENDING_KEY)
    is_this_loading = is_busy and pending is not None and pending[0] == pending_name

    with st.container(border=True, key=f"asa_card_{pending_name}"):
        id_attr = f' id="{html.escape(anchor_id)}"' if anchor_id else ""
        st.markdown(
            f'<div{id_attr} role="heading" aria-level="3" class="asa-card-title">{html.escape(title)}</div>',
            unsafe_allow_html=True,
        )
        st.caption(desc)
        if st.button(btn_label, type="primary", use_container_width=True, disabled=not can_run, key=btn_key):
            _queue_action(pending_name)

        if not can_run and not is_busy:
            st.caption(lock_reason)

        if is_this_loading:
            st.markdown('<div class="asa-shimmer"></div>', unsafe_allow_html=True)
            return
        if result is None:
            st.markdown(f'<div class="asa-empty-box">{html.escape(empty_text)}</div>', unsafe_allow_html=True)
            return

        marker_cls = "asa-quick-marker" if isinstance(result, ShortSummaryResult) else "asa-detailed-marker"
        with st.container():
            st.markdown(f'<span class="{marker_cls}"></span>', unsafe_allow_html=True)
            if st.session_state.get(_STREAM_TARGET_KEY) == stream_tag:
                st.write_stream(_word_stream(result.summary))
                st.session_state[_STREAM_TARGET_KEY] = None
            else:
                st.markdown(result.summary)

            has_points_heading = isinstance(result, DetailedSummaryResult) and any(
                h in result.summary for h in ("## Temel Çıkarımlar", "## Key Takeaways")
            )
            if result.key_points and not has_points_heading:
                st.markdown(f"**{points_heading}**\n" + "\n".join(f"- {pt}" for pt in result.key_points))

            has_defs_heading = isinstance(result, DetailedSummaryResult) and any(
                h in result.summary for h in ("## Temel Kavramlar ve Tanımlar", "## Key Concepts and Definitions")
            )
            if isinstance(result, DetailedSummaryResult) and result.key_definitions and not has_defs_heading:
                st.markdown(f"**{_t('detailed_defs_heading')}**")
                for term, defn in result.key_definitions.items():
                    st.markdown(
                        f'<div class="asa-def-box"><strong>{html.escape(term)}:</strong> {html.escape(defn)}</div>',
                        unsafe_allow_html=True,
                    )

        _render_export_button(doc_state, result, dl_label, dl_suffix, dl_key, export_fn, is_busy)


def _render_summary_workspace(
    doc_state: DocumentSessionState | None,
    can_run: bool,
    is_busy: bool,
    lock_reason: str,
) -> None:
    """Render the side-by-side quick summary and detailed notes cards."""
    exporter = _get_pdf_exporter()
    _render_section_heading(_t("summary_section_title"), _t("summary_section_desc"), anchor_id="section-summary")
    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        _render_summary_card(
            doc_state=doc_state,
            can_run=can_run,
            is_busy=is_busy,
            pending_name="short_summary",
            title=_t("quick_title"),
            desc=_t("quick_desc"),
            btn_label=_t("quick_btn"),
            btn_key="btn_short_sum",
            empty_text=_t("quick_empty"),
            lock_reason=lock_reason,
            result=doc_state.short_summary if doc_state else None,
            stream_tag="short",
            points_heading=_t("quick_points_heading"),
            dl_label=_t("quick_dl_btn"),
            dl_suffix=_t("quick_dl_suffix"),
            dl_key="dl_short",
            export_fn=exporter.export_short_summary,
            anchor_id="card-quick-summary",
        )
    with c_right:
        _render_summary_card(
            doc_state=doc_state,
            can_run=can_run,
            is_busy=is_busy,
            pending_name="detailed_summary",
            title=_t("detailed_title"),
            desc=_t("detailed_desc"),
            btn_label=_t("detailed_btn"),
            btn_key="btn_detailed_sum",
            empty_text=_t("detailed_empty"),
            lock_reason=lock_reason,
            result=doc_state.detailed_summary if doc_state else None,
            stream_tag="detailed",
            points_heading=_t("detailed_points_heading"),
            dl_label=_t("detailed_dl_btn"),
            dl_suffix=_t("detailed_dl_suffix"),
            dl_key="dl_detailed",
            export_fn=exporter.export_detailed_summary,
            anchor_id="card-detailed-notes",
        )


def _render_chat_ai_bubble(answer_text: str) -> str:
    return (
        f'<div class="asa-chat-ai-row"><div class="asa-chat-ai">'
        f'<div class="asa-chat-role">{html.escape(_t("chat_ai_role"))}</div>'
        f'{html.escape(answer_text)}</div></div>'
    )


def _stream_chat_ai_bubble(answer_text: str) -> None:
    delay = float(SETTINGS.get("stream_delay_s", 0.012))
    if delay <= 0:
        st.markdown(_render_chat_ai_bubble(answer_text), unsafe_allow_html=True)
        return
    placeholder = st.empty()
    words = answer_text.split(" ")
    acc: list[str] = []
    for idx, word in enumerate(words):
        acc.append(word)
        placeholder.markdown(_render_chat_ai_bubble(" ".join(acc)), unsafe_allow_html=True)
        if idx < len(words) - 1:
            time.sleep(delay)


def _scroll_chat_to_bottom() -> None:
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            const markers = doc.querySelectorAll('.asa-chat-end');
            if (!markers.length) return;
            const marker = markers[markers.length - 1];
            let el = marker.parentElement;
            while (el && el !== doc.body) {
                const style = window.parent.getComputedStyle(el);
                if ((style.overflowY === 'auto' || style.overflowY === 'scroll') && el.scrollHeight > el.clientHeight) {
                    el.scrollTop = el.scrollHeight;
                    break;
                }
                el = el.parentElement;
            }
        })();
        </script>
        """,
        height=0,
    )


def _render_chat_workspace(
    doc_state: DocumentSessionState | None,
    can_run: bool,
    is_busy: bool,
    lock_reason: str,
) -> None:
    """Render the RAG question-answering chat history, citations, and input form."""
    _render_section_heading(_t("chat_section_title"), _t("chat_section_desc"), anchor_id="section-chat")
    with st.container(border=True, key="asa_card_chat"):
        history = doc_state.qa_history if doc_state else []
        if not history:
            st.markdown(
                f'<div class="asa-empty-box"><strong>{html.escape(_t("chat_empty_title"))}</strong><br/>'
                f'{html.escape(_t("chat_empty_sub"))}</div>',
                unsafe_allow_html=True,
            )
        else:
            with st.container(height=360, border=False):
                for idx, item in enumerate(history):
                    st.markdown(
                        f'<div class="asa-chat-user-row"><div class="asa-chat-user">'
                        f'<div class="asa-chat-role">{html.escape(_t("chat_user_role"))}</div>'
                        f'{html.escape(item["question"])}</div></div>',
                        unsafe_allow_html=True,
                    )
                    if st.session_state.get(_STREAM_TARGET_KEY) == f"qa_{idx}":
                        _stream_chat_ai_bubble(item["answer"])
                        st.session_state[_STREAM_TARGET_KEY] = None
                    else:
                        st.markdown(_render_chat_ai_bubble(item["answer"]), unsafe_allow_html=True)
                    for c_idx, cit in enumerate(item.get("citations", []), start=1):
                        chip = _t("chat_source_chip_fmt").format(idx=c_idx, page=cit["page_number"])
                        st.markdown(
                            f'<div class="asa-source-card"><span class="asa-page-chip">{html.escape(chip)}</span>'
                            f'<div class="asa-source-quote">"{html.escape(cit["excerpt"][:140])}"</div></div>',
                            unsafe_allow_html=True,
                        )
                        with st.expander(_t("chat_expander_fmt").format(page=cit["page_number"]), expanded=False):
                            st.write(cit["excerpt"])
                st.markdown(f'<div class="asa-chat-end" data-count="{len(history)}"></div>', unsafe_allow_html=True)
                _scroll_chat_to_bottom()

        st.divider()
        with st.form("qa_form", clear_on_submit=True):
            c_in, c_btn = st.columns([4.8, 1.2], vertical_alignment="center")
            with c_in:
                question = st.text_input(
                    _t("chat_input_placeholder"),
                    placeholder=_t("chat_input_placeholder"),
                    label_visibility="collapsed",
                    disabled=not can_run,
                )
            with c_btn:
                submitted = st.form_submit_button(
                    _t("chat_send_btn"), type="primary", use_container_width=True, disabled=not can_run
                )
        if not can_run and not is_busy:
            st.caption(lock_reason)
        if submitted:
            if not question.strip():
                st.warning(_t("chat_empty_warn"))
            else:
                _queue_action("ask_pdf", question.strip())


def _render_quiz_results(evaluation: QuizEvaluationResult) -> None:
    """Render graded quiz score, per-question feedback, and answer key."""
    title_txt = _t("quiz_result_title_fmt").format(
        score=evaluation.score, total=evaluation.total_questions, pct=evaluation.percentage
    )
    ok_pill = _t("quiz_correct_pill_fmt").format(count=evaluation.correct_count)
    bad_pill = _t("quiz_incorrect_pill_fmt").format(count=evaluation.incorrect_count)
    reviews = "".join(
        f'<div class="{"asa-review-ok" if item.is_correct else "asa-review-bad"}">'
        f'<strong>{html.escape((_t("quiz_review_ok_fmt") if item.is_correct else _t("quiz_review_bad_fmt")).format(num=item.question_number))}</strong>'
        f'<div class="asa-review-meta">{html.escape(_t("quiz_review_meta_fmt").format(selected=item.selected_option, correct=item.correct_option, page=item.page_number))}</div>'
        f'<div>{html.escape(item.explanation)}</div></div>'
        for item in evaluation.breakdown
    )
    st.markdown(
        f'<div class="asa-quiz-result-card"><h4>{html.escape(title_txt)}</h4>'
        f'<div class="asa-progress-track"><div class="asa-progress-fill" style="width:{evaluation.percentage:.0f}%"></div></div>'
        f'<div class="asa-counter-row"><span class="asa-pill-success">{html.escape(ok_pill)}</span>'
        f'<span class="asa-pill-err">{html.escape(bad_pill)}</span></div>{reviews}</div>',
        unsafe_allow_html=True,
    )
    with st.expander(_t("quiz_answer_key_title"), expanded=False):
        st.markdown(
            "\n".join(
                f"- {_t('quiz_answer_key_row_fmt').format(num=e['question_number'], opt=e['correct_option'], text=e['correct_text'], page=e['page_number'])}"
                for e in evaluation.answer_key
            )
        )


def _render_quiz_workspace(
    doc_state: DocumentSessionState | None,
    can_run: bool,
    is_busy: bool,
    lock_reason: str,
) -> None:
    """Render the 5-question multiple-choice quiz workspace and grading results."""
    _render_section_heading(_t("quiz_section_title"), _t("quiz_section_desc"), anchor_id="section-quiz")
    quiz: QuizResult | None = doc_state.quiz if doc_state else None
    pending = st.session_state.get(_PENDING_KEY)
    if is_busy and pending is not None and pending[0] == "generate_quiz":
        with st.container(border=True, key="asa_card_quiz_loading"):
            st.markdown('<div class="asa-shimmer"></div>', unsafe_allow_html=True)
        return

    if quiz is None:
        with st.container(border=True, key="asa_card_quiz_empty"):
            st.markdown(
                f'<div class="asa-empty-box"><strong>{html.escape(_t("quiz_empty_title"))}</strong><br/>'
                f'{html.escape(_t("quiz_empty_sub"))}</div>',
                unsafe_allow_html=True,
            )
            if st.button(_t("quiz_gen_btn"), type="primary", use_container_width=True, disabled=not can_run, key="btn_gen_quiz"):
                _queue_action("generate_quiz")
            if not can_run and not is_busy:
                st.caption(lock_reason)
        return

    quiz_gen_id = st.session_state.get(_QUIZ_GEN_ID_KEY, 0)
    diffs = _t("quiz_difficulties")
    doc_hash = doc_state.file_hash if doc_state is not None else "none"
    with st.form("quiz_form"):
        selected: dict[int, str] = {}
        for idx, q in enumerate(quiz.questions):
            diff = diffs[idx] if idx < len(diffs) else diffs[0]
            diff_cls = _QUIZ_DIFF_CLASSES[idx] if idx < len(_QUIZ_DIFF_CLASSES) else _QUIZ_DIFF_CLASSES[0]
            with st.container(border=True, key=f"asa_card_quiz_q_{q.question_number}"):
                st.markdown(
                    f'<div class="asa-quiz-head"><span class="asa-quiz-num">'
                    f'{html.escape(_t("quiz_q_label_fmt").format(num=q.question_number))}</span>'
                    f'<span class="asa-diff-pill {diff_cls}">{html.escape(diff)}</span></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{q.question}**")
                choice = st.radio(
                    label=_t("quiz_q_label_fmt").format(num=q.question_number),
                    options=["A", "B", "C", "D"],
                    format_func=lambda k, opts=q.options: f"{k}. {opts[k]}",
                    index=None,
                    key=f"quiz_q_{doc_hash}_{quiz_gen_id}_{q.question_number}",
                    label_visibility="collapsed",
                    disabled=is_busy,
                )
                if choice is not None:
                    selected[q.question_number] = choice
        submitted = st.form_submit_button(
            _t("quiz_submit_btn"), type="primary", use_container_width=True, disabled=is_busy
        )

    if submitted:
        if len(selected) < len(quiz.questions):
            st.warning(_t("quiz_incomplete_warn"))
        else:
            st.session_state[_QUIZ_EVAL_KEY] = QuizGenerator.grade_quiz(quiz, selected)
            if doc_state is not None:
                doc_state.quiz_answers = {str(k): v for k, v in selected.items()}
            st.toast(_t("toast_quiz_graded"))

    evaluation: QuizEvaluationResult | None = st.session_state.get(_QUIZ_EVAL_KEY)
    if evaluation is not None:
        _render_quiz_results(evaluation)

    if st.button(_t("quiz_regen_btn"), use_container_width=True, disabled=not can_run, key="btn_regen_quiz"):
        _queue_action("generate_quiz")


def _render_session_footer(session_manager: SessionManager, is_busy: bool) -> None:
    """Render the session privacy notice and reset button."""
    st.markdown('<div class="asa-footer-spacer"></div>', unsafe_allow_html=True)
    c_info, c_btn = st.columns([4.8, 1.4], vertical_alignment="center")
    with c_info:
        st.markdown(
            f'<div class="asa-session-card"><p class="asa-session-title">{html.escape(_t("footer_title"))}</p>'
            f'<p class="asa-session-body">{html.escape(_t("footer_body"))}</p></div>',
            unsafe_allow_html=True,
        )
    with c_btn:
        has_active_state = (
            session_manager.get_active_document() is not None
            or bool(st.session_state.get(_UPLOAD_ERR_KEY))
            or bool(st.session_state.get(_ACTION_ERR_KEY))
        )
        if st.button(
            _t("reset_btn"),
            use_container_width=True,
            disabled=is_busy or not has_active_state,
            key="btn_reset_session",
        ):
            if not has_active_state:
                st.toast(_t("toast_session_already_empty"))
            else:
                st.session_state[_CONFIRM_ACTION_KEY] = "reset_session"
                st.rerun()
    if st.session_state.get(_CONFIRM_ACTION_KEY) == "reset_session" and has_active_state:
        st.warning(_t("confirm_reset_msg"))
        c_yes, c_no, _ = st.columns([1.2, 1.2, 3.6])
        with c_yes:
            if st.button(_t("confirm_yes_btn"), type="primary", use_container_width=True, disabled=is_busy, key="btn_confirm_reset"):
                _reset_workspace_state(session_manager)
                st.session_state[_PENDING_TOAST_KEY] = _t("toast_session_reset")
                st.rerun()
        with c_no:
            if st.button(_t("confirm_cancel_btn"), use_container_width=True, disabled=is_busy, key="btn_cancel_reset"):
                st.session_state.pop(_CONFIRM_ACTION_KEY, None)
                st.rerun()


def main() -> None:
    """Configure and render the single-screen AI Study Assistant workspace."""
    load_dotenv()
    active_lang = _sync_language_state()
    st.set_page_config(
        page_title=_t("page_title"),
        page_icon=SETTINGS["page_icon"],
        layout="wide",
    )

    theme_name = st.session_state.setdefault(_THEME_KEY, SETTINGS["default_theme"])
    inject_custom_css(theme_name, language=active_lang)
    pending_toast = st.session_state.pop(_PENDING_TOAST_KEY, "")
    if pending_toast:
        st.toast(pending_toast)

    session_manager = SessionManager(backing_store=st.session_state)
    is_busy = bool(st.session_state.get(_BUSY_KEY, False))

    try:
        health = _create_gemini_provider().health_check()
        provider_ready = health.is_available
        provider_name = health.provider_name.capitalize()
    except LectureSummarizerError:
        provider_ready = False
        provider_name = str(SETTINGS["provider_name"])

    _render_header(provider_ready=provider_ready, provider_name=provider_name, is_busy=is_busy)

    active_doc = session_manager.get_active_document()
    is_doc_ready = active_doc is not None and active_doc.pdf_data is not None
    _render_hero(is_compact=is_doc_ready)

    _render_upload_section(session_manager=session_manager, is_busy=is_busy)

    if is_busy:
        _execute_pending_action(session_manager)

    action_err = st.session_state.get(_ACTION_ERR_KEY, "")
    if action_err and not is_busy:
        st.error(action_err)

    active_doc = session_manager.get_active_document()
    is_doc_ready = active_doc is not None and active_doc.pdf_data is not None
    can_run = is_doc_ready and provider_ready and not is_busy
    lock_reason = _t("lock_reason_pdf") if not is_doc_ready else _t("lock_reason_provider")

    if is_doc_ready and active_doc is not None:
        _render_overview(active_doc)

    _render_summary_workspace(active_doc, can_run, is_busy, lock_reason)
    _render_chat_workspace(active_doc, can_run, is_busy, lock_reason)
    _render_quiz_workspace(active_doc, can_run, is_busy, lock_reason)
    _render_session_footer(session_manager, is_busy)


if __name__ == "__main__":
    main()
