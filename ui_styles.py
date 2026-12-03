"""Theme and animation engine driven strictly by ui_config tokens."""

import streamlit as st

from ui_config import SETTINGS, THEMES


def inject_custom_css(theme_name: str = "dark", language: str = "tr") -> None:
    """Inject Inter font, :root CSS variables, animations, and responsive layout CSS."""
    t = THEMES.get(theme_name, THEMES["dark"])
    anim = bool(SETTINGS.get("enable_animations", True))
    max_w = int(SETTINGS.get("max_width_px", 1080))

    fade_rule = "animation: fadeInUp 0.35s ease both;" if anim else ""
    pulse_rule = "animation: pulseDot 1.8s ease-in-out infinite;" if anim else ""
    float_rule = "animation: floatIcon 3s ease-in-out infinite;" if anim else ""
    shimmer_rule = "animation: shimmer 1.4s linear infinite;" if anim else ""
    trans_rule = "transition: all 180ms ease;" if anim else "transition: none;"
    hover_lift = "transform: translateY(-2px);" if anim else ""

    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --bg: {t["background"]};
            --surface: {t["surface"]};
            --subtle-surface: {t["subtle_surface"]};
            --primary-text: {t["primary_text"]};
            --secondary-text: {t["secondary_text"]};
            --accent-1: {t["accent_1"]};
            --accent-1-soft: {t["accent_1_soft"]};
            --accent-2: {t["accent_2"]};
            --accent-2-soft: {t["accent_2_soft"]};
            --hover-text: {t["hover_text"]};
            --border: {t["border"]};
            --success: {t["success"]};
            --success-soft: {t["success_soft"]};
            --warning: {t["warning"]};
            --warning-soft: {t["warning_soft"]};
            --error: {t["error"]};
            --error-soft: {t["error_soft"]};
            --card-shadow: {t["card_shadow"]};
        }}

        /* Hide Streamlit default chrome */
        [data-testid="stHeader"], [data-testid="stSidebar"], footer, #MainMenu {{
            display: none !important;
        }}

        /* Global Canvas & Typography */
        html, body, .stApp {{
            background-color: var(--bg) !important;
            color: var(--primary-text) !important;
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
            font-size: 15px;
            line-height: 1.6;
            overflow-x: hidden;
        }}
        .stApp p, .stApp li, .stApp label, .stApp span {{
            color: var(--primary-text);
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: var(--primary-text);
            font-family: "Inter", sans-serif;
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: var(--secondary-text) !important;
            font-size: 13px !important;
        }}

        /* Controlled Single-Screen Workspace */
        .main .block-container,
        [data-testid="stMainBlockContainer"],
        .stMainBlockContainer {{
            max-width: {max_w}px !important;
            width: 100% !important;
            padding: 24px 32px 48px 32px !important;
            margin: 0 auto !important;
        }}

        /* Keyframes */
        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes pulseDot {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.45; transform: scale(1.25); }}
        }}
        @keyframes floatIcon {{
            0%, 100% {{ transform: translateY(0); }}
            50% {{ transform: translateY(-4px); }}
        }}
        @keyframes shimmer {{
            0% {{ background-position: -400px 0; }}
            100% {{ background-position: 400px 0; }}
        }}

        /* Section 1: Minimal Header (No card box/shadow, single bottom divider) */
        .asa-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            padding: 6px 0;
            border: none !important;
        }}
        .asa-header-divider {{
            border: none !important;
            border-top: 1px solid var(--border) !important;
            background: transparent !important;
            height: 1px !important;
            margin: 10px 0 18px 0;
            width: 100%;
        }}
        .asa-header-left {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .asa-logo {{
            width: 32px;
            height: 32px;
            border-radius: 9px;
            background: linear-gradient(135deg, var(--accent-2) 0%, var(--accent-1) 100%);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 15px;
            font-weight: 700;
            flex-shrink: 0;
        }}
        .asa-brand-title {{
            font-size: 18px;
            font-weight: 600;
            color: var(--primary-text);
            margin: 0;
            line-height: 1.2;
            white-space: nowrap;
        }}
        .asa-brand-sub {{
            font-size: 12px;
            color: var(--secondary-text);
            margin: 2px 0 0 0;
            white-space: nowrap;
        }}
        .asa-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            background: var(--surface);
            border: 1px solid var(--border);
            color: var(--primary-text);
            white-space: nowrap;
        }}
        .asa-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            {pulse_rule}
        }}
        .asa-dot-ok {{ background: var(--success); }}
        .asa-dot-warn {{ background: var(--warning); }}
        .asa-dot-err {{ background: var(--error); }}

        /* Section 2: Hero (No card box/badge, left accent stripe) */
        .asa-hero {{
            border-left: 3px solid var(--accent-1);
            padding: 16px 0 24px 16px;
            margin: 8px 0 16px 0;
            {fade_rule}
        }}
        .asa-hero-compact {{
            padding: 8px 0 12px 16px;
            margin: 4px 0 12px 0;
        }}
        .asa-hero-title {{
            font-size: 28px;
            font-weight: 700;
            color: var(--primary-text);
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .asa-hero-compact .asa-hero-title {{
            font-size: 20px;
        }}
        .asa-hero-sub {{
            font-size: 15px;
            color: var(--secondary-text);
            margin: 8px 0 0 0;
            max-width: 68ch;
        }}

        /* Section Headings */
        .asa-section-head {{
            margin: 32px 0 16px 0;
        }}
        .asa-section-title {{
            font-size: 20px;
            font-weight: 700;
            color: var(--primary-text);
            margin: 0 0 4px 0;
        }}
        .asa-section-desc {{
            font-size: 13px;
            color: var(--secondary-text);
            margin: 0;
        }}

        /* Section 3: Upload, Error & Ready States */
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.asa-upload-header),
        div[class*="st-key-asa_card_upload"] {{
            max-width: 640px !important;
            width: 100% !important;
            margin: 0 auto 12px auto !important;
            padding: 8px !important;
        }}
        .asa-upload-header {{
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            gap: 6px;
            padding: 24px 16px 0 16px;
            margin-bottom: 0;
            position: relative;
            z-index: 2;
            pointer-events: none;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.asa-upload-header) section[data-testid="stFileUploaderDropzone"],
        div[class*="st-key-asa_card_upload"] section[data-testid="stFileUploaderDropzone"] {{
            margin-top: -124px !important;
            padding: 132px 24px 26px 24px !important;
            border: 1.5px dashed var(--border) !important;
            border-radius: 14px !important;
            background: var(--subtle-surface) !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            gap: 12px !important;
            {trans_rule}
        }}
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.asa-upload-header) section[data-testid="stFileUploaderDropzone"]:hover,
        div[class*="st-key-asa_card_upload"] section[data-testid="stFileUploaderDropzone"]:hover {{
            border-color: var(--accent-1) !important;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.asa-upload-header) [data-testid="stFileUploaderDropzoneInstructions"],
        div[class*="st-key-asa_card_upload"] [data-testid="stFileUploaderDropzoneInstructions"] {{
            text-align: center !important;
            justify-content: center !important;
        }}
        .asa-upload-zone {{
            background: var(--surface);
            border: 1.5px dashed var(--border);
            border-radius: 16px;
            padding: 32px 24px;
            text-align: center;
            margin-bottom: 12px;
            box-shadow: var(--card-shadow);
            {trans_rule}
        }}
        .asa-upload-zone:hover {{
            border-color: var(--accent-1);
            {hover_lift}
        }}
        .asa-float-icon {{
            font-size: 28px;
            display: inline-block;
            margin-bottom: 8px;
            {float_rule}
        }}
        .asa-upload-title {{
            font-size: 17px;
            font-weight: 600;
            color: var(--primary-text);
            margin: 0 0 4px 0;
        }}
        .asa-upload-hint {{
            font-size: 13px;
            color: var(--secondary-text);
            margin: 0;
        }}
        .asa-error-card {{
            background: var(--error-soft);
            border: 1px solid var(--error);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 16px;
        }}
        .asa-error-title {{
            font-size: 16px;
            font-weight: 600;
            color: var(--error);
            margin: 0 0 4px 0;
        }}
        .asa-ready-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 16px 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            box-shadow: var(--card-shadow);
            {fade_rule}
            {trans_rule}
        }}
        .asa-ready-card:hover {{
            border-color: var(--accent-1);
            {hover_lift}
        }}
        .asa-pill-success {{
            background: var(--success-soft);
            color: var(--success);
            border: 1px solid var(--success);
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 12px;
            font-weight: 600;
        }}

        /* Section 4: 4 Equal Metric Cards */
        .asa-metric-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 16px;
            margin-bottom: 8px;
        }}
        .asa-metric-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 16px 20px;
            height: 92px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: var(--card-shadow);
            {fade_rule}
            {trans_rule}
        }}
        .asa-metric-card:nth-child(2) {{ animation-delay: 0.05s; }}
        .asa-metric-card:nth-child(3) {{ animation-delay: 0.10s; }}
        .asa-metric-card:nth-child(4) {{ animation-delay: 0.15s; }}
        .asa-metric-card:hover {{
            border-color: var(--accent-1);
            {hover_lift}
        }}
        .asa-metric-label {{
            font-size: 12px;
            font-weight: 600;
            color: var(--secondary-text);
            letter-spacing: 0.04em;
        }}
        .asa-metric-value {{
            font-size: 26px;
            font-weight: 600;
            color: var(--primary-text);
            line-height: 1.15;
        }}

        /* Main Bordered Cards (Summary, Chat, Quiz) */
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[class*="st-key-asa_card_"] {{
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
            border-radius: 16px !important;
            box-shadow: var(--card-shadow) !important;
            overflow-wrap: break-word;
            {fade_rule}
            {trans_rule}
        }}
        div[data-testid="stVerticalBlockBorderWrapper"]:hover,
        div[class*="st-key-asa_card_"]:hover {{
            border-color: var(--accent-1) !important;
            {hover_lift}
        }}

        /* Summary Output, Definitions & Shimmer */
        .asa-empty-box {{
            background: var(--subtle-surface);
            border: 1px dashed var(--border);
            border-radius: 12px;
            padding: 24px 16px;
            text-align: center;
            color: var(--secondary-text);
            font-size: 13px;
            margin: 12px 0;
        }}
        .asa-card-title {{
            font-size: 19px;
            font-weight: 700;
            color: var(--primary-text);
            margin: 0 0 4px 0;
            line-height: 1.3;
        }}
        .asa-quick-box,
        div[data-testid="stVerticalBlock"]:has(> div .asa-quick-marker),
        div[data-testid="stVerticalBlock"]:has(> div .asa-detailed-marker) {{
            background: var(--subtle-surface);
            border: 1px solid var(--border);
            border-left: 4px solid var(--accent-1);
            border-radius: 0 10px 10px 0;
            padding: 16px 18px;
            margin: 12px 0;
            line-height: 1.65;
            font-size: 14.5px;
            word-break: normal;
            overflow-wrap: break-word;
            hyphens: none;
            gap: 0.4rem;
        }}
        div[data-testid="stVerticalBlock"]:has(> div .asa-detailed-marker) {{
            border-left-color: var(--accent-2);
        }}
        .asa-quick-marker,
        .asa-detailed-marker {{
            display: none;
        }}
        .asa-chat-end {{
            height: 1px;
        }}
        .asa-quick-box p {{
            margin: 0 0 10px 0;
        }}
        .asa-quick-box p:last-child {{
            margin-bottom: 0;
        }}
        .asa-quick-box h4,
        div[data-testid="stVerticalBlockBorderWrapper"] .stMarkdown h1,
        div[data-testid="stVerticalBlockBorderWrapper"] .stMarkdown h2,
        div[class*="st-key-asa_card_"] .stMarkdown h1,
        div[class*="st-key-asa_card_"] .stMarkdown h2 {{
            font-size: 15.5px !important;
            font-weight: 700 !important;
            color: var(--primary-text) !important;
            margin: 14px 0 6px 0 !important;
            line-height: 1.35 !important;
        }}
        .asa-quick-box h4:first-child,
        div[data-testid="stVerticalBlockBorderWrapper"] .stMarkdown h1:first-child,
        div[data-testid="stVerticalBlockBorderWrapper"] .stMarkdown h2:first-child,
        div[class*="st-key-asa_card_"] .stMarkdown h1:first-child,
        div[class*="st-key-asa_card_"] .stMarkdown h2:first-child {{
            margin-top: 0 !important;
        }}
        .asa-quick-box h5,
        div[data-testid="stVerticalBlockBorderWrapper"] .stMarkdown h3,
        div[class*="st-key-asa_card_"] .stMarkdown h3 {{
            font-size: 14.5px !important;
            font-weight: 600 !important;
            color: var(--primary-text) !important;
            margin: 10px 0 4px 0 !important;
            line-height: 1.35 !important;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] .stMarkdown h4,
        div[class*="st-key-asa_card_"] .stMarkdown h4 {{
            font-size: 14px !important;
            font-weight: 600 !important;
            color: var(--primary-text) !important;
            margin: 8px 0 4px 0 !important;
            line-height: 1.35 !important;
        }}
        .stMarkdown table, .stMarkdown pre {{
            display: block;
            max-width: 100%;
            overflow-x: auto;
        }}
        .asa-def-box {{
            background: var(--subtle-surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 8px;
            font-size: 14px;
        }}
        .asa-shimmer {{
            height: 72px;
            border-radius: 10px;
            margin: 12px 0;
            background: linear-gradient(90deg, var(--subtle-surface) 25%, var(--border) 50%, var(--subtle-surface) 75%);
            background-size: 800px 100%;
            {shimmer_rule}
        }}

        /* Section 6: Chat Bubbles & Source Cards */
        .asa-chat-user-row {{ display: flex; justify-content: flex-end; margin-bottom: 12px; }}
        .asa-chat-user {{
            max-width: 82%;
            background: var(--accent-1-soft);
            border: 1px solid var(--accent-1);
            border-radius: 14px 14px 4px 14px;
            padding: 12px 16px;
            font-size: 15px;
        }}
        .asa-chat-ai-row {{ display: flex; justify-content: flex-start; margin-bottom: 8px; }}
        .asa-chat-ai {{
            max-width: 82%;
            background: var(--subtle-surface);
            border: 1px solid var(--border);
            border-radius: 14px 14px 14px 4px;
            padding: 14px 16px;
            font-size: 15px;
        }}
        .asa-chat-role {{
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--accent-1);
            margin-bottom: 4px;
        }}
        .asa-source-card {{
            max-width: 82%;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 8px;
        }}
        .asa-page-chip {{
            display: inline-block;
            background: var(--accent-2-soft);
            color: var(--accent-2);
            border: 1px solid var(--accent-2);
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 12px;
            font-weight: 600;
        }}
        .asa-source-quote {{
            font-style: italic;
            font-size: 13px;
            color: var(--secondary-text);
            margin-top: 6px;
        }}

        /* Section 7: Quiz Cards, Difficulty Pills & Results */
        .asa-quiz-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
        }}
        .asa-quiz-num {{
            font-size: 12px;
            font-weight: 600;
            color: var(--accent-1);
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .asa-diff-pill {{
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 12px;
            font-weight: 600;
        }}
        .asa-diff-easy {{ background: var(--success-soft); color: var(--success); border: 1px solid var(--success); }}
        .asa-diff-medium {{ background: var(--warning-soft); color: var(--warning); border: 1px solid var(--warning); }}
        .asa-diff-hard {{ background: var(--error-soft); color: var(--error); border: 1px solid var(--error); }}

        div[data-testid="stRadio"] > div {{ gap: 8px; }}
        div[data-testid="stRadio"] label {{
            background: var(--subtle-surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px 14px;
            width: 100%;
            cursor: pointer;
            {trans_rule}
        }}
        div[data-testid="stRadio"] label:hover {{
            border-color: var(--accent-1);
        }}
        div[data-testid="stRadio"] label:has(input:checked) {{
            background: var(--accent-1-soft);
            border-color: var(--accent-1);
            box-shadow: inset 0 0 0 1px var(--accent-1);
        }}

        .asa-quiz-result-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-left: 4px solid var(--accent-2);
            border-radius: 16px;
            padding: 20px 24px;
            margin-top: 16px;
            box-shadow: var(--card-shadow);
            {fade_rule}
        }}
        .asa-progress-track {{
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: var(--subtle-surface);
            overflow: hidden;
            margin: 12px 0;
        }}
        .asa-progress-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--accent-2) 0%, var(--accent-1) 100%);
        }}
        .asa-counter-row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }}
        .asa-pill-err {{
            background: var(--error-soft);
            color: var(--error);
            border: 1px solid var(--error);
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 12px;
            font-weight: 600;
        }}
        .asa-review-ok, .asa-review-bad {{
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 8px;
        }}
        .asa-review-ok {{ background: var(--success-soft); border: 1px solid var(--success); }}
        .asa-review-bad {{ background: var(--error-soft); border: 1px solid var(--error); }}
        .asa-review-meta {{ font-size: 13px; color: var(--secondary-text); margin: 4px 0; }}

        /* Section 8: Session Footer */
        .asa-footer-spacer {{
            height: 28px;
        }}
        .asa-session-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 16px 24px;
            box-shadow: var(--card-shadow);
        }}
        .asa-session-title {{ font-size: 14px; font-weight: 600; color: var(--primary-text); margin: 0 0 4px 0; }}
        .asa-session-body {{ font-size: 13px; color: var(--secondary-text); margin: 0; }}

        /* Inputs, File Uploader, Expander, Selectbox */
        div[data-testid="stTextInput"] [data-baseweb="input"],
        div[data-testid="stTextInput"] [data-baseweb="base-input"] {{
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            box-shadow: none !important;
        }}
        div[data-testid="stTextInput"] [data-baseweb="input"]:focus-within {{
            border-color: var(--accent-1) !important;
        }}
        div[data-testid="stTextInput"] input {{
            background: transparent !important;
            color: var(--primary-text) !important;
            border: none !important;
        }}
        div[data-testid="stTextInput"] input::placeholder {{
            color: var(--secondary-text) !important;
            opacity: 1 !important;
        }}
        div[data-testid="stTextInput"] [data-baseweb="input"]:has(input:disabled),
        div[data-testid="stTextInput"] [data-baseweb="base-input"]:has(input:disabled) {{
            background: var(--subtle-surface) !important;
            border: 1px solid var(--border) !important;
        }}
        div[data-testid="stTextInput"] input:disabled {{
            color: var(--secondary-text) !important;
            -webkit-text-fill-color: var(--secondary-text) !important;
            opacity: 0.9 !important;
        }}
        div[data-testid="stTextInput"] input:disabled::placeholder {{
            color: var(--secondary-text) !important;
            -webkit-text-fill-color: var(--secondary-text) !important;
            opacity: 0.9 !important;
        }}
        section[data-testid="stFileUploaderDropzone"],
        div[data-testid="stExpander"] {{
            background: var(--subtle-surface) !important;
            color: var(--primary-text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
        }}
        div[data-testid="stSelectbox"] > div > div {{
            background: var(--surface) !important;
            color: var(--primary-text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            min-height: 40px !important;
            {trans_rule}
        }}
        div[data-testid="stSelectbox"] > div > div:hover {{
            border-color: var(--accent-1) !important;
        }}
        div[data-testid="stSelectbox"] svg {{
            color: var(--secondary-text) !important;
            fill: var(--secondary-text) !important;
        }}
        div[data-baseweb="popover"] ul {{
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
        }}
        div[data-baseweb="popover"] li[role="option"] {{
            color: var(--primary-text) !important;
            white-space: nowrap !important;
        }}
        div[data-baseweb="popover"] li[role="option"]:hover {{
            background: var(--subtle-surface) !important;
        }}
        section[data-testid="stFileUploaderDropzone"] small,
        section[data-testid="stFileUploaderDropzone"] svg {{
            color: var(--secondary-text) !important;
            fill: var(--secondary-text) !important;
        }}
        section[data-testid="stFileUploaderDropzone"] button,
        [data-testid="stFileUploader"] button {{
            background: var(--accent-1) !important;
            border: 1px solid var(--accent-1) !important;
            color: #FFFFFF !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            {trans_rule}
        }}
        section[data-testid="stFileUploaderDropzone"] button p,
        section[data-testid="stFileUploaderDropzone"] button span,
        [data-testid="stFileUploader"] button p,
        [data-testid="stFileUploader"] button span {{
            color: #FFFFFF !important;
        }}
        section[data-testid="stFileUploaderDropzone"] button:hover:not(:disabled),
        [data-testid="stFileUploader"] button:hover:not(:disabled) {{
            background: var(--accent-1) !important;
            filter: brightness(0.92);
            border-color: var(--accent-1) !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stFileUploaderDropzone"] button:hover:not(:disabled) p,
        section[data-testid="stFileUploaderDropzone"] button:hover:not(:disabled) span,
        [data-testid="stFileUploader"] button:hover:not(:disabled) p,
        [data-testid="stFileUploader"] button:hover:not(:disabled) span {{
            color: #FFFFFF !important;
        }}
        section[data-testid="stFileUploaderDropzone"] button:disabled,
        [data-testid="stFileUploader"] button:disabled {{
            background: var(--subtle-surface) !important;
            border-color: var(--border) !important;
            color: var(--secondary-text) !important;
            opacity: 0.85 !important;
            cursor: not-allowed !important;
        }}

        /* Unified Button System (High-Contrast Hover & Disabled States) */
        .stButton > button,
        .stFormSubmitButton > button,
        .stDownloadButton > button {{
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 14px !important;
            min-height: 40px !important;
            padding: 0.45rem 1.1rem !important;
            border: 1px solid var(--border) !important;
            background: var(--surface) !important;
            color: var(--primary-text) !important;
            white-space: nowrap !important;
            {trans_rule}
        }}
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {{
            background: var(--accent-1) !important;
            border-color: var(--accent-1) !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"] p,
        .stFormSubmitButton > button[kind="primary"] p {{
            color: #FFFFFF !important;
        }}
        .stButton > button:hover:not(:disabled),
        .stButton > button:focus:not(:disabled),
        .stButton > button:active:not(:disabled),
        .stFormSubmitButton > button:hover:not(:disabled),
        .stFormSubmitButton > button:focus:not(:disabled),
        .stFormSubmitButton > button:active:not(:disabled),
        .stDownloadButton > button:hover:not(:disabled),
        .stDownloadButton > button:focus:not(:disabled),
        .stDownloadButton > button:active:not(:disabled) {{
            background: var(--subtle-surface) !important;
            border-color: var(--accent-1) !important;
            color: var(--primary-text) !important;
            box-shadow: none !important;
        }}
        .stButton > button:hover:not(:disabled) p,
        .stButton > button:hover:not(:disabled) span,
        .stButton > button:focus:not(:disabled) p,
        .stButton > button:focus:not(:disabled) span,
        .stButton > button:active:not(:disabled) p,
        .stButton > button:active:not(:disabled) span,
        .stFormSubmitButton > button:hover:not(:disabled) p,
        .stFormSubmitButton > button:hover:not(:disabled) span,
        .stFormSubmitButton > button:focus:not(:disabled) p,
        .stFormSubmitButton > button:focus:not(:disabled) span,
        .stFormSubmitButton > button:active:not(:disabled) p,
        .stFormSubmitButton > button:active:not(:disabled) span,
        .stDownloadButton > button:hover:not(:disabled) p,
        .stDownloadButton > button:hover:not(:disabled) span,
        .stDownloadButton > button:focus:not(:disabled) p,
        .stDownloadButton > button:focus:not(:disabled) span,
        .stDownloadButton > button:active:not(:disabled) p,
        .stDownloadButton > button:active:not(:disabled) span {{
            color: var(--primary-text) !important;
        }}
        .stButton > button[kind="primary"]:hover:not(:disabled),
        .stButton > button[kind="primary"]:focus:not(:disabled),
        .stButton > button[kind="primary"]:active:not(:disabled),
        .stFormSubmitButton > button[kind="primary"]:hover:not(:disabled),
        .stFormSubmitButton > button[kind="primary"]:focus:not(:disabled),
        .stFormSubmitButton > button[kind="primary"]:active:not(:disabled) {{
            background: var(--accent-1) !important;
            filter: brightness(0.92);
            border-color: var(--accent-1) !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover:not(:disabled) p,
        .stButton > button[kind="primary"]:hover:not(:disabled) span,
        .stButton > button[kind="primary"]:focus:not(:disabled) p,
        .stButton > button[kind="primary"]:focus:not(:disabled) span,
        .stButton > button[kind="primary"]:active:not(:disabled) p,
        .stButton > button[kind="primary"]:active:not(:disabled) span,
        .stFormSubmitButton > button[kind="primary"]:hover:not(:disabled) p,
        .stFormSubmitButton > button[kind="primary"]:hover:not(:disabled) span,
        .stFormSubmitButton > button[kind="primary"]:focus:not(:disabled) p,
        .stFormSubmitButton > button[kind="primary"]:focus:not(:disabled) span,
        .stFormSubmitButton > button[kind="primary"]:active:not(:disabled) p,
        .stFormSubmitButton > button[kind="primary"]:active:not(:disabled) span {{
            color: #FFFFFF !important;
        }}
        .stButton > button:focus-visible,
        .stFormSubmitButton > button:focus-visible,
        .stDownloadButton > button:focus-visible {{
            outline: 2px solid var(--accent-1) !important;
            outline-offset: 2px;
        }}
        .stButton > button:disabled,
        .stFormSubmitButton > button:disabled,
        .stDownloadButton > button:disabled {{
            background: var(--subtle-surface) !important;
            border-color: var(--border) !important;
            color: var(--secondary-text) !important;
            opacity: 0.85 !important;
            cursor: not-allowed !important;
            transform: none !important;
        }}
        .stButton > button:disabled p,
        .stButton > button:disabled span,
        .stFormSubmitButton > button:disabled p,
        .stFormSubmitButton > button:disabled span,
        .stDownloadButton > button:disabled p,
        .stDownloadButton > button:disabled span {{
            color: var(--secondary-text) !important;
        }}

        [data-testid="stHorizontalBlock"]:has(.asa-session-card),
        [data-testid="stHorizontalBlock"]:has(.asa-ready-card) {{
            align-items: center !important;
        }}

        /* Responsive Breakpoints */
        @media (max-width: 900px) {{
            .asa-metric-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        @media (max-width: 820px) {{
            [data-testid="stHorizontalBlock"]:has(.asa-header) {{
                flex-wrap: wrap !important;
                gap: 10px !important;
            }}
            [data-testid="stHorizontalBlock"]:has(.asa-header) > [data-testid="stColumn"]:first-child {{
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }}
            [data-testid="stHorizontalBlock"]:has(.asa-header) > [data-testid="stColumn"]:not(:first-child) {{
                flex: 1 1 140px !important;
                min-width: 140px !important;
            }}
        }}
        @media (max-width: 640px) {{
            .main .block-container,
            [data-testid="stMainBlockContainer"],
            .stMainBlockContainer {{ padding: 16px 12px 32px 12px !important; }}
            .asa-header {{ flex-direction: column; align-items: flex-start; }}
            .asa-hero-title {{ font-size: 22px; }}
            .asa-chat-user, .asa-chat-ai, .asa-source-card {{ max-width: 100%; }}
            [data-testid="stHorizontalBlock"]:has(.asa-ready-card) .stButton,
            [data-testid="stHorizontalBlock"]:has(.asa-session-card) .stButton {{
                margin-top: 10px !important;
            }}
            .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
                width: 100%;
                white-space: normal !important;
            }}
        }}
        @media (max-width: 480px) {{
            .asa-metric-grid {{ grid-template-columns: 1fr; gap: 8px; }}
        }}
    </style>
    """
    if (language or "tr").strip().lower() == "tr":
        css += """
    <style>
        section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div > span {
            font-size: 0 !important;
        }
        section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div > span::after {
            content: "PDF dosyasını buraya sürükleyip bırakın";
            font-size: 14px;
            color: var(--primary-text);
        }
        section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] small {
            font-size: 0 !important;
        }
        section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] small::after {
            content: "PDF · Dosya başına en fazla 25 MB";
            font-size: 12px;
            color: var(--secondary-text);
        }
        section[data-testid="stFileUploaderDropzone"] button {
            font-size: 0 !important;
            gap: 6px !important;
        }
        section[data-testid="stFileUploaderDropzone"] button *:not(svg):not(path) {
            font-size: 0 !important;
            display: none !important;
        }
        section[data-testid="stFileUploaderDropzone"] button::after {
            content: "PDF Seç";
            font-size: 14px !important;
            font-weight: 600 !important;
            line-height: 1.4 !important;
            color: #FFFFFF !important;
        }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
