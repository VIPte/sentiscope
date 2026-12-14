"""Shared Streamlit UI, styling, and state helpers."""
from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st

from core.models import MODEL_SPECS, available_models, is_model_available
from core.preprocess import detect_language

SENTIMENT_COLORS = {"positive": "#15935f", "neutral": "#64748b", "negative": "#d03b3b"}


def apply_global_styles() -> None:
    """Inject the SentiScope visual system and Arabic-aware text styles."""
    st.markdown("""<link rel='preconnect' href='https://fonts.googleapis.com'><link rel='preconnect' href='https://fonts.gstatic.com' crossorigin><link href='https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap' rel='stylesheet'>
    <style>
    @font-face{font-family:'SentiScope Arabic';src:url('/app/static/fonts/NotoSansArabic-Regular.ttf') format('truetype');font-weight:400;font-style:normal;font-display:swap}
    :root{--ss-ink:#0d2b2e;--ss-muted:#56696d;--ss-teal:#127a6e;--ss-line:color-mix(in srgb,#56696d 22%,transparent);--ss-positive:#15935f;--ss-neutral:#64748b;--ss-negative:#d03b3b
}
    html,body,[class*="css"],.stApp :not(svg):not(path){font-family:'DM Sans','SentiScope Arabic',sans-serif!important;color:var(--ss-ink)}
    .stApp{background:linear-gradient(180deg,#eaf5f3 0%,#f6faf9 360px,#ffffff 760px)}.block-container{max-width:1320px;padding-top:3rem;padding-bottom:3rem}
    [data-testid="stSidebar"]{background:#f1f8f6;border-right:1px solid var(--ss-line)}
    h1{font-size:2.3rem!important;letter-spacing:-.055em;font-weight:700!important;color:#0d2b2e}
    h2,h3{letter-spacing:-.025em;color:#0d2b2e}
    .ss-eyebrow{font-size:.875rem;font-weight:700;letter-spacing:.13em;color:#127a6e;margin-bottom:.35rem}
    .ss-card{background:white;border:1px solid var(--ss-line);border-radius:15px;padding:1.4rem;min-height:210px;box-shadow:0 8px 24px rgba(23,44,43,.035)}
    .ss-card-index{font-family:'DM Sans',sans-serif;color:#127a6e;font-size:.875rem;letter-spacing:.06em;font-weight:700;background:rgba(18,122,110,.08);width:max-content;padding:.45rem .6rem;border-radius:9px;display:flex;align-items:center;justify-content:center;margin-bottom:1rem}
    .ss-card h3{font-size:1.15rem;margin:0 0 .5rem}.ss-card p{font-size:.94rem;line-height:1.55;color:#56696d;margin:0}
    .ss-home-note{display:flex;flex-direction:column;gap:.25rem;background:rgba(18,122,110,.08);border:1px solid rgba(18,122,110,.16);border-radius:12px;padding:1rem 1.2rem;margin-top:1.4rem;color:#127a6e}
    .ss-home-note span{font-size:.9rem;color:#56696d}
    .ss-panel{background:white;border:1px solid var(--ss-line);border-radius:14px;padding:1.1rem 1.2rem}
    .ss-badge{display:inline-flex;align-items:center;padding:.3rem .68rem;border-radius:999px;font-size:.875rem;font-weight:700;text-transform:capitalize}
    .ss-language{font-family:'SentiScope Arabic','DM Sans',sans-serif;background:rgba(18,122,110,.08);color:#127a6e;border-radius:999px;padding:.25rem .65rem;font-weight:700;font-size:.875rem}
    .ss-arabic,[dir=rtl]{font-family:'SentiScope Arabic','DM Sans',sans-serif!important;direction:rtl;text-align:right}
    textarea{font-family:'DM Sans','SentiScope Arabic',sans-serif!important;line-height:1.7!important}
    [data-testid="stDataFrame"]{border:1px solid var(--ss-line);border-radius:10px;overflow:hidden}
    [data-testid="stCaption"]{font-size:.875rem!important}
    [data-testid="stAlert"]{border-radius:12px}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]){background:rgba(18,122,110,.08)!important;border:1px solid rgba(18,122,110,.16);border-radius:12px}
    [data-testid="stAlertContentInfo"],[data-testid="stAlertContentInfo"] *{color:#0d2b2e!important}
    [data-testid="stMetric"]{background:#fff;border:1px solid var(--ss-line);padding:1rem;border-radius:12px}
    .st-key-dataset_kpis [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:last-child [data-testid="stMetricValue"]{font-size:1.25rem!important;white-space:nowrap!important;overflow:visible!important;text-overflow:clip!important}
    .stButton>button{border-radius:9px;font-weight:600;min-height:2.6rem}
    .stButton>button[kind="primary"],.stButton>button[kind="primary"] *{background:#127a6e;border-color:#127a6e;color:#ffffff!important}
    .stButton>button[kind="primary"]:disabled,.stButton>button[kind="primary"]:disabled *{background:#56696d;border-color:#56696d;color:#ffffff!important}
    hr{border-color:var(--ss-line)}
    .stPageLink a{color:var(--ss-teal)}
    :root{color-scheme:light;accent-color:#127a6e}
    [data-testid="stSidebarNav"]{display:none!important}
    [data-testid="stSidebarUserContent"]{padding-top:1.6rem}
    [data-testid="stHeader"]{background:transparent!important}
    [data-testid="stHeader"] *{color:var(--ss-ink)!important}
    [data-testid="stVerticalBlock"]{gap:1.1rem}
    [data-testid="stWidgetLabel"] p{font-size:.9rem;font-weight:600;margin-bottom:.15rem}
    [data-baseweb="textarea"],[data-baseweb="input"],[data-baseweb="select"]>div{background:#ffffff!important;border:1px solid var(--ss-line)!important;border-radius:12px!important;transition:border-color .15s,box-shadow .15s}
    [data-baseweb="textarea"]{min-height:9.5rem}
    [data-baseweb="textarea"] textarea,[data-baseweb="input"] input{background:#ffffff!important;color:var(--ss-ink)!important;padding:.85rem 1rem!important}
    [data-baseweb="select"]>div{min-height:2.9rem;padding-left:.35rem}
    [data-baseweb="textarea"]:focus-within,[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within{border-color:var(--ss-teal)!important;box-shadow:0 0 0 3px rgba(18,122,110,.14)}
    textarea::placeholder,input::placeholder{color:#8a9da0!important;opacity:1}
    [data-baseweb="tag"]{background:rgba(18,122,110,.12)!important;border-radius:8px!important;padding:.1rem .35rem}
    [data-baseweb="tag"] *{color:var(--ss-teal)!important;font-weight:600}
    [data-baseweb="popover"] [data-baseweb="menu"],[data-baseweb="popover"] ul{background:#ffffff!important;border:1px solid var(--ss-line);border-radius:12px}
    [data-baseweb="popover"] li:hover,[data-baseweb="popover"] li[aria-selected="true"]{background:rgba(18,122,110,.08)!important}
    .stButton>button[kind="secondary"],.stButton>button[kind="secondary"] *{background:#ffffff;color:var(--ss-ink)!important}
    .stButton>button[kind="secondary"]{border:1px solid var(--ss-line);padding:.5rem 1rem;transition:border-color .15s,box-shadow .15s}
    .stButton>button[kind="secondary"]:hover{border-color:var(--ss-teal);box-shadow:0 4px 14px rgba(18,122,110,.12)}
    .stButton>button[kind="primary"]{padding:.5rem 1.4rem;box-shadow:0 6px 16px rgba(18,122,110,.22)}
    [data-testid="stFileUploaderDropzone"]{background:#f4faf9!important;border:1.5px dashed rgba(18,122,110,.4)!important;border-radius:14px!important;padding:1.6rem 1.4rem!important}
    [data-testid="stFileUploaderDropzone"] *{color:var(--ss-ink)!important}
    [data-testid="stFileUploaderDropzone"] small{color:var(--ss-muted)!important}
    [data-testid="stFileUploaderDropzone"] button{background:#ffffff!important;border:1px solid var(--ss-line)!important;border-radius:9px!important}
    [data-testid="stExpander"]{background:#ffffff;border:1px solid var(--ss-line);border-radius:12px;overflow:hidden}
    [data-testid="stExpander"] details{border:none!important}
    .stPageLink a{padding:.55rem .8rem;border-radius:10px;font-weight:500;text-decoration:none}
    .stPageLink a:hover{background:rgba(18,122,110,.08)}
    .stPageLink a[aria-current="page"]{background:rgba(18,122,110,.13);font-weight:700}
    .ss-panel,.ss-card,[data-testid="stMetric"]{transition:box-shadow .15s,border-color .15s}
    .ss-card:hover{border-color:rgba(18,122,110,.35)}
    @media(max-width:640px){[data-testid="stHorizontalBlock"]:has(.ss-card){flex-direction:column}.block-container{padding:2rem 1rem 2rem}h1{font-size:1.9rem!important}.ss-card{min-height:0}}
    </style>""", unsafe_allow_html=True)


def _sync_api_key() -> None:
    """Keep the credential only in the current Streamlit session."""
    entered = st.session_state.get("byok_input", "")
    if entered:
        st.session_state.byok_key = entered
    else:
        st.session_state.pop("byok_key", None)


def _clear_api_key() -> None:
    """Clear both the active credential and its password-widget state."""
    st.session_state.pop("byok_key", None)
    st.session_state.pop("byok_input", None)
    st.session_state["byok_visible"] = False


def apply_rtl_text_area(label: str, rtl: bool) -> None:
    """Set a specific Streamlit text area direction from its current content."""
    direction = "rtl" if rtl else "ltr"
    alignment = "right" if rtl else "left"
    font_family = "'SentiScope Arabic','DM Sans',sans-serif" if rtl else "'DM Sans','SentiScope Arabic',sans-serif"
    st.markdown(
        f"<style>[data-testid='stTextArea'] textarea[aria-label='{html.escape(label)}']"
        f"{{direction:{direction};text-align:{alignment};font-family:{font_family}!important}}</style>",
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render app identity, page links, BYOK controls, and session history."""
    with st.sidebar:
        st.markdown("<div style='font-size:1.45rem;font-weight:700;letter-spacing:-.06em;color:#0d2b2e'>◉ SentiScope</div><div style='font-size:.875rem;color:#56696d;margin:.2rem 0 1rem'>Review intelligence</div>", unsafe_allow_html=True)
        st.page_link("app.py", label="Overview")
        st.page_link("pages/1_Analyze.py", label="Analyze")
        st.page_link("pages/2_Dataset.py", label="Dataset")
        st.page_link("pages/3_Compare.py", label="Compare models")
        st.divider()
        with st.expander("Use my own API key", expanded=bool(st.session_state.get("byok_key"))):
            provider = st.selectbox("Provider", ["OpenAI", "Anthropic", "Google"], key="byok_provider")
            default_models = {"OpenAI": "gpt-4o-mini", "Anthropic": "claude-3-5-haiku-latest", "Google": "gemini-2.0-flash"}
            st.text_input("Model name", value=default_models[provider], key="byok_model")
            show_key = st.checkbox("Show API key", key="byok_visible")
            st.text_input("API key", type="default" if show_key else "password", key="byok_input", max_chars=512, placeholder="Paste your key", on_change=_sync_api_key)
            if st.session_state.get("byok_key"):
                st.caption("Key set for this session")
                st.button("Remove key", use_container_width=True, on_click=_clear_api_key)
            else:
                st.caption("Key not set")
            st.caption("Your key stays in this session and is never stored.")
        st.divider()
        st.markdown("**Recent analyses**")
        history = st.session_state.get("history", [])
        if history:
            for index, item in enumerate(history[:10]):
                label = f"{item['label'].title()} · {item['text'][:25]}{'…' if len(item['text']) > 25 else ''}"
                if st.button(label, key=f"history_{index}", use_container_width=True):
                    st.session_state.analyze_text = item["text"]
                    st.switch_page("pages/1_Analyze.py")
        else:
            st.caption("Your last ten single-review analyses will appear here.")
        st.divider()
        st.markdown("<div style='font-size:.875rem'>EN · <span lang='ar' dir='rtl' class='ss-arabic'>العربية</span> | Models load only when selected</div>", unsafe_allow_html=True)


def filtered_models(language: str, allow_llm: bool = False) -> list[dict[str, str]]:
    """Select supported model options based on detected or selected language."""
    normalized = language if language in {"en", "ar"} else "en"
    models = []
    for model in available_models():
        if model["family"] == "llm":
            if allow_llm:
                models.append(model)
        elif model["language"] == normalized:
            models.append(model)
    return models


def model_select(label: str, language: str, key: str, *, multi: bool = False) -> Any:
    """Render a language-filtered model selector and show demo status."""
    models = filtered_models(language, bool(st.session_state.get("byok_key")))
    groups = {"classical": "Classical ML", "transformer": "Transformers", "llm": "LLM"}
    options = {f"{groups[model['family']]} · {model['name']} · {model['speed']}": model["id"] for model in models}
    if multi:
        labels = st.multiselect(label, list(options), default=list(options)[:2], key=key, max_selections=4)
        return [options[item] for item in labels]
    selected = st.selectbox(label, list(options), key=key)
    model_id = options[selected]
    if model_id.startswith("en-"):
        st.caption("English inference API · binary sentiment · no demo fallback")
    elif MODEL_SPECS[model_id]["family"] == "classical" and not is_model_available(model_id):
        st.caption("Demo mode · add a trained model file to enable local inference")
    elif MODEL_SPECS[model_id]["family"] == "transformer":
        st.caption("Transformer weights load on demand; unavailable weights use demo mode.")
    return model_id


def badge(label: str, language: str | None = None) -> str:
    """Return an escaped sentiment or language badge as HTML."""
    if language is not None:
        shown = {"en": "EN", "ar": "AR", "mixed": "Mixed", "unknown": "Unknown"}.get(language, language.upper())
        return f"<span class='ss-language'>{html.escape(shown)}</span>"
    color = SENTIMENT_COLORS.get(label, SENTIMENT_COLORS["neutral"])
    return f"<span class='ss-badge' style='background:{color}18;color:{color}'>{html.escape(label.title())}</span>"


def apply_rtl_dataframe(has_arabic: bool, key: str) -> None:
    """Right-align one scoped dataframe when its visible rows contain Arabic."""
    if has_arabic:
        safe_key = re.sub(r"[^a-zA-Z0-9_-]", "", key)
        st.markdown(
            f"<style>.st-key-{safe_key} [data-testid='stDataFrame'] [role='grid']{{direction:rtl;text-align:right}}</style>",
            unsafe_allow_html=True,
        )


def is_arabic(text: str) -> bool:
    """Whether the input contains Arabic script, including mixed-language text."""
    return any(chr(0x0600) <= char <= chr(0x06FF) or chr(0x0750) <= char <= chr(0x077F) or chr(0x08A0) <= char <= chr(0x08FF) for char in text)
