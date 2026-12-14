"""Single-review sentiment analysis page."""
from __future__ import annotations

import html

import streamlit as st

from core.predict import predict
from core.preprocess import detect_language
from core.ui import apply_global_styles, apply_rtl_text_area, badge, is_arabic, model_select, render_sidebar
from core.viz import probability_chart

apply_global_styles()
render_sidebar()

st.markdown("<div class='ss-eyebrow'>SINGLE REVIEW</div>", unsafe_allow_html=True)
st.title("Analyze a review")
st.write("A clear read on the customer voice, in English or Arabic.")

def _clear_analysis_input() -> None:
    """Reset the review input and its current prediction before rerunning."""
    st.session_state.analyze_text = ""
    st.session_state.analysis_result = None
    st.session_state.analysis_signature = None


EXAMPLES = {
    "English": "The packaging was beautiful and delivery arrived early. The product feels premium, works perfectly, and I would absolutely recommend it.",
    "Arabic": "المنتج رائع جدا وجودته ممتازة. وصل بسرعة والتغليف جميل، أنصح بشرائه بكل تأكيد.",
}

left, right = st.columns([1.35, 0.9], gap="large")
with left:
    if "analyze_text" not in st.session_state:
        st.session_state.analyze_text = ""
    text = st.text_area("Product review", key="analyze_text", height=220, max_chars=5000, placeholder="Paste a product review in English or Arabic…", help="Up to 5,000 characters. Arabic is detected automatically and shown right-to-left in results.")
    apply_rtl_text_area("Product review", is_arabic(text))
    sample_cols = st.columns(2)
    for column, (name, sample) in zip(sample_cols, EXAMPLES.items()):
        with column:
            st.button(f"Try {name}", key=f"example_{name}", use_container_width=True, on_click=lambda value=sample: setattr(st.session_state, "analyze_text", value))
    detected = detect_language(text) if text.strip() else "unknown"
    lang_options = {"Auto-detect": "auto", "English": "en", "Arabic": "ar"}
    language_label = st.selectbox("Language", list(lang_options), index=0, key="analyze_language")
    selected_language = lang_options[language_label]
    active_language = detected if selected_language == "auto" else selected_language
    st.markdown(f"Detected language: {badge(detected, detected)}", unsafe_allow_html=True)
    model_id = model_select("Model", active_language, f"analyze_model_{active_language}")
    current_signature = (text.strip(), model_id, selected_language, st.session_state.get("byok_provider"), st.session_state.get("byok_model"))
    button_cols = st.columns([1, 1, 2])
    with button_cols[0]:
        run = st.button("Analyze review", type="primary", use_container_width=True, disabled=not text.strip())
    with button_cols[1]:
        st.button("Clear", use_container_width=True, on_click=_clear_analysis_input)
    if run:
        credentials = None
        if st.session_state.get("byok_key"):
            credentials = {"key": st.session_state.byok_key, "provider": st.session_state.byok_provider, "model": st.session_state.byok_model}
        try:
            with st.spinner("Reading the review…"):
                result = predict(text.strip(), model_id, selected_language, credentials)
            st.session_state.analysis_result = result
            st.session_state.analysis_signature = current_signature
            st.session_state.history = [result] + [item for item in st.session_state.get("history", []) if item.get("text") != result["text"]]
            st.session_state.history = st.session_state.history[:10]
            st.rerun()
        except Exception:
            st.error("Could not analyze this review. Check that the FastAPI backend is running on port 8000, or verify the selected provider/API key.")

with right:
    result = st.session_state.get("analysis_result")
    if result and st.session_state.get("analysis_signature") == current_signature:
        st.markdown("### Prediction")
        if result.get("demo"):
            st.info("Demo mode · model weights were unavailable, so this is an illustrative prediction.")
        text_dir = "rtl" if is_arabic(result["text"]) else "ltr"
        st.markdown(f"<div class='ss-panel' dir='{text_dir}'>{badge(result['label'])}<div style='margin-top:.8rem;font-size:1.2rem;font-weight:650'>{html.escape(result['text'][:180])}</div></div>", unsafe_allow_html=True)
        st.markdown(f"**Confidence** · {result['confidence']:.0%}")
        st.progress(result["confidence"])
        st.plotly_chart(probability_chart(result["probabilities"]), use_container_width=True, config={"displayModeBar": False})
        st.caption(f"Class scores · {result['confidence_basis']}. Normalized SVM scores are not calibrated probabilities.")
        metrics = st.columns(2)
        metrics[0].metric("Inference", f"{result['latency_ms']:.1f} ms")
        metrics[1].metric("Language", {"en": "English", "ar": "Arabic", "mixed": "Mixed", "unknown": "Unknown"}.get(result["language"], "Unknown"))
        st.caption(f"Model · {result['model_name']}")
        if result.get("model_language") in {"en", "ar"} and result["model_language"] != result["language"]:
            st.caption(f"Model language · {'English' if result['model_language'] == 'en' else 'Arabic'}")
        if result.get("token_scores"):
            st.markdown("**Keyword cues**")
            st.caption("Lexical highlights are heuristic cues, not a causal explanation of model internals.")
            fragments = []
            for token in result["token_scores"]:
                opacity = min(.8, float(token["score"]))
                fragments.append(f"<span style='background:rgba(40,109,101,{opacity:.2f});padding:.12rem .28rem;border-radius:4px'>{html.escape(str(token['token']))}</span>")
            st.markdown(" ".join(fragments), unsafe_allow_html=True)
    else:
        st.markdown("<div class='ss-panel'><div class='ss-eyebrow'>YOUR RESULT</div><h3>Ready when you are</h3><p style='color:#6d7f7c'>Your prediction, class probabilities, and model details will appear here.</p></div>", unsafe_allow_html=True)
        st.caption("Tip: include the details that matter — fit, delivery, durability, or value.")
