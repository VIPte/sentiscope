"""Side-by-side model comparison page."""
from __future__ import annotations

import streamlit as st

from core.predict import predict
from core.preprocess import detect_language
from core.ui import apply_global_styles, apply_rtl_text_area, badge, is_arabic, model_select, render_sidebar
from core.viz import comparison_chart

apply_global_styles()
render_sidebar()

st.markdown("<div class='ss-eyebrow'>MODEL EVALUATION</div>", unsafe_allow_html=True)
st.title("Compare models")
st.write("Run the same review through multiple models and see where they agree.")
text = st.text_area("Review to compare", height=170, max_chars=5000, placeholder="Paste a product review in English or Arabic…", key="compare_text")
apply_rtl_text_area("Review to compare", is_arabic(text))
detected_language = detect_language(text) if text.strip() else "en"
language_options = {"Auto-detect": "auto", "English": "en", "Arabic": "ar"}
language_label = st.selectbox("Language", list(language_options), key="compare_language")
selected_language = language_options[language_label]
language = detected_language if selected_language == "auto" else selected_language
model_ids = model_select("Choose 2–4 models", language, f"compare_models_{language}", multi=True)
comparison_signature = (text.strip(), tuple(model_ids), selected_language, st.session_state.get("byok_provider"), st.session_state.get("byok_model"))
if len(model_ids) < 2:
    st.caption("Select at least two models to compare.")
if len(model_ids) > 4:
    st.warning("Choose no more than four models.")
run = st.button("Compare predictions", type="primary", disabled=not text.strip() or not 2 <= len(model_ids) <= 4)
if run:
    credentials = None
    if st.session_state.get("byok_key"):
        credentials = {"key": st.session_state.byok_key, "provider": st.session_state.byok_provider, "model": st.session_state.byok_model}
    results = []
    try:
        progress = st.progress(0, text="Comparing models…")
        for index, model_id in enumerate(model_ids):
            results.append(predict(text.strip(), model_id, selected_language, credentials))
            progress.progress((index + 1) / len(model_ids), text=f"Compared {index + 1} of {len(model_ids)}")
        progress.empty()
        st.session_state.compare_results = results
        st.session_state.compare_signature = comparison_signature
    except Exception:
        st.error("Comparison could not be completed. Check that the FastAPI backend is running on port 8000, or verify the selected provider/API key.")

results = st.session_state.get("compare_results", [])
if results and st.session_state.get("compare_signature") == comparison_signature:
    labels = {item["label"] for item in results}
    if len(labels) > 1:
        st.warning("Models disagree on this review. Compare confidence and class probabilities before drawing a conclusion.")
    else:
        st.success(f"All {len(results)} models agree: {next(iter(labels)).title()}.")
    columns = st.columns(len(results), gap="medium")
    for column, item in zip(columns, results):
        with column:
            st.markdown(f"<div class='ss-panel'><div style='font-weight:650'>{item['model_name']}</div><div style='margin:.7rem 0'>{badge(item['label'])}</div><div style='font-size:1.55rem;font-weight:700'>{item['confidence']:.0%}</div><div style='font-size:.85rem;color:#6d7f7c'>{item['confidence_basis']} · {item['latency_ms']:.1f} ms</div></div>", unsafe_allow_html=True)
            if item.get("demo"):
                st.caption("Demo prediction")
    st.markdown("### Probability by sentiment")
    st.plotly_chart(comparison_chart(results), use_container_width=True, config={"displayModeBar": False})
    st.caption("Higher class probability indicates stronger model support for that sentiment.")
else:
    st.markdown("<div class='ss-panel'><h3>One review, multiple perspectives</h3><p style='color:#6d7f7c'>Select two or more models, then compare their predicted labels, confidence, and probability distributions.</p></div>", unsafe_allow_html=True)
