"""Batch analysis and interactive dataset dashboard."""
from __future__ import annotations

import hashlib
import io
from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, f1_score

from core.predict import analyze_dataframe, csv_safe_dataframe
from core.preprocess import detect_language, words
from core.ui import apply_global_styles, apply_rtl_dataframe, is_arabic, model_select, render_sidebar
from core.viz import COLORS, confusion_matrix, length_histogram, render_wordcloud, sentiment_donut, term_chart

apply_global_styles()
render_sidebar()

st.markdown("<div class='ss-eyebrow'>BATCH ANALYSIS</div>", unsafe_allow_html=True)
st.title("Explore a dataset")
st.write("Upload customer feedback and surface the patterns hidden across reviews.")

uploaded = st.file_uploader("Drop a CSV or Excel file", type=["csv", "xlsx"], help="Maximum file size: 10 MB")
if uploaded is None and st.session_state.get("dataset_upload_signature") is not None:
    st.session_state.dataset_upload_signature = None
    st.session_state.dataset_result = None
    st.session_state.dataset_model = None
    st.session_state.dataset_true_labels = False
if uploaded and uploaded.size > 10 * 1024 * 1024:
    st.error("This file is larger than 10 MB. Choose a smaller file.")
    st.session_state.dataset_upload_signature = None
    st.session_state.dataset_result = None
    st.session_state.dataset_model = None
    st.session_state.dataset_analysis_signature = None
    uploaded = None
if uploaded:
    try:
        raw = uploaded.getvalue()
        signature = f"{uploaded.name}:{hashlib.sha256(raw).hexdigest()}"
        if st.session_state.get("dataset_upload_signature") != signature:
            st.session_state.dataset_upload_signature = signature
            st.session_state.dataset_result = None
            st.session_state.dataset_model = None
            st.session_state.dataset_true_labels = False
        source = pd.read_csv(io.BytesIO(raw)) if uploaded.name.lower().endswith(".csv") else pd.read_excel(io.BytesIO(raw), engine="openpyxl")
        if source.empty:
            st.error("The uploaded file has no rows.")
            source = None
        else:
            st.markdown("#### File preview · first 10 rows")
            with st.container(key="dataset_preview_table"):
                preview_has_arabic = any(is_arabic(str(value)) for value in source.head(10).to_numpy().flat if pd.notna(value))
                apply_rtl_dataframe(preview_has_arabic, "dataset_preview_table")
                st.dataframe(source.head(10), use_container_width=True, hide_index=True)
            columns = list(source.columns)
            if not columns:
                st.error("File has no columns.")
            else:
                c1, c2, c3 = st.columns(3)
                with c1:
                    text_col = st.selectbox("Review text column", columns)
                with c2:
                    label_choice = st.selectbox("True-label column (optional)", ["— None —", *columns])
                with c3:
                    language_choice = st.selectbox("Language column (optional)", ["— Auto-detect —", *columns])
                sample_texts = source[text_col].dropna().astype(str).head(100)
                sample_languages = {detect_language(value) for value in sample_texts}
                language = "ar" if sample_languages == {"ar"} else "en" if sample_languages == {"en"} else "mixed"
                if language == "mixed":
                    model_language = st.selectbox("Model language", ["English", "Arabic"])
                    language = "ar" if model_language == "Arabic" else "en"
                model_id = model_select("Primary model", language, f"dataset_model_{language}")
                if len(sample_languages) > 1:
                    st.caption("For bilingual files, a matching English or Arabic classifier is selected for each review.")
                max_rows = st.number_input("Maximum reviews to analyze", min_value=1, max_value=100000, value=1000, step=100)
                review_count = int(source.head(int(max_rows))[text_col].fillna("").astype(str).str.strip().ne("").sum())
                analysis_signature = (st.session_state.get("dataset_upload_signature"), str(text_col), str(label_choice), str(language_choice), model_id, int(max_rows))
                if st.session_state.get("dataset_analysis_signature") != analysis_signature:
                    st.session_state.dataset_result = None
                    st.session_state.dataset_analysis_signature = analysis_signature
                if review_count == 0:
                    st.info("No non-empty reviews are available in the selected rows.")
                confirm_large_batch = True
                if model_id == "llm" and review_count > 1000:
                    st.warning("Each review sends a separate request with your API key. Larger batches may incur provider charges.")
                    confirm_large_batch = st.checkbox("I understand and want to analyze this large LLM batch", key="confirm_large_llm_batch")
                run = st.button("Run analysis", type="primary", disabled=review_count == 0 or not confirm_large_batch)
                if run:
                    progress = st.progress(0, text="Preparing your analysis…")
                    credentials = None
                    if st.session_state.get("byok_key"):
                        credentials = {"key": st.session_state.byok_key, "provider": st.session_state.byok_provider, "model": st.session_state.byok_model}
                    try:
                        with st.spinner("Analyzing reviews…"):
                            result = analyze_dataframe(source, text_col, model_id, label_choice if label_choice != "— None —" else None, language_choice if language_choice != "— Auto-detect —" else None, int(max_rows), credentials, lambda value: progress.progress(value, text=f"Analyzed {int(value * review_count)} of {review_count} reviews"))
                        st.session_state.dataset_result = result
                        st.session_state.dataset_true_labels = bool(label_choice != "— None —" and "true_label" in result and result["true_label"].astype(str).str.strip().ne("").any())
                        if result.empty:
                            st.warning("No non-empty reviews were available to analyze.")
                        else:
                            st.rerun()
                    except Exception:
                        progress.empty()
                        st.error("Could not analyze this dataset. Check that the FastAPI backend is running on port 8000, or verify the selected provider/API key.")
    except Exception as exc:
        st.error(f"Could not read this file. Check the file format and try again. Details: {exc}")


def _top_terms(frame: pd.DataFrame, sentiment: str, language: str | None = None) -> list[tuple[str, int]]:
    """Count non-stopword terms from the filtered sentiment rows."""
    counts: Counter[str] = Counter()
    selected = frame[frame["label"] == sentiment]
    if language:
        selected = selected[selected["language"].isin([language, "mixed"])]
    for row in selected.itertuples():
        text = str(row.text)
        if language == "ar":
            counts.update(token for token in words(text, "ar") if is_arabic(token))
        elif language == "en":
            counts.update(token for token in words(text, "en") if not is_arabic(token))
        elif row.language == "mixed":
            counts.update(token for token in words(text, "en") if not is_arabic(token))
            counts.update(token for token in words(text, "ar") if is_arabic(token))
        else:
            row_language = row.language if row.language in {"en", "ar"} else "en"
            counts.update(words(text, row_language))
    return counts.most_common(10)


def _download_chart(fig: go.Figure, label: str, key: str) -> None:
    """Provide interactive HTML and static PNG exports for a chart."""
    html_data = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
    st.download_button(f"Download {label} · HTML", html_data, file_name=f"sentiscope-{key}.html", mime="text/html", key=f"html_{key}")
    try:
        png_data = fig.to_image(format="png", scale=2)
        st.download_button(f"Download {label} · PNG", png_data, file_name=f"sentiscope-{key}.png", mime="image/png", key=f"png_{key}")
    except Exception:
        st.caption("PNG export unavailable in this environment; HTML export is ready.")


result_frame = st.session_state.get("dataset_result")
if result_frame is not None and not result_frame.empty:
    st.divider()
    st.markdown("## Dashboard")
    with st.sidebar:
        st.markdown("### Dashboard filters")
        sentiment_filter = st.multiselect("Sentiment", ["positive", "neutral", "negative"], default=["positive", "neutral", "negative"])
        available_languages = sorted(result_frame["language"].dropna().unique().tolist())
        language_filter = st.multiselect("Language", available_languages, default=available_languages)
        confidence_range = st.slider("Confidence range", 0.0, 1.0, (0.0, 1.0), 0.01)
    filtered = result_frame[result_frame["label"].isin(sentiment_filter) & result_frame["language"].isin(language_filter) & result_frame["confidence"].between(confidence_range[0], confidence_range[1])].copy()
    total = len(filtered)
    counts = filtered["label"].value_counts(normalize=True) if total else pd.Series(dtype=float)
    avg_conf = filtered["confidence"].mean() if total else 0.0
    langs = filtered["language"].value_counts()
    with st.container(key="dataset_kpis"):
        kpis = st.columns(6, gap="small")
        kpis[0].metric("Reviews", f"{total:,}")
        kpis[1].metric("Positive", f"{counts.get('positive', 0):.0%}")
        kpis[2].metric("Neutral", f"{counts.get('neutral', 0):.0%}")
        kpis[3].metric("Negative", f"{counts.get('negative', 0):.0%}")
        kpis[4].metric("Avg. conf.", f"{avg_conf:.0%}")
        kpis[5].metric("Languages", f"{int(langs.get('en', 0))}EN/{int(langs.get('ar', 0))}AR")
    if int(langs.get("mixed", 0)):
        st.caption(f"Mixed-language reviews · {int(langs.get('mixed', 0))}")
    if filtered.empty:
        st.info("No reviews match these filters. Adjust the sidebar filters to see results.")
    else:
        row_one = st.columns(2, gap="large")
        with row_one[0]:
            st.markdown("#### Sentiment distribution")
            donut = sentiment_donut(filtered)
            st.plotly_chart(donut, use_container_width=True, config={"displayModeBar": False}, key="dataset_donut")
            _download_chart(donut, "sentiment chart", "sentiment")
        with row_one[1]:
            st.markdown("#### Review length")
            histogram = length_histogram(filtered)
            st.plotly_chart(histogram, use_container_width=True, config={"displayModeBar": False}, key="dataset_lengths")
            _download_chart(histogram, "length histogram", "lengths")
        st.markdown("#### Terms customers use")
        term_language = st.selectbox("Language for term analysis", ["All languages", "English", "Arabic"], key="terms_language")
        term_lang = {"English": "en", "Arabic": "ar"}.get(term_language)
        t1, t2, t3 = st.columns(3, gap="large")
        positive_terms = _top_terms(filtered, "positive", term_lang)
        neutral_terms = _top_terms(filtered, "neutral", term_lang)
        negative_terms = _top_terms(filtered, "negative", term_lang)
        with t1:
            positive_chart = term_chart(positive_terms, "Top positive terms", COLORS["positive"])
            st.plotly_chart(positive_chart, use_container_width=True, config={"displayModeBar": False}, key="positive_terms")
            _download_chart(positive_chart, "positive terms", "positive-terms")
        with t2:
            neutral_chart = term_chart(neutral_terms, "Top neutral terms", COLORS["neutral"])
            st.plotly_chart(neutral_chart, use_container_width=True, config={"displayModeBar": False}, key="neutral_terms")
            _download_chart(neutral_chart, "neutral terms", "neutral-terms")
        with t3:
            negative_chart = term_chart(negative_terms, "Top negative terms", COLORS["negative"])
            st.plotly_chart(negative_chart, use_container_width=True, config={"displayModeBar": False}, key="negative_terms")
            _download_chart(negative_chart, "negative terms", "negative-terms")
        st.markdown("#### Word cloud")
        all_terms = Counter(dict(positive_terms)) + Counter(dict(neutral_terms)) + Counter(dict(negative_terms))
        term_cloud = render_wordcloud(all_terms.most_common(24))
        if term_cloud is not None:
            st.image(term_cloud, caption="Larger words appear more frequently in the filtered reviews.", use_container_width=True)
            cloud_bytes = io.BytesIO()
            term_cloud.save(cloud_bytes, format="PNG")
            st.download_button("Download word cloud · PNG", cloud_bytes.getvalue(), file_name="sentiscope-wordcloud.png", mime="image/png")
        else:
            st.info("No frequent terms are available for the current filters.")
        has_true = bool(st.session_state.get("dataset_true_labels")) and "true_label" in filtered and filtered["true_label"].astype(str).str.strip().ne("").any()
        if has_true:
            valid = filtered[filtered["true_label"].isin(["positive", "neutral", "negative"])].copy()
            if not valid.empty:
                true_counts = valid["true_label"].value_counts().reindex(["positive", "neutral", "negative"], fill_value=0)
                pred_counts = valid["label"].value_counts().reindex(["positive", "neutral", "negative"], fill_value=0)
                grouped = go.Figure()
                grouped.add_bar(name="True", x=true_counts.index, y=true_counts.values, marker_color="#286d65")
                grouped.add_bar(name="Predicted", x=pred_counts.index, y=pred_counts.values, marker_color="#6d7f7c")
                grouped.update_layout(template="plotly_white", barmode="group", title="True vs predicted labels", height=320, margin=dict(l=8, r=8, t=40, b=8))
                st.plotly_chart(grouped, use_container_width=True, config={"displayModeBar": False})
                _download_chart(grouped, "label comparison", "label-comparison")
                matrix = confusion_matrix(valid["true_label"].tolist(), valid["label"].tolist())
                metric_columns = st.columns([1, 1.5], gap="large")
                with metric_columns[0]:
                    st.markdown("#### Confusion matrix")
                    st.plotly_chart(matrix, use_container_width=True, config={"displayModeBar": False})
                    _download_chart(matrix, "confusion matrix", "confusion-matrix")
                with metric_columns[1]:
                    st.markdown("#### Classification metrics")
                    accuracy = accuracy_score(valid["true_label"], valid["label"])
                    macro_f1 = f1_score(valid["true_label"], valid["label"], labels=["positive", "neutral", "negative"], average="macro", zero_division=0)
                    st.metric("Accuracy", f"{accuracy:.1%}")
                    st.metric("Macro F1", f"{macro_f1:.1%}")
                    report = classification_report(valid["true_label"], valid["label"], labels=["positive", "neutral", "negative"], output_dict=True, zero_division=0)
                    report_frame = pd.DataFrame([{ "Class": label.title(), "Precision": report[label]["precision"], "Recall": report[label]["recall"], "F1": report[label]["f1-score"]} for label in ["positive", "neutral", "negative"]])
                    st.dataframe(report_frame.style.format({"Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.1%}"}), hide_index=True, use_container_width=True)
        score_basis = ", ".join(sorted(filtered["confidence_basis"].dropna().unique().tolist())) if not filtered.empty else "No score yet"
        st.caption(f"Score basis in view · {score_basis}. SVM decision scores are normalized, not calibrated.")
        st.markdown("#### Review results")
        search = st.text_input("Search reviews", placeholder="Search review text…")
        visible = filtered if not search else filtered[filtered["text"].astype(str).str.contains(search, case=False, regex=False)]
        table = visible[["text", "language", "label", "confidence"]].rename(columns={"text": "Review", "language": "Language", "label": "Predicted", "confidence": "Confidence"}).copy()
        with st.container(key="dataset_result_table"):
            apply_rtl_dataframe(any(is_arabic(str(value)) for value in visible["text"]), "dataset_result_table")
            st.dataframe(table, column_config={"Confidence": st.column_config.NumberColumn("Confidence", format="percent")}, use_container_width=True, hide_index=True, height=420)
        st.caption("Use the table headers to sort. Arabic review text is preserved in right-to-left script.")
        st.download_button("Download filtered results · CSV", csv_safe_dataframe(visible).to_csv(index=False).encode("utf-8-sig"), file_name="sentiscope-results.csv", mime="text/csv", type="primary")
        if visible["demo"].any():
            st.info("Demo mode · one or more selected predictions used simulated results because trained model files were unavailable.")
elif uploaded is None:
    st.markdown("<div class='ss-panel'><h3>Start with a review file</h3><p style='color:#6d7f7c'>Upload a CSV or Excel workbook to map your review text, choose a model, and build a filterable dashboard.</p></div>", unsafe_allow_html=True)
