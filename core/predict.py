"""Shared inference logic for single reviews, batches, and model comparisons."""
from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
import pandas as pd

from core.llm import classify_with_key
from core.models import MODEL_SPECS, is_model_available, load_classical_model, load_transformer
from core.preprocess import detect_language, preprocess, words

LABELS = ("positive", "neutral", "negative")


def _normalize_label(value: Any) -> str | None:
    """Map common classifier labels to the app's three sentiment labels."""
    label = str(value).strip().lower()
    if label in {"0", "negative", "neg", "label_0", "1 star", "2 star", "2 stars"} or "neg" in label:
        return "negative"
    if label in {"1", "neutral", "neu", "label_1", "3 star", "3 stars"} or "neu" in label:
        return "neutral"
    if label in {"2", "positive", "pos", "label_2", "4 star", "4 stars", "5 star", "5 stars"} or "pos" in label:
        return "positive"
    return None


def _normalize_language(value: Any) -> str:
    """Normalize common language-column values to the app's supported codes."""
    language = str(value).strip().lower()
    if language in {"ar", "arabic", "العربية", "عربي"} or language.startswith("ar-"):
        return "ar"
    if language in {"en", "english"} or language.startswith("en-"):
        return "en"
    return "auto"


def _classical_probabilities(model: Any, sample: str, predicted: Any) -> dict[str, float]:
    """Align estimator probabilities or decision scores to the app labels."""
    classes = list(getattr(model, "classes_", LABELS))
    binary_numeric = len(classes) == 2 and {str(value) for value in classes} == {"0", "1"}
    if hasattr(model, "predict_proba"):
        raw = np.asarray(model.predict_proba([sample])[0], dtype=float)
    elif hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function([sample]), dtype=float).reshape(-1)
        if len(classes) == 2 and raw.size == 1:
            raw = np.array([-raw[0], raw[0]])
        if raw.size != len(classes):
            raw = np.array([])
        else:
            raw = np.exp(raw - np.max(raw))
            raw /= raw.sum()
    else:
        raw = np.array([])
    probabilities = {name: 0.0 for name in LABELS}
    if raw.size:
        for class_name, probability in zip(classes, raw):
            label = {"0": "negative", "1": "positive"}.get(str(class_name)) if binary_numeric else _normalize_label(class_name)
            if label:
                probabilities[label] += float(probability)
    if sum(probabilities.values()) == 0:
        label = ({"0": "negative", "1": "positive"}.get(str(predicted)) if binary_numeric else _normalize_label(predicted)) or "neutral"
        probabilities[label] = 1.0
    return probabilities


def _sentiment_lexicons() -> tuple[set[str], set[str]]:
    positive = {"love", "like", "great", "excellent", "perfect", "amazing", "recommend", "good", "wonderful", "happy", "delight", "رائع", "ممتاز", "ممتازه", "جيد", "جميل", "احب"}
    negative = {"bad", "broken", "poor", "waste", "terrible", "awful", "horrible", "worst", "hate", "disappoint", "defective", "late", "refund", "سيء", "سيئ", "رديء", "مخيب", "مشكل", "ضعيف"}
    return positive, negative


def _demo_probabilities(text: str, model_id: str) -> dict[str, float]:
    """Produce transparent, deterministic demo probabilities from lexical cues."""
    del model_id
    positive_words, negative_words = _sentiment_lexicons()
    language = "ar" if detect_language(text) == "ar" else "en"
    tokens = set(words(text, language))
    score = 1.1 * (len(tokens & positive_words) - len(tokens & negative_words))
    surface_tokens = set(re.findall("[a-z]+(?:['’][a-z]+)?", text.lower()))
    if surface_tokens & {"not", "never", "no", "isn't", "wasn't", "don't", "didn't"} or tokens & {"لا", "ليس", "لم", "لست"}:
        score *= -1
    neutral_score = 1.05 if score == 0 else 0.2
    raw = np.exp(np.array([score, neutral_score, -score]))
    raw /= raw.sum()
    return dict(zip(LABELS, raw.round(4).tolist()))


def _token_scores(text: str, language: str, label: str) -> list[dict[str, float | str]]:
    """Return transparent lexical cue strengths for the review highlight."""
    tokens = words(text, language if language in {"ar", "en"} else "en")[:12]
    positive_words, negative_words = _sentiment_lexicons()
    target_words, opposing_words = (positive_words, negative_words) if label == "positive" else (negative_words, positive_words) if label == "negative" else (set(), positive_words | negative_words)
    scores = [{"token": token, "score": 0.92 if token in target_words else 0.24 if token in opposing_words else 0.48} for token in tokens]
    return sorted(scores, key=lambda item: item["score"], reverse=True)[:7]


def predict(text: str, model_id: str, language: str = "auto", credentials: dict[str, str] | None = None) -> dict[str, Any]:
    """Predict sentiment and return a normalized, backend-independent result."""
    started = time.perf_counter()
    detected = detect_language(text)
    spec = MODEL_SPECS.get(model_id)
    chosen_language = language if language in {"en", "ar"} else (detected if detected in {"en", "ar"} else spec["language"] if spec and spec["language"] in {"en", "ar"} else "en")
    if spec is None:
        raise ValueError("Select a valid model.")
    if model_id.startswith("en-"):
        import os
        import requests
        url = os.environ.get("SENTISCOPE_API_URL", "http://127.0.0.1:8000")
        response = requests.post(url + "/predict", json={"text": text, "model_id": model_id}, timeout=600)
        response.raise_for_status()
        result = response.json()
        result["language"] = detected
        result["token_scores"] = _token_scores(text, "en", result["label"])
        return result
    if spec["family"] == "llm":
        if not credentials or not credentials.get("key"):
            raise ValueError("Add an API key in the sidebar to use LLM (BYOK).")
        result = classify_with_key(text, credentials["provider"], credentials["model"], credentials["key"])
        probs = {label: (result["confidence"] if label == result["label"] else (1 - result["confidence"]) / 2) for label in LABELS}
        demo = False
        confidence_basis = "Provider-reported confidence"
    else:
        model = None
        try:
            if spec["family"] == "classical":
                model = load_classical_model(model_id)
                if model is not None:
                    sample = preprocess(text, chosen_language, "classical")
                    predicted = model.predict([sample])[0]
                    probs = _classical_probabilities(model, sample, predicted)
            else:
                model = load_transformer(model_id)
                if model is not None:
                    raw = model(preprocess(text, chosen_language, "transformer"), truncation=True, top_k=None)
                    if raw and isinstance(raw[0], list):
                        raw = raw[0]
                    probs = {item: 0.0 for item in LABELS}
                    for prediction in raw:
                        raw_label = str(prediction["label"]).strip().lower()
                        if model_id == "ar-arabert":
                            label_map = {"label_0": "positive", "label_1": "negative", "label_2": "neutral"}
                            mapped = label_map.get(raw_label, _normalize_label(raw_label))
                        else:
                            mapped = _normalize_label(raw_label)
                        if mapped:
                            probs[mapped] += min(max(float(prediction["score"]), 0.0), 1.0)
                    if sum(probs.values()) == 0:
                        raise ValueError("The selected classifier did not return recognizable sentiment labels.")
        except Exception:
            model = None
        demo = model is None
        if demo:
            probs = _demo_probabilities(text, model_id)
            confidence_basis = "Demo estimate"
        else:
            total = sum(probs.values()) or 1
            probs = {label: float(probs.get(label, 0)) / total for label in LABELS}
            confidence_basis = "Model probability" if spec["family"] == "transformer" or hasattr(model, "predict_proba") else "Normalized decision score" if hasattr(model, "decision_function") else "Predicted class"
        result = {"label": max(probs, key=probs.get), "confidence": max(probs.values())}
    if "probs" not in locals():
        probs = {label: (result["confidence"] if label == result["label"] else (1 - result["confidence"]) / 2) for label in LABELS}
    label = result["label"]
    scores = _token_scores(text, chosen_language, label)
    return {"text": text, "language": detected, "model_language": chosen_language, "label": label, "confidence": float(result["confidence"]), "confidence_basis": confidence_basis, "probabilities": probs, "token_scores": scores, "latency_ms": round((time.perf_counter() - started) * 1000, 1), "model_id": model_id, "model_name": spec["name"], "demo": demo}


def csv_safe_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy safe to open in spreadsheet apps without formula execution."""
    safe = frame.copy()
    for column in safe.select_dtypes(include=["object", "string"]).columns:
        safe[column] = safe[column].map(lambda value: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value)
    return safe


def _canonical_label_value(value: Any) -> str:
    """Normalize numeric class values such as 0.0 and 1.0 from spreadsheets."""
    if pd.isna(value):
        return ""
    try:
        numeric = float(value)
        if np.isfinite(numeric) and numeric.is_integer():
            return str(int(numeric))
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower()


def analyze_dataframe(frame: pd.DataFrame, text_column: str, model_id: str, label_column: str | None = None, language_column: str | None = None, max_rows: int = 1000, credentials: dict[str, str] | None = None, progress_callback: Any = None) -> pd.DataFrame:
    """Analyze selected rows, route bilingual reviews, and preserve source columns."""
    selected = frame.head(max_rows).copy()
    selected["__sentiscope_text"] = selected[text_column].fillna("").astype(str).str.strip()
    selected = selected[selected["__sentiscope_text"].ne("")]
    truth_values = {_canonical_label_value(value) for value in selected[label_column].dropna().unique()} if label_column else set()
    binary_numeric_truth = truth_values == {"0", "1"}
    transformer_pairs = {"en-bert": "ar-arbert", "en-roberta": "ar-marbert", "ar-arbert": "en-bert", "ar-marbert": "en-roberta", "ar-arabert": "en-roberta"}
    results = []
    for index, row in enumerate(selected.to_dict(orient="records")):
        text = row["__sentiscope_text"]
        language = _normalize_language(row.get(language_column, "auto")) if language_column else "auto"
        target_language = language if language in {"en", "ar"} else detect_language(text)
        row_model_id = model_id
        selected_spec = MODEL_SPECS.get(model_id, {})
        if target_language in {"en", "ar"} and selected_spec.get("family") == "classical":
            paired_id = f"{target_language}-{model_id.split('-', 1)[1]}"
            if paired_id in MODEL_SPECS:
                row_model_id = paired_id
        elif target_language in {"en", "ar"} and selected_spec.get("family") == "transformer" and target_language != selected_spec.get("language"):
            row_model_id = transformer_pairs.get(model_id, model_id)
        result = predict(text, row_model_id, language, credentials)
        if target_language in {"en", "ar"}:
            result["language"] = target_language
        true_value = row.get(label_column, "") if label_column else ""
        if label_column and pd.notna(true_value):
            canonical_true = _canonical_label_value(true_value)
            normalized_true = {"0": "negative", "1": "positive"}.get(canonical_true) if binary_numeric_truth else _normalize_label(canonical_true)
            result["true_label"] = normalized_true or ""
        else:
            result["true_label"] = ""
        result["word_count"] = len(words(text, result["language"] if result["language"] in {"ar", "en"} else "en"))
        result.update({f"input_{str(column)}": value for column, value in row.items() if not str(column).startswith("__")})
        results.append(result)
        if progress_callback:
            progress_callback((index + 1) / max(1, len(selected)))
    if results:
        return pd.DataFrame(results)
    return pd.DataFrame(columns=["text", "language", "label", "confidence", "probabilities", "token_scores", "latency_ms", "model_id", "model_name", "demo", "true_label", "word_count"])
