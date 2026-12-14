"""Model registry with lazy, cached model loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_SPECS: dict[str, dict[str, Any]] = {}
for language, prefix in (("en", "en"), ("ar", "ar")):
    for slug, name in (("svm", "SVM"), ("logistic", "Logistic Regression"), ("knn", "KNN"), ("xgboost", "XGBoost")):
        MODEL_SPECS[f"{prefix}-{slug}"] = {"name": name, "language": language, "family": "classical", "loader": f"{prefix}-{slug}.joblib", "speed": "Fast"}
for model_id, name, language in (("en-bert", "BERT", "en"), ("en-roberta", "RoBERTa", "en"), ("ar-arbert", "AraBERT", "ar"), ("ar-marbert", "MARBERT", "ar"), ("ar-arabert", "CamelBERT", "ar")):
    MODEL_SPECS[model_id] = {"name": name, "language": language, "family": "transformer", "loader": None, "speed": "Accurate"}
MODEL_SPECS["llm"] = {"name": "LLM (BYOK)", "language": "any", "family": "llm", "loader": None, "speed": "Requires API key"}


def available_models() -> list[dict[str, str]]:
    """Return public model metadata without exposing loader internals."""
    return [{"id": key, "name": value["name"], "language": value["language"], "family": value["family"], "speed": value["speed"]} for key, value in MODEL_SPECS.items()]


@st.cache_resource(show_spinner=False)
def load_classical_model(model_id: str) -> Any | None:
    """Load a trained joblib pipeline on demand; missing files activate demo mode."""
    spec = MODEL_SPECS.get(model_id)
    if not spec or spec["family"] != "classical":
        return None
    path = MODEL_DIR / str(spec["loader"])
    if not path.is_file():
        return None
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_transformer(model_id: str) -> Any | None:
    """Lazily load a Hugging Face text-classification pipeline when configured."""
    names = {"en-bert": "nlptown/bert-base-multilingual-uncased-sentiment", "en-roberta": "cardiffnlp/twitter-roberta-base-sentiment-latest", "ar-arbert": "randsalem/arabic-sentiment-compass-arabert", "ar-marbert": "Ammar-alhaj-ali/arabic-MARBERT-sentiment", "ar-arabert": "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment"}
    if model_id not in names:
        return None
    try:
        from transformers import pipeline
        return pipeline("sentiment-analysis", model=names[model_id], device=-1)
    except Exception:
        return None


def is_model_available(model_id: str) -> bool:
    """Return whether local model assets are present, without loading them."""
    if model_id.startswith("en-"):
        return True  # served by the English inference API
    spec = MODEL_SPECS.get(model_id)
    return bool(spec and spec["family"] == "classical" and (MODEL_DIR / str(spec["loader"])).is_file())
