# SentiScope

A bilingual English + Arabic product-review sentiment analysis app built with Streamlit. It includes single-review analysis, batch dataset exploration, model comparisons, session-only BYOK model access, and an offline demo mode when trained model files are absent.

## Run locally

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed by Streamlit. The app runs in demo mode without model files. Add trained scikit-learn pipelines as `models/{en|ar}-{svm|logistic|knn|xgboost}.joblib`; each must support `predict`, and optionally `predict_proba`. Transformer assets are loaded lazily from Hugging Face on first selection and may require significant memory and network access.

## API keys

Open **Use my own API key** in the sidebar. Keys remain in Streamlit session state, are not written to disk or cache, and are sent only to the selected provider when using LLM (BYOK). Use trusted deployments only when entering a key.

## Deploy

### Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Create an app in Streamlit Community Cloud and set the main file path to `app.py`.
3. Set the Python version to 3.10 or newer and install from `requirements.txt`.
4. For transformer inference, plan for model download size, cold starts, and available RAM. No secrets are required for demo mode.

### Hugging Face Spaces

1. Create a Space with the **Streamlit** SDK.
2. Add the project files and `requirements.txt`.
3. Use `app.py` as the entry point. Configure optional deployment secrets only if future provider integrations require them; BYOK keys are entered per session in the app.

## Project layout

- `app.py`: wide-layout app shell, page config, and sidebar navigation.
- `pages/`: Analyze, Dataset, and Compare screens.
- `core/predict.py`: shared inference and batch orchestration.
- `core/models.py`: model registry and lazy cached loaders.
- `core/preprocess.py`: language detection, normalization, and tokenization.
- `core/llm.py`: session-key provider adapters and strict JSON parsing.
- `core/viz.py`: Plotly chart builders.
- `core/ui.py`: shared styles, sidebar, selectors, and badges.
- `static/fonts/`: bundled Noto Sans Arabic font (SIL Open Font License; see `OFL.txt`).

## Trained models

Place scikit-learn joblib pipeline files in `models/` using the names shown above. Pipelines should be trained for their language and should return `positive`, `neutral`, or `negative` labels. Avoid loading joblib files from untrusted sources. Transformer models are loaded lazily from their configured Hugging Face model IDs.

## Overview

![image link](https://github.com/VIPte/sentiscope/blob/adf5e460a2f426a58cce713664929e4032757104/images/image.png)
