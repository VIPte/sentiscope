# SentiScope integration
Use Python 3.11 (Windows). Extract the ZIP, open a terminal in the extracted SentiScope_Integrated directory.
```
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
Start two terminals with the same activated environment:
```
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
```
python -m streamlit run app.py
```
Alternatively run `run.bat` from the activated environment. Open http://localhost:8501. API docs: http://127.0.0.1:8000/docs.
Choose English and a model. The four fitted TF-IDF pipelines are included. BERT and RoBERTa download their original sentiment checkpoints on first use (internet and several GB disk required). CPU is default with the pinned requirements. The notebook and actual metrics, cleaned datasets and prediction CSVs are included. Embedding arrays were not in the uploaded archive; the API can generate a new review embedding by setting embedding=true for a transformer. No training occurs on startup.
English requests use HTTP via core/predict.py; backend/main.py applies notebook cleaning and performs inference. English errors are not replaced by demo predictions. Arabic and BYOK retain original behavior and are not validated by the English benchmark. Neutral is not an English model class. Token highlights remain original lexical heuristics, not learned explanations. SVM displayed score is not calibrated. Dataset inference sends one request per review; large uploads may be slow. Benchmark page reads saved offline metrics.
Testing: Python syntax checked, API health/metrics and four classical single-review predictions passed in available environment (sklearn 1.8.0, version warnings). Target requirements pin sklearn 1.6.1 as recorded in artifacts. Streamlit and transformer dependencies were unavailable in the test environment, so full browser and transformer runtime tests remain to be done. Original bundled font file omitted; browser fallback applies.
