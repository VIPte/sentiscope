from pathlib import Path
from functools import lru_cache
from threading import RLock
import html, re, unicodedata, time
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ART = Path(__file__).resolve().parents[1] / "artifacts"
CLASSICAL = {"en-svm":"SVM", "en-logistic":"Logistic_Regression", "en-knn":"KNN", "en-xgboost":"XGBoost"}
TRANSFORMERS = {"en-bert":"textattack/bert-base-uncased-SST-2", "en-roberta":"siebert/sentiment-roberta-large-english"}
NAMES = {"en-svm":"SVM","en-logistic":"Logistic Regression","en-knn":"KNN","en-xgboost":"XGBoost","en-bert":"BERT","en-roberta":"RoBERTa"}
app = FastAPI(title="SentiScope English inference")
lock = RLock()

def clean_text(s):
    s=unicodedata.normalize("NFKC",html.unescape(str(s)))
    s=re.sub(r"<[^>]+>"," ",s)
    s=re.sub(r"https?://\\S+|www\\.\\S+"," URL ",s,flags=re.I)
    s=re.sub(r"\\b[\\w.+-]+@[\\w.-]+\\.[A-Za-z]{2,}\\b"," EMAIL ",s)
    return re.sub(r"\\s+"," ",s).strip()

@lru_cache(maxsize=4)
def classical(mid):
    import joblib
    return joblib.load(ART / (CLASSICAL[mid]+".joblib"))

@lru_cache(maxsize=1)
def transformer(mid):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    checkpoint=TRANSFORMERS[mid]
    device="cuda" if torch.cuda.is_available() else "cpu"
    tok=AutoTokenizer.from_pretrained(checkpoint)
    model=AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()
    return tok,model,device

class Request(BaseModel):
    text: str = Field(min_length=1,max_length=100000)
    model_id: str
    embedding: bool = False

def infer(req):
    start=time.perf_counter()
    mid=req.model_id
    text=clean_text(req.text)
    if not text: raise HTTPException(422,"Empty review after cleaning")
    if mid not in NAMES: raise HTTPException(400,"English model not supported")
    vector=None
    if mid in CLASSICAL:
        model=classical(mid)
        pred=int(model.predict([text])[0])
        if hasattr(model,"predict_proba"):
            p=float(model.predict_proba([text])[0,list(model.classes_).index(1)])
            basis="Model probability"
        else:
            margin=float(model.decision_function([text])[0])
            p=float(1/(1+np.exp(-np.clip(margin,-700,700))))
            basis="Normalized decision score (not probability)"
    else:
        import torch
        tok,model,device=transformer(mid)
        inputs=tok(text,truncation=True,max_length=256,return_tensors="pt").to(device)
        with torch.inference_mode():
            result=model(**inputs,output_hidden_states=req.embedding)
            probs=result.logits.float().softmax(dim=1)[0]
            p=float(probs[1].item())
            pred=int(probs.argmax().item())
            if req.embedding:
                h=result.hidden_states[-1].float()
                mask=inputs["attention_mask"].unsqueeze(-1)
                vector=((h*mask).sum(1)/mask.sum(1).clamp(min=1))[0].cpu().tolist()
        basis="Model probability"
    response={"text":req.text,"language":"en","model_language":"en","label":"positive" if pred else "negative","confidence":p if pred else 1-p,"confidence_basis":basis,"probabilities":{"positive":p,"negative":1-p,"neutral":0.0},"token_scores":[],"latency_ms":round((time.perf_counter()-start)*1000,1),"model_id":mid,"model_name":NAMES[mid],"demo":False}
    if vector is not None: response["embedding"]=vector
    return response

@app.get("/health")
def health(): return {"status":"ok"}

@app.get("/models")
def models(): return NAMES

@app.get("/metrics")
def metrics(): return pd.read_csv(ART/"final_model_comparison.csv").to_dict("records")

@app.post("/predict")
def predict(req: Request):
    with lock:
        try: return infer(req)
        except HTTPException: raise
        except Exception as exc: raise HTTPException(503, str(exc)) from exc
