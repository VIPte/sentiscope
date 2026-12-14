import os
import requests
import pandas as pd
import streamlit as st
from core.ui import apply_global_styles
st.set_page_config(page_title="English model benchmark",layout="wide")
apply_global_styles()
st.title("English model benchmark")
st.caption("Offline evaluation on the notebook test dataset; not live request accuracy.")
try:
    r=requests.get(os.environ.get("SENTISCOPE_API_URL","http://127.0.0.1:8000")+"/metrics",timeout=10)
    r.raise_for_status()
    df=pd.DataFrame(r.json())
    st.dataframe(df,hide_index=True)
    st.bar_chart(df.set_index("Model")[["Accuracy","Macro F1","ROC-AUC"]])
except requests.RequestException as exc:
    st.error(f"Backend unavailable: {exc}")
