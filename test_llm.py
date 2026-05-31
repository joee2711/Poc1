import os, json, sys
import requests

# Load configuration – try Streamlit secrets first (works when run via Streamlit), fallback to config file
try:
    import streamlit as st
    HF_TOKEN = st.secrets.get("HF_TOKEN")
    LLM_URL = st.secrets.get("LLM_URL")
    LLM_MODEL = st.secrets.get("LLM_MODEL")
except Exception:
    # Fallback to local config module
    from config import HF_TOKEN, LLM_URL, LLM_MODEL

if not HF_TOKEN:
    print("Error: HF_TOKEN not set. Provide it via Streamlit secrets or config.py.")
    sys.exit(1)

# Simple test prompt
prompt = "Explain the difference between supervised and unsupervised learning in one sentence."
payload = {
    "model": LLM_MODEL,
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0.0,
    "max_tokens": 200,
    "stream": False,
}
headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}

try:
    response = requests.post(LLM_URL, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"].strip()
    print("✅ LLM response received:")
    print(content)
except Exception as e:
    print(f"❌ Failed to call LLM: {e}")
    sys.exit(1)
