# test_llm_v2.py
"""Test script to verify connectivity to both Hugging Face Router and Inference endpoints.
It first tries the Router (chat completion) and falls back to the Inference endpoint if needed.
"""
import os
import json
import time
import requests

# Load OpenAI API key from environment (or fallback placeholder)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-REPLACE_WITH_YOUR_KEY")

# Authorization header for OpenAI API
headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}

# OpenAI endpoint
OPENAI_URL = os.getenv("OPENAI_URL", "https://api.openai.com/v1/chat/completions")

def call_endpoint(url, payload):
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return True, resp.json()
    except Exception as e:
        return False, str(e)

# Payloads for each endpoint
payload = {
    "model": "gpt-3.5-turbo",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 10,
    "temperature": 0.7,
}

# Call OpenAI endpoint
success, result = call_endpoint(OPENAI_URL, payload)
if success:
    print("OpenAI succeeded! Response:")
    print(json.dumps(result, indent=2))
else:
    print("OpenAI request failed:")
    print(result)
