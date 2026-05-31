# test_llm_v2.py
"""Test script using huggingface_hub InferenceClient.
Sends a simple chat message to a public chat model and prints the result.
"""
import os
from huggingface_hub import InferenceClient

# HF token (optional for public models)
HF_TOKEN = os.getenv("HF_TOKEN")

# Public chat‑capable model
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

try:
    response = client.chat_completion(
        messages=[{"role": "user", "content": "Hello"}],
        max_new_tokens=10,
        temperature=0.7,
    )
    print("✅ Success! Model response:")
    print(response)
except Exception as e:
    print("Error during request:")
    print(e)
