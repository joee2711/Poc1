# test_llm_openai_sdk.py
"""Test script that uses the OpenAI Python SDK to call a Hugging Face router endpoint.
The base URL, API key, and model name are taken from config.py (environment variables).
"""
import os
from openai import OpenAI

from config import HF_TOKEN
api_key = HF_TOKEN

# Base URL for the Hugging Face router (v1 API)
# Use the same base as LLM_URL but without the /chat/completions path
base_url = "https://router.huggingface.co/v1"

client = OpenAI(base_url=base_url, api_key=api_key)

completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4-Pro:fireworks-ai",
    messages=[
        {"role": "user", "content": "What is the capital of France?"}
    ]
)

# Print the assistant's reply
print(completion.choices[0].message.content)
