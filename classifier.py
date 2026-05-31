import json
import re
import requests
import streamlit as st
if "HF_TOKEN" in st.secrets:
    HF_TOKEN = st.secrets["HF_TOKEN"]
    LLM_URL = st.secrets["LLM_URL"]
    LLM_MODEL = st.secrets["LLM_MODEL"]
else:
    from config import HF_TOKEN, LLM_URL, LLM_MODEL

class QueryClassifier:
    def __init__(self, token=HF_TOKEN, endpoint=LLM_URL, model=LLM_MODEL):
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }
        self.endpoint = endpoint
        self.model = model

    def classify(self, query: str) -> dict:
        """
        Classifies query complexity as either 'single_hop' or 'multi_hop'.
        Returns a dictionary: {"complexity": str, "confidence": float, "reasoning": str}
        """
        system_prompt = (
            "You are an expert query routing assistant in a Retrieval-Augmented Generation (RAG) system.\n"
            "Your task is to analyze an incoming user query and classify its complexity to determine the retrieval strategy:\n\n"
            "1. 'single_hop': Simple factual lookups, definitions, or questions that can be answered directly by retrieving "
            "a single document or fact. (e.g. 'Who is the CEO of Acme?', 'What is the capital of France?', 'How much did Acme pay for BetaTech?')\n"
            "2. 'multi_hop': Complex queries that require connecting multiple distinct concepts, comparative analysis, causal reasoning, "
            "or synthesizing facts across different documents to form an answer. (e.g. 'How did Acme's acquisition of BetaTech affect product adoption?', "
            "'Compare the leadership structure of Acme and BetaTech', 'What is the background of BetaTech's founder?')\n\n"
            "You must respond ONLY with a valid JSON object matching this schema:\n"
            "{\n"
            "  \"complexity\": \"single_hop\" | \"multi_hop\",\n"
            "  \"confidence\": <float between 0.0 and 1.0>,\n"
            "  \"reasoning\": \"<brief 1-sentence explanation of your routing decision>\"\n"
            "}\n"
            "Do not include any other markdown formatting, code block markers, conversational filler, or text outside the JSON."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Query: {query}"}
        ]

        payload = {
            "messages": messages,
            "model": self.model,
            "temperature": 0.0,  # Use low temperature for consistent classification
            "stream": False
        }

        try:
            response = requests.post(self.endpoint, headers=self.headers, json=payload, timeout=15)
            response.raise_for_status()
            
            raw_content = response.json()['choices'][0]['message']['content'].strip()
            
            # Clean potential markdown code blocks if the model ignored instructions and wrapped JSON in ```json ... ```
            cleaned_content = raw_content
            if cleaned_content.startswith("```"):
                # Use regex to extract whatever is inside the code blocks
                json_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned_content, re.DOTALL)
                if json_match:
                    cleaned_content = json_match.group(1).strip()
            
            result = json.loads(cleaned_content)
            
            # Basic schema validation/coercion
            if "complexity" not in result or result["complexity"] not in ["single_hop", "multi_hop"]:
                result["complexity"] = "multi_hop"  # Safe default fallback
            if "confidence" not in result:
                result["confidence"] = 0.5
            else:
                result["confidence"] = float(result["confidence"])
            if "reasoning" not in result:
                result["reasoning"] = "Fallback classification due to missing field."
                
            return result
            
        except Exception as e:
            print(f"Error during query classification: {e}")
            # Fallback safe default: multi-hop with low confidence
            return {
                "complexity": "multi_hop",
                "confidence": 0.5,
                "reasoning": f"Fallback triggered due to error: {str(e)}"
            }
