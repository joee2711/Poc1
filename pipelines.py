import requests


import streamlit as st
if "HF_TOKEN" in st.secrets:
    HF_TOKEN = st.secrets["HF_TOKEN"]
    LLM_URL = st.secrets["LLM_URL"]
    LLM_MODEL = st.secrets["LLM_MODEL"]
else:
    from config import HF_TOKEN, LLM_URL, LLM_MODEL
from vector_store import InMemoryVectorStore

class RAGPipelineBase:
    def __init__(self, vector_store: InMemoryVectorStore, token=HF_TOKEN, endpoint=LLM_URL, model=LLM_MODEL):
        self.vector_store = vector_store
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }
        self.endpoint = endpoint
        self.model = model

    def _call_llm(self, prompt: str, system_message: str = "You are a helpful assistant.") -> str:
        """
        Helper method to call the DeepSeek LLM via Hugging Face Router.
        """
        payload = {
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ],
            "model": self.model,
            "temperature": 0.1,
            "stream": False
        }
        try:
            response = requests.post(self.endpoint, headers=self.headers, json=payload, timeout=20)
            response.raise_for_status()
            return response.json()['choices'][0]['message']['content'].strip()
        except Exception as e:
            print(f"Error calling LLM: {e}")
            raise


class SingleHopPipeline(RAGPipelineBase):
    def run(self, query: str) -> dict:
        """
        Executes single-hop retrieval and direct question answering.
        """
        # Step 1: Retrieve documents
        retrieved = self.vector_store.query(query, k=2)
        context_docs = [r["document"] for r in retrieved]
        context_str = "\n".join(f"- {doc}" for doc in context_docs)

        # Step 2: Format prompt and call LLM
        prompt = (
            f"Context documents:\n{context_str}\n\n"
            f"Query: {query}\n\n"
            "Answer the query accurately based ONLY on the context documents. If the context does not contain "
            "enough information, state that clearly."
        )
        
        answer = self._call_llm(prompt)
        
        return {
            "answer": answer,
            "retrieved_documents": context_docs
        }


class MultiHopPipeline(RAGPipelineBase):
    def run(self, query: str) -> dict:
        """
        Executes multi-hop retrieval (reasoning, sub-query generation, second retrieval, and synthesis).
        """
        # Step 1: Hop 1 Retrieval
        hop1_retrieved = self.vector_store.query(query, k=2)
        hop1_docs = [r["document"] for r in hop1_retrieved]
        hop1_context = "\n".join(f"- {doc}" for doc in hop1_docs)

        # Step 2: Generate Sub-query for Hop 2
        sub_query_prompt = (
            f"Original Query: {query}\n\n"
            f"So far, we have retrieved the following initial context:\n{hop1_context}\n\n"
            "Based on the original query and the retrieved context, identify what crucial information is "
            "still missing to fully answer the query. Write a specific, concise search query (1 sentence max) "
            "to retrieve this missing information from a vector database.\n\n"
            "Respond ONLY with the search query text. Do not write any conversational intro, explanation, or quotes."
        )
        
        sub_query = self._call_llm(
            sub_query_prompt, 
            system_message="You are a RAG query expansion agent. Output only the query."
        )

        # Step 3: Hop 2 Retrieval using the generated sub-query
        hop2_retrieved = self.vector_store.query(sub_query, k=2)
        hop2_docs = [r["document"] for r in hop2_retrieved]

        # Step 4: Synthesize context (combine docs, remove duplicates)
        combined_docs = list(dict.fromkeys(hop1_docs + hop2_docs))
        synthesis_context = "\n".join(f"- {doc}" for doc in combined_docs)

        # Step 5: Generate final answer
        synthesis_prompt = (
            f"Synthesized Context:\n{synthesis_context}\n\n"
            f"Query: {query}\n\n"
            "Answer the query by synthesizing facts across the context documents. Be precise, make logical links, "
            "and cite specific details from the context."
        )
        
        answer = self._call_llm(
            synthesis_prompt,
            system_message="You are a reasoning assistant that synthesizes answers from multiple documents."
        )

        return {
            "answer": answer,
            "sub_query": sub_query,
            "hop1_documents": hop1_docs,
            "hop2_documents": hop2_docs,
            "synthesized_documents": combined_docs
        }
