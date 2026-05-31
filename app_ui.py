import os
import sys
sys.path.append(os.path.dirname(__file__))

import streamlit as st
from vector_store import InMemoryVectorStore
from classifier import QueryClassifier
from pipelines import SingleHopPipeline, MultiHopPipeline
from pdf_parser import extract_text_from_pdf, chunk_text

if "HF_TOKEN" in st.secrets:
    HF_TOKEN = st.secrets["HF_TOKEN"]
    LLM_URL = st.secrets["LLM_URL"]
    LLM_MODEL = st.secrets["LLM_MODEL"]
else:
    from config import HF_TOKEN, LLM_URL, LLM_MODEL

# Ensure token is present
if not HF_TOKEN:
    st.error("Hugging Face token (HF_TOKEN) not set. Add it to Streamlit secrets.")

if "SINGLE_HOP_THRESHOLD" in st.secrets:
    SINGLE_HOP_THRESHOLD = float(st.secrets["SINGLE_HOP_THRESHOLD"])
else:
    from config import SINGLE_HOP_THRESHOLD

# --- Initialize session state ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = InMemoryVectorStore()
if "classifier" not in st.session_state:
    st.session_state.classifier = QueryClassifier()
if "single_hop_pipeline" not in st.session_state:
    st.session_state.single_hop_pipeline = SingleHopPipeline(st.session_state.vector_store)
if "multi_hop_pipeline" not in st.session_state:
    st.session_state.multi_hop_pipeline = MultiHopPipeline(st.session_state.vector_store)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False

st.set_page_config(page_title="Query‑Adaptive RAG UI", layout="centered")
st.title("📚 Query‑Adaptive RAG Demo")
st.markdown(
    "Ask questions to a PDF document. The system classifies the query and routes it to a fast single‑hop pipeline or a reasoning‑heavy multi‑hop pipeline."
)

# Sidebar for PDF upload
with st.sidebar:
    st.header("📄 PDF Upload")
    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_pdf is not None:
        # Save to a temporary location
        temp_path = f"./tmp_{uploaded_pdf.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_pdf.getbuffer())
        try:
            with st.spinner("Extracting and indexing PDF…"):
                text = extract_text_from_pdf(temp_path)
                chunks = chunk_text(text, chunk_size=1000, overlap=200)
                st.session_state.vector_store.add_documents(chunks)
                st.session_state.pdf_loaded = True
                st.success(f"✅ PDF indexed – {len(chunks)} chunks ready.")
        except Exception as e:
            st.error(f"❌ Failed to process PDF: {e}")
        finally:
            # Clean up temporary file
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)
    else:
        st.info("Upload a PDF to start a knowledge base.")

# Main chat interface
st.subheader("💬 Chat")
if not st.session_state.pdf_loaded:
    st.info("🚦 Upload a PDF first to enable the chat.")
else:
    # Display previous conversation
    for entry in st.session_state.chat_history:
        if entry["role"] == "user":
            st.markdown(f"**You:** {entry["content"]}")
        else:
            st.markdown(f"**Bot:** {entry["content"]}")

    # Clear the input if flagged from previous answer
    if st.session_state.get("clear_query"):
        st.session_state["query_input"] = ""
        st.session_state.clear_query = False
    
    # Input box
    query = st.text_input("Your question", key="query_input")
    if st.button("Send") and query:
        # Record user message
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.spinner("Processing…"):
            # 1. Classification
            classification = st.session_state.classifier.classify(query)
            complexity = classification.get("complexity", "multi_hop")
            confidence = classification.get("confidence", 0.0)
            # 2. Routing & execution
            if (
                complexity == "single_hop"
                and confidence >= SINGLE_HOP_THRESHOLD
            ):
                result = st.session_state.single_hop_pipeline.run(query)
            else:
                result = st.session_state.multi_hop_pipeline.run(query)
            answer = result.get("answer", "[No answer returned]")
        # Record bot answer
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        # Set a flag to clear the input on the next rerun
        st.session_state.clear_query = True
        # Rerun UI to display new messages
        st.rerun()

st.sidebar.button("Reset Session", on_click=lambda: (st.session_state.clear(), st.rerun()))
