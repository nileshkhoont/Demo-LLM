import streamlit as st
from rag_engine import RAGEngine
import os

st.set_page_config(page_title="MOVYA Attendance LLM", layout="wide")

st.title("MOVYA Attendance LLM 🤖")

# Initialize RAG Engine
@st.cache_resource
def load_rag_engine():
    if not os.path.exists('faiss_index.bin'):
        st.error("Index not found! Please run `ingest.py` first to populate the database.")
        return None
    return RAGEngine()

rag = load_rag_engine()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask about attendance, users, or leaves..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    if rag:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response, context = rag.query(prompt)
                    st.markdown(response)
                    with st.expander("View Retrieved Context"):
                        for doc in context:
                            st.write(f"- {doc}")
                    
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.error("RAG Engine is not initialized. Check if ingest.py has been run.")
