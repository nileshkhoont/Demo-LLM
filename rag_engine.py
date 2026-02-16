import faiss
import pickle
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
import os

# Configuration
EMBEDDING_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
INDEX_FILE = 'faiss_index.bin'
METADATA_FILE = 'metadata.pkl'
MODEL_NAME = "llama3.2:1b"

class RAGEngine:
    def __init__(self):
        print("Loading RAG Engine...")
        if not os.path.exists(INDEX_FILE) or not os.path.exists(METADATA_FILE):
             raise FileNotFoundError("Index files not found. Please run ingest.py first.")
        
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = faiss.read_index(INDEX_FILE)
        with open(METADATA_FILE, 'rb') as f:
            self.documents, self.metadatas = pickle.load(f)
        print("RAG Engine loaded successfully.")

    def retrieve(self, query, k=40):
        query_embedding = self.embedding_model.encode([query])
        D, I = self.index.search(np.array(query_embedding).astype('float32'), k)
        
        results = []
        for idx in I[0]:
            if idx != -1:
                results.append(self.documents[idx])
        return results

    def query(self, user_query):
        context_docs = self.retrieve(user_query)
        context = "\n".join(context_docs)
        
        from datetime import datetime
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        system_prompt = f"""You are an intelligent AI assistant for a business firm.
The current date and time is: {current_time}
Your task is to answer user queries comprehensively using strictly the provided context.

CRITICAL RULES:
1. ANSWER ONLY FROM THE CONTEXT. Do not use outside knowledge.
2. If the answer is not in the context, YOU MUST SAY: "I don't have enough information to answer that based on the provided records."
3. DO NOT GUESS or make up user details, IDs, or statuses.
4. If asked about a specific user and their record is not in the context, verify the name spelling or ID in the context before answering.
5. FORMAT YOUR ANSWER AS A COHERENT PARAGRAPH. Do not use bullet points or fragmented sentences unless listing specific data items. Ensure all sentences are grammatically correct and complete.

- The context contains raw database records (Users, Attendance, Leaves).
- Synthesize the information to answer complex questions (e.g., "who has most leaves", "attendance status for [User]").
- Be helpful, professional, and conversational.
"""

        user_prompt = f"""Context:
{context}

Question: {user_query}
"""

        response = ollama.chat(model=MODEL_NAME, messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ], options={'temperature': 0})
        
        return response['message']['content'], context_docs


