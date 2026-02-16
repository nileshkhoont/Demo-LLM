import json
from database import fetch_all_documents
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle

# Configuration
EMBEDDING_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
INDEX_FILE = 'faiss_index.bin'
METADATA_FILE = 'metadata.pkl'

def ingest_data():
    print("Fetching data from MongoDB...")
    data = fetch_all_documents()
    
    documents = []
    metadatas = []
    
    # Create User Map for Denormalization
    user_map = {str(u['_id']): u.get('name', 'Unknown') for u in data['users'] if '_id' in u}
    
    print("Processing users...")
    for user in data['users']:
        # Create a text representation of the user
        uid = str(user.get('_id', ''))
        text = f"User Record: Name: {user.get('name', 'Unknown')} | ID: {uid} | Email: {user.get('email', 'N/A')} | Role: {user.get('role', 'N/A')} | Designation: {user.get('designation', 'N/A')} | Profile: {user.get('profilePhoto', 'None')}"
        documents.append(text)
        metadatas.append({"source": "user", "data": user})

    print("Processing attendances...")
    for attendance in data['attendances']:
        uid = str(attendance.get('userId'))
        user_name = user_map.get(uid, "Unknown User")
        text = f"Attendance Record: User: {user_name} | Date: {attendance.get('date')} | Status: {attendance.get('status')} | Punch In: {attendance.get('punchIn')} | Punch Out: {attendance.get('punchOut')} | Location: {attendance.get('punchInLocation', {}).get('type', 'N/A')}"
        documents.append(text)
        metadatas.append({"source": "attendance", "data": attendance})

    print("Processing leaves...")
    for leave in data['leaves']:
        uid = str(leave.get('userId'))
        user_name = user_map.get(uid, "Unknown User")
        text = f"Leave Record: User: {user_name} | Type: {leave.get('leaveType')} | Start Date: {leave.get('startDate')} | End Date: {leave.get('endDate')} | Status: {leave.get('status')} | Reason: {leave.get('reason')} | Comment: {leave.get('comment', '')}"
        documents.append(text)
        metadatas.append({"source": "leave", "data": leave})

    print(f"Total documents to index: {len(documents)}")

    if not documents:
        print("No documents found to index.")
        return

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(documents)

    print("Creating FAISS index...")
    # Using IndexFlatL2 for simplicity. 
    # For better complex query handling, we rely on semantic search + large context.
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))

    print("Saving index and metadata...")
    faiss.write_index(index, INDEX_FILE)
    with open(METADATA_FILE, 'wb') as f:
        pickle.dump((documents, metadatas), f)
    
    print("Ingestion complete.")

if __name__ == "__main__":
    ingest_data()
