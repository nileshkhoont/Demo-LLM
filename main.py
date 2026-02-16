import os
import subprocess
import sys
from ingest import ingest_data

def main():
    print("Welcome to the Firm Attendance RAG System!")
    
    # 1. Check for .env
    if not os.path.exists(".env"):
        print("Error: .env file not found. Please create one with your MONGO_URI.")
        return

    # 2. Check for Index
    if not os.path.exists("faiss_index.bin"):
        print("Index not found. Starting ingestion process...")
        try:
            ingest_data()
            print("Ingestion complete.")
        except Exception as e:
            print(f"Error during ingestion: {e}")
            return
    else:
        print("Index found. Skipping ingestion.")
        choice = input("Do you want to re-ingest data? (y/n): ")
        if choice.lower() == 'y':
             try:
                ingest_data()
                print("Ingestion complete.")
             except Exception as e:
                print(f"Error during ingestion: {e}")
                return

    # 3. Launch Streamlit App
    print("Launching Streamlit UI...")
    try:
        subprocess.run(["streamlit", "run", "app.py"], check=True)
    except KeyboardInterrupt:
        print("\nStopping application...")

if __name__ == "__main__":
    main()
