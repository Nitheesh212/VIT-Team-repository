import os
import json
import pickle
import requests
import numpy as np
import faiss
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# --- Load API key ---
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# --- Streamlit UI Setup ---
st.set_page_config(page_title="⚖️ Better Call Advoca!", page_icon="⚖️")
st.title("⚖️ Better Call Advoca! – Legal Assistant")
st.write("Ask your legal questions below 👇")

# --- Paths ---
DATASET_DIR = "dataset"
INDEX_FILE = "faiss_index.bin"
EMB_FILE = "embeddings.npy"
DOC_FILE = "documents.pkl"
PROC_FILE = "processed_files.json"

# --- Load embedder ---
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# --- Initialize storage ---
if os.path.exists(PROC_FILE):
    with open(PROC_FILE, "r") as f:
        processed_files = json.load(f)
else:
    processed_files = {}

if os.path.exists(DOC_FILE):
    with open(DOC_FILE, "rb") as f:
        documents = pickle.load(f)
else:
    documents = []

if os.path.exists(EMB_FILE):
    embeddings = np.load(EMB_FILE)
else:
    embeddings = np.zeros((0, 384), dtype="float32")  # MiniLM has 384 dims

if os.path.exists(INDEX_FILE):
    faiss_index = faiss.read_index(INDEX_FILE)
else:
    faiss_index = faiss.IndexFlatL2(384)

# --- Process new files ---
new_data_added = False
for fname in os.listdir(DATASET_DIR):
    path = os.path.join(DATASET_DIR, fname)
    if fname not in processed_files and fname.endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            if lines:
                docs_emb = embedder.encode(lines).astype("float32")
                embeddings = np.vstack([embeddings, docs_emb])
                faiss_index.add(docs_emb)
                documents.extend(lines)
                processed_files[fname] = len(lines)
                new_data_added = True

# --- Save updated cache ---
if new_data_added:
    np.save(EMB_FILE, embeddings)
    faiss.write_index(faiss_index, INDEX_FILE)
    with open(DOC_FILE, "wb") as f:
        pickle.dump(documents, f)
    with open(PROC_FILE, "w") as f:
        json.dump(processed_files, f)

# --- Chat history ---
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Gemini Call ---
def call_gemini(question, context):
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    headers = {"Content-Type": "application/json", "X-Goog-Api-Key": GEMINI_API_KEY}

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "You are a helpful legal assistant called Better Call Advoca!.\n"
                            "Use the following retrieved legal cases/articles to answer the question.\n"
                            "Always include a disclaimer: 'This is not legal advice.'\n\n"
                            f"Retrieved context:\n{context}\n\n"
                            f"Question: {question}"
                        )
                    }
                ]
            }
        ]
    }

    resp = requests.post(url, headers=headers, json=payload)
    if resp.status_code == 200:
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    else:
        return f"⚠️ Error {resp.status_code}: {resp.text}"

# --- User input ---
if user_input := st.chat_input("Enter your legal question..."):
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Retrieve top 3 chunks
    query_vec = embedder.encode([user_input]).astype("float32")
    D, I = faiss_index.search(query_vec, k=3)
    retrieved_cases = [documents[i] for i in I[0]]
    retrieved_text = "\n\n".join(retrieved_cases)

    # Get Gemini answer
    answer = call_gemini(user_input, retrieved_text)

    # Save & display
    st.session_state["messages"].append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
