# embeddings/build_faiss.py
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os

# ------------------------------
# MongoDB connection
# ------------------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["crawler"]
collection = db["vnexpress_articles"]

# ------------------------------
# Load data
# ------------------------------
docs = list(collection.find({}, {"title": 1, "description": 1, "content": 1, "_id": 0}))
if not docs:
    print("No documents found in MongoDB. Please run the crawler first.")
    exit()

texts = []
for doc in docs:
    text = f"{doc.get('title', '')} {doc.get('description', '')} {doc.get('content', '')}"
    texts.append(text.strip())

print(f"Loaded {len(texts)} documents from MongoDB.")

# ------------------------------
# Embedding generation
# ------------------------------
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

# ------------------------------
# FAISS Index building
# ------------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Create directory if not exist
os.makedirs("vector_store", exist_ok=True)
faiss.write_index(index, "vector_store/vnexpress_faiss.index")

# Save metadata (texts)
np.save("vector_store/vnexpress_texts.npy", np.array(texts, dtype=object))

print("FAISS index and texts saved successfully.")
print(f"FAISS index contains {index.ntotal} vectors.")