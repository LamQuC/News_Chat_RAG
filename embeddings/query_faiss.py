# embeddings/query_faiss.py
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# ------------------------------
# Load FAISS index and texts
# ------------------------------
try:
    index = faiss.read_index("vector_store/vnexpress_faiss.index")
    texts = np.load("vector_store/vnexpress_texts.npy", allow_pickle=True)
except Exception as e:
    print("Error loading FAISS or text data:", e)
    exit()

# ------------------------------
# Load embedding model
# ------------------------------
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# ------------------------------
# Query loop
# ------------------------------
while True:
    query = input("\nEnter your question (or type 'exit' to quit): ").strip()
    if query.lower() in ["exit", "quit"]:
        break

    query_vector = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vector, k=5)

    print("\nTop relevant articles:\n")
    for rank, idx in enumerate(indices[0]):
        print(f"{rank + 1}. {texts[idx][:200]}...")
    print("-" * 80)
