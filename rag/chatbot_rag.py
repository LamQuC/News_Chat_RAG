# rag_chatbot.py
import os
import sys
import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from pymongo import MongoClient
from datetime import datetime
import uuid

# ==============================
# 1. Load environment + Gemini configuration
# ==============================
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ==============================
# 2. MongoDB connection
# ==============================
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
client = MongoClient(MONGO_URI)
db = client["rag_chatbot"]
chat_col = db["chat_history"]

# ==============================
# 3. Gemini model (default: 2.0-flash)
# ==============================
def get_model(model_id):
    try:
        model = genai.GenerativeModel(model_id)
        print(f"Using model: {model_id}")
        return model
    except Exception as exc:
        print(f"Model '{model_id}' not found: {exc}")
        print("Available models:")
        try:
            for m in genai.list_models():
                print(" -", getattr(m, "name", m))
        except Exception as le:
            print("Could not list models:", le)
        sys.exit(1)

model_id = os.getenv("GEMINI_MODEL", "models/gemini-2.0-flash")
model = get_model(model_id)

# ==============================
# 4. Load FAISS index and text data
# ==============================
INDEX_PATH = "vector_store/vnexpress_faiss.index"
TEXTS_PATH = "vector_store/vnexpress_texts.npy"

print("Loading FAISS index and text data...")
index = faiss.read_index(INDEX_PATH)
texts = np.load(TEXTS_PATH, allow_pickle=True)

# ==============================
# 5. Embedding model
# ==============================
embed_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# ==============================
# 6. Retrieve context from FAISS
# ==============================
def retrieve_context(query, k=3):
    query_vec = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vec, k)
    return [texts[i] for i in indices[0]]

# ==============================
# 7. Chat history (MongoDB)
# ==============================
def load_chat_history(session_id):
    """Return chat history from MongoDB."""
    history_docs = chat_col.find({"session_id": session_id}).sort("timestamp", 1)
    return [(doc["user_message"], doc["bot_response"]) for doc in history_docs]

def save_chat(session_id, user_msg, bot_msg):
    """Save chat message to MongoDB."""
    chat_col.insert_one({
        "session_id": session_id,
        "user_message": user_msg,
        "bot_response": bot_msg,
        "timestamp": datetime.utcnow()
    })

# ==============================
# 8. Generate answer using Gemini
# ==============================
def generate_answer(query, context_list, chat_history):
    context = "\n\n".join(context_list)
    history = "\n".join([f"User: {q}\nBot: {a}" for q, a in chat_history[-3:]])  # last 3 exchanges

    prompt = (
        f"This is a conversation between a user and a chatbot. "
        f"Use the provided news context to answer the question.\n\n"
        f"Recent chat history:\n{history}\n\n"
        f"Context:\n{context}\n\n"
        f"New question: {query}\n\n"
        f"Answer concisely and naturally in Vietnamese."
    )

    response = model.generate_content(prompt)
    return response.text.strip()

# ==============================
# 9. CLI chat loop
# ==============================
if __name__ == "__main__":
    print("\nRAG Chatbot (Gemini 2.0-flash + VNExpress + MongoDB)\nType 'exit' to quit.\n")

    session_id = input("Enter session_id (or press Enter to create a new one): ").strip()
    if not session_id:
        session_id = str(uuid.uuid4())[:8]
        print(f"New session created: {session_id}")

    chat_history = load_chat_history(session_id)
    if chat_history:
        print(f"Loaded {len(chat_history)} previous chat records.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if query.lower() in ["exit", "quit"]:
            print("\nGoodbye.")
            break

        docs = retrieve_context(query)
        answer = generate_answer(query, docs, chat_history)
        chat_history.append((query, answer))
        save_chat(session_id, query, answer)

        print("\nBot:", answer)
        print("-" * 80)
