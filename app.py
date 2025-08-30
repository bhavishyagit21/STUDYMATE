import streamlit as st
import fitz  # PyMuPDF
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# Constants
UPLOAD_DIR = "uploaded_pdfs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
CHUNK_SIZE = 500

# Load model & embedder
@st.cache_resource
def load_models():
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    qa_model = pipeline("text2text-generation", model="google/flan-t5-base")
    return embedder, qa_model


# PDF text extractor
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# Chunk text
def chunk_text(text, size=CHUNK_SIZE):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

# Embed chunks
def embed_chunks(chunks):
    vectors = embedder.encode(chunks)
    return np.array(vectors)

# Build FAISS index
def build_faiss_index(vectors):
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    return index

# UI
st.title("📘 StudyMate")
st.subheader("AI-Powered PDF-Based Q&A System for Students")

uploaded_file = st.file_uploader("📄 Upload Your Study Material (PDF)", type="pdf")

if uploaded_file:
    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"Uploaded: {uploaded_file.name}")
    full_text = extract_text_from_pdf(file_path)
    chunks = chunk_text(full_text)
    vectors = embed_chunks(chunks)
    index = build_faiss_index(vectors)

    st.markdown("### 💬 Ask a Question")
    user_question = st.text_input("Enter your question:")

    if user_question:
        question_vector = embedder.encode([user_question])
        top_k = 3
        distances, indices = index.search(np.array(question_vector), top_k)

        relevant_chunks = [chunks[i] for i in indices[0]]
        context = "\n".join(relevant_chunks)

        # Generate answer
        prompt = f"Answer the question based on the context below.\n\nContext:\n{context}\n\nQuestion: {user_question}\nAnswer:"
        response = qa_model(prompt, max_new_tokens=200)[0]['generated_text']

        st.markdown("### 🧠 Answer")
        st.write(response)
else:
    st.info("Please upload a PDF to begin.")

st.markdown("---")
st.caption("© 2025 StudyMate | Built with Python, FAISS, and HuggingFace")
@st.cache_resource
def load_models():
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    qa_model = pipeline("text2text-generation", model="google/flan-t5-base")
    return embedder, qa_model

# ✅ This line is REQUIRED to actually use the models
embedder, qa_model = load_models()

