import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import faiss
import numpy as np

# ---------------------------------
# PAGE CONFIG
# ---------------------------------
st.set_page_config(page_title="GATE AI Teaching Assistant", layout="wide")
st.title("🎓 GATE AI Teaching Assistant (Offline RAG)")

# ---------------------------------
# LOAD PDF
# ---------------------------------
@st.cache_data
def load_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    text_pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            text_pages.append(text)
    return text_pages

# ---------------------------------
# TEXT CHUNKING
# ---------------------------------
def chunk_text(text, chunk_size=600, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

# ---------------------------------
# LOAD DATA
# ---------------------------------
with st.spinner("📄 Loading GATE notes..."):
    pages = load_pdf_text("data/os.pdf")
    full_text = "\n".join(pages)
    chunks = chunk_text(full_text)

st.success(f"Loaded PDF and created {len(chunks)} chunks")

# ---------------------------------
# EMBEDDINGS + FAISS
# ---------------------------------
@st.cache_resource
def build_vector_store(chunks):
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return embedder, index

with st.spinner("🔍 Building vector store..."):
    embedder, index = build_vector_store(chunks)

st.success("Vector store ready")

# ---------------------------------
# LOAD LOCAL LLM
# ---------------------------------
@st.cache_resource
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    return tokenizer, model

with st.spinner("🧠 Loading local LLM..."):
    tokenizer, model = load_llm()

st.success("LLM loaded successfully")

# ---------------------------------
# USER INPUT
# ---------------------------------
st.markdown("### ❓ Ask a GATE OS Question")
question = st.text_input("Example: What is deadlock in Operating System?")

answer_type = st.selectbox(
    "Answer Type",
    ["2-mark (short)", "5-mark (detailed)"]
)

# ---------------------------------
# RAG PIPELINE
# ---------------------------------
if question.strip() != "":
    with st.spinner("🔎 Searching relevant notes..."):
        q_embedding = embedder.encode([question])
        D, I = index.search(np.array(q_embedding), k=3)

    # Hallucination control
    if D[0][0] > 1.2:
        st.warning("❌ Answer not found in the provided GATE notes.")
        st.stop()

    # Build context
    context = ""
    for idx in I[0]:
        context += chunks[idx] + "\n"

    # Confidence score
    confidence = max(0, 100 - int(D[0][0] * 40))

    # Instruction
    if answer_type == "2-mark (short)":
        instruction = "Give a short, exam-oriented answer."
    else:
        instruction = "Give a detailed GATE-style answer with points."

    prompt = f"""
You are a GATE Computer Science tutor.

You MUST answer strictly using the given context.
If the answer is not clearly present, say:
"Answer not found in the given notes."

{instruction}

Format:
- Definition
- Key points
- Clear and concise

Context:
{context}

Question:
{question}
"""

    with st.spinner("✍️ Generating answer..."):
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=256,
                num_beams=4
            )

        answer = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

    # ---------------------------------
    # OUTPUT
    # ---------------------------------
    st.subheader("🧠 Answer")
    st.write(answer)

    st.metric("📊 Answer Confidence", f"{confidence}%")

    st.subheader("📚 Reference from Notes")
    st.write(context[:1500])
