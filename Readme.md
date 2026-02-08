# 🎓 GATE AI Teaching Assistant (Offline RAG)

An AI-powered teaching assistant for GATE CS aspirants that answers questions
strictly from academic PDFs using Retrieval-Augmented Generation (RAG).

## 🚀 Features
- Offline & API-free LLM (FLAN-T5)
- FAISS-based semantic search
- Hallucination control using similarity threshold
- 2-mark and 5-mark answer modes
- Confidence score for generated answers

## 🛠 Tech Stack
Python, Streamlit, FAISS, SentenceTransformers, Transformers

## ▶ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
