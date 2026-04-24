# 🏥 Clinical RAG — Medical Q&A Assistant

An AI-powered medical question answering system that reads your research papers
and answers clinical questions with accurate citations.

**Built by:** Nishitha Pujala | AI/ML Researcher | TAMU-CC

---

## What It Does

1. Upload medical PDFs (research papers, clinical guidelines, textbooks)
2. The system chunks, embeds, and stores them in a vector database (ChromaDB)
3. Ask any clinical question in plain English
4. Get a precise answer citing exactly which paper and page it came from

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector DB | ChromaDB (local) |
| Orchestration | LangChain |
| UI | Streamlit |
| PDF Parsing | PyPDF |

---

## Setup & Run

### Step 1 — Get an OpenAI API Key
Go to: https://platform.openai.com/api-keys
Create a key and copy it.

### Step 2 — Add your API key
Open `.env` file and replace:
```
OPENAI_API_KEY=your-openai-api-key-here
```
with your actual key.

### Step 3 — Install dependencies
```bash
cd clinical-rag
pip3 install -r requirements.txt
```

### Step 4 — Run the app
```bash
streamlit run app.py
```

### Step 5 — Use the app
1. Upload your medical PDFs in the left sidebar
2. Click "Process PDFs into Database"
3. Type your clinical question and click Ask

---

## Project Structure

```
clinical-rag/
├── app.py            # Streamlit UI
├── rag_engine.py     # Core RAG logic (retrieve + answer + cite)
├── ingest.py         # PDF loading, chunking, embedding pipeline
├── requirements.txt  # Python dependencies
├── .env              # Your OpenAI API key (never commit this)
├── pdfs/             # Put your medical PDFs here
└── chroma_db/        # Auto-created vector database
```

---

## How RAG Works (Simple Explanation)

```
Your Question
     ↓
Convert to embedding (vector of numbers)
     ↓
Search ChromaDB for most similar chunks
     ↓
Top 4 matching chunks retrieved
     ↓
Chunks + Question → sent to GPT-4o-mini
     ↓
GPT answers using ONLY the chunks (no hallucination)
     ↓
Answer + Citation shown to user
```

---

## Deploy Free on Streamlit Cloud

1. Push this folder to GitHub
2. Go to share.streamlit.io
3. Connect your repo
4. Add OPENAI_API_KEY in Secrets
5. Live link in 2 minutes
