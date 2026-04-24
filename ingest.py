# ── ingest.py ────────────────────────────────────────────────
# Loads PDFs → splits into chunks → embeds → stores in ChromaDB
# ─────────────────────────────────────────────────────────────

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_DIR = "./chroma_db"   # where your vector database lives
PDFS_DIR   = "./pdfs"        # put your medical PDFs here


def ingest_pdfs():
    # 1. Load all PDFs from the /pdfs folder
    all_docs = []
    pdf_files = [f for f in os.listdir(PDFS_DIR) if f.endswith(".pdf")]

    if not pdf_files:
        print("❌ No PDFs found in ./pdfs folder. Add your medical PDFs there first.")
        return

    print(f"📄 Found {len(pdf_files)} PDF(s): {pdf_files}")

    for pdf_file in pdf_files:
        path = os.path.join(PDFS_DIR, pdf_file)
        loader = PyPDFLoader(path)
        docs = loader.load()

        # Tag each chunk with its source file name for citation
        for doc in docs:
            doc.metadata["source_file"] = pdf_file
            doc.metadata["title"] = pdf_file.replace(".pdf", "").replace("_", " ")

        all_docs.extend(docs)
        print(f"  ✅ Loaded: {pdf_file} ({len(docs)} pages)")

    # 2. Split documents into smaller chunks
    # chunk_size=800 chars, chunk_overlap=100 so context isn't lost at edges
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(all_docs)
    print(f"\n✂️  Split into {len(chunks)} chunks")

    # 3. Embed chunks and store in ChromaDB
    print("🔢 Embedding chunks with OpenAI... (this may take a minute)")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name="clinical_rag"
    )

    print(f"\n✅ Done! {len(chunks)} chunks stored in ChromaDB at '{CHROMA_DIR}'")
    print("You can now run: streamlit run app.py")


if __name__ == "__main__":
    os.makedirs(PDFS_DIR, exist_ok=True)
    ingest_pdfs()
