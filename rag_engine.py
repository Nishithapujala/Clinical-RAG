# ── rag_engine.py ─────────────────────────────────────────────
# Core RAG logic:
#   question → retrieve top-k chunks → LLM answers with citations
# ──────────────────────────────────────────────────────────────

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

load_dotenv()

CHROMA_DIR = "./chroma_db"

# ── Clinical system prompt ─────────────────────────────────────
CLINICAL_PROMPT = PromptTemplate.from_template("""
You are a clinical AI assistant trained to answer medical questions
based strictly on the provided research papers and documents.

RULES:
- Answer ONLY from the context below. Do not use outside knowledge.
- If the answer is not in the context, say: "This information is not available in the uploaded documents."
- Always cite the source paper at the end of your answer.
- Be precise, concise, and medically accurate.
- Use bullet points for complex answers.

CONTEXT FROM RESEARCH PAPERS:
{context}

QUESTION: {question}

ANSWER (with citations):
""")


def format_docs_with_citations(docs):
    """Format retrieved chunks and extract citation info."""
    formatted = []
    citations = []

    for i, doc in enumerate(docs):
        source = doc.metadata.get("source_file", "Unknown source")
        page   = doc.metadata.get("page", "?")
        title  = doc.metadata.get("title", source)

        formatted.append(
            f"[Source {i+1}: {title}, Page {page}]\n{doc.page_content}"
        )
        citations.append({
            "index":  i + 1,
            "title":  title,
            "source": source,
            "page":   page,
            "text":   doc.page_content[:200] + "..."
        })

    return "\n\n---\n\n".join(formatted), citations


def load_vectorstore():
    """Load existing ChromaDB vectorstore."""
    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(
            "ChromaDB not found. Run 'python ingest.py' first to load your PDFs."
        )
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="clinical_rag"
    )


def answer_question(question: str, top_k: int = 4):
    """
    Main RAG function.
    Returns: { "answer": str, "citations": list, "source_chunks": list }
    """
    # 1. Load vectorstore
    vectorstore = load_vectorstore()
    retriever   = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k}
    )

    # 2. Retrieve relevant chunks
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return {
            "answer":       "No relevant documents found. Please upload related medical PDFs first.",
            "citations":    [],
            "source_chunks": []
        }

    # 3. Format context with citations
    context_text, citations = format_docs_with_citations(retrieved_docs)

    # 4. Build LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",   # fast + cheap; change to "gpt-4o" for better answers
        temperature=0.1        # low temperature = more factual, less creative
    )

    # 5. Run through prompt → LLM → parse output
    prompt_text = CLINICAL_PROMPT.format(
        context=context_text,
        question=question
    )
    answer = llm.invoke(prompt_text).content

    return {
        "answer":        answer,
        "citations":     citations,
        "source_chunks": retrieved_docs
    }
