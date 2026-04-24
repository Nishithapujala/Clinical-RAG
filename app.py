# ── app.py ────────────────────────────────────────────────────
# Streamlit UI for the Clinical RAG System
# Run with:  streamlit run app.py
# ─────────────────────────────────────────────────────────────

import os
import streamlit as st
from dotenv import load_dotenv
from ingest import ingest_pdfs
from rag_engine import answer_question

load_dotenv()

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Clinical RAG — Medical Q&A",
    page_icon="🏥",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background-color: #0e1117; }
  .stApp { background-color: #0e1117; }

  .title-block {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px;
    padding: 24px 32px;
    margin-bottom: 24px;
  }
  .title-block h1 { color: #c7d2fe; margin: 0; font-size: 28px; }
  .title-block p  { color: #6366f1; margin: 6px 0 0 0; font-size: 14px; }

  .answer-box {
    background: rgba(99,102,241,0.06);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 10px;
    padding: 20px 24px;
    color: #e2e8f0;
    font-size: 15px;
    line-height: 1.7;
  }
  .citation-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
    font-size: 13px;
    color: #94a3b8;
  }
  .citation-card strong { color: #c084fc; }
  .badge {
    display: inline-block;
    background: rgba(168,85,247,0.15);
    border: 1px solid rgba(168,85,247,0.3);
    color: #c084fc;
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 11px;
    font-weight: 600;
    margin-right: 6px;
  }
  .stTextInput input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
  }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
  <h1>🏥 Clinical RAG — Medical Q&A Assistant</h1>
  <p>Upload medical research papers → Ask clinical questions → Get answers with citations</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar: PDF Upload ───────────────────────────────────────
with st.sidebar:
    st.markdown("### 📄 Upload Medical PDFs")
    st.markdown("Upload your research papers, clinical guidelines, or medical textbooks.")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        os.makedirs("./pdfs", exist_ok=True)
        for uploaded_file in uploaded_files:
            path = f"./pdfs/{uploaded_file.name}"
            with open(path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        st.success(f"✅ {len(uploaded_files)} file(s) saved")

    st.markdown("---")

    if st.button("⚡ Process PDFs into Database", use_container_width=True, type="primary"):
        if not os.listdir("./pdfs") if os.path.exists("./pdfs") else True:
            st.error("Upload PDFs first!")
        else:
            with st.spinner("Chunking and embedding PDFs... please wait"):
                try:
                    ingest_pdfs()
                    st.success("✅ PDFs processed and stored!")
                    st.session_state["db_ready"] = True
                except Exception as e:
                    st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", 2, 8, 4)
    st.markdown("""
    <div style="font-size:12px; color:#475569; margin-top:12px;">
    Built by <strong style="color:#c084fc">Nishitha Pujala</strong><br>
    AI/ML Researcher · TAMU-CC
    </div>
    """, unsafe_allow_html=True)

# ── Check DB exists ───────────────────────────────────────────
db_exists = os.path.exists("./chroma_db")

if not db_exists:
    st.info("👈 **Step 1:** Upload your medical PDFs in the sidebar  \n**Step 2:** Click 'Process PDFs into Database'  \n**Step 3:** Ask your clinical questions below")

# ── Sample Questions ──────────────────────────────────────────
st.markdown("### 💬 Ask a Clinical Question")

sample_qs = [
    "What are the key risk factors for cardiovascular disease?",
    "How does the Modified Deep Neural Network improve CVD detection?",
    "What MRI datasets were used for Alzheimer's progression modeling?",
    "What is the role of CNNs in neurodegenerative disease prediction?",
    "Compare SVM and deep learning for clinical diagnosis tasks",
]

selected_q = st.selectbox(
    "Try a sample question or type your own below:",
    ["— select a sample —"] + sample_qs
)

question = st.text_input(
    "Your question:",
    value=selected_q if selected_q != "— select a sample —" else "",
    placeholder="e.g. What are the main findings about CVD risk prediction?"
)

col1, col2 = st.columns([1, 5])
with col1:
    ask_btn = st.button("🔍 Ask", type="primary", use_container_width=True, disabled=not db_exists)
with col2:
    if not db_exists:
        st.caption("⚠️ Process your PDFs first before asking questions.")

# ── Answer ────────────────────────────────────────────────────
if ask_btn and question:
    with st.spinner("🔍 Searching papers and generating answer..."):
        try:
            result = answer_question(question, top_k=top_k)

            # Answer
            st.markdown("### 🧠 Answer")
            st.markdown(
                f'<div class="answer-box">{result["answer"]}</div>',
                unsafe_allow_html=True
            )

            # Citations
            if result["citations"]:
                st.markdown("### 📚 Sources Used")
                for c in result["citations"]:
                    st.markdown(f"""
                    <div class="citation-card">
                      <span class="badge">Source {c['index']}</span>
                      <strong>{c['title']}</strong> · Page {c['page']}<br>
                      <span style="font-size:12px; margin-top:6px; display:block;">
                        "{c['text']}"
                      </span>
                    </div>
                    """, unsafe_allow_html=True)

            # Expander with raw chunks
            with st.expander("🔬 View raw retrieved chunks"):
                for i, doc in enumerate(result["source_chunks"]):
                    st.markdown(f"**Chunk {i+1}** — {doc.metadata.get('source_file','?')} · Page {doc.metadata.get('page','?')}")
                    st.text(doc.page_content)
                    st.divider()

        except FileNotFoundError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Error: {e}")

# ── Chat history in session state ─────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

if ask_btn and question and db_exists:
    st.session_state.history.append(question)

if st.session_state.get("history"):
    with st.expander(f"🕘 Question History ({len(st.session_state.history)})"):
        for i, q in enumerate(reversed(st.session_state.history[-10:])):
            st.markdown(f"**{i+1}.** {q}")
