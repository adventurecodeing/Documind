import streamlit as st
from rag_pipeline import get_answer
from embeddings import build_vectorstore
import tempfile, os

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="centered")

st.markdown("""
<style>
    .main-title {font-size:2rem; font-weight:700; color:#1a1a2e;}
    .sub {color:#555; margin-bottom:1.5rem;}
    .chat-user {background:#eef2ff; padding:0.75rem 1rem; border-radius:12px; margin:0.5rem 0;}
    .chat-bot {background:#f0fdf4; padding:0.75rem 1rem; border-radius:12px; margin:0.5rem 0; border-left:3px solid #22c55e;}
    .source-box {font-size:0.78rem; color:#666; background:#fafafa; border:1px solid #e5e7eb;
                 border-radius:8px; padding:0.5rem 0.75rem; margin-top:0.25rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">DocuMind</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">Upload a PDF and ask anything about it.</p>', unsafe_allow_html=True)

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "filename" not in st.session_state:
    st.session_state.filename = None

# Sidebar — upload
with st.sidebar:
    st.header(" Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file:
        if uploaded_file.name != st.session_state.filename:
            with st.spinner("Processing PDF…"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                try:
                    st.session_state.vectorstore = build_vectorstore(tmp_path)
                    st.session_state.filename = uploaded_file.name
                    st.session_state.chat_history = []
                    st.success(f" Ready: {uploaded_file.name}")
                finally:
                    os.unlink(tmp_path)

    if st.session_state.vectorstore:
        st.divider()
        if st.button(" Clear chat"):
            st.session_state.chat_history = []
            st.rerun()

    st.divider()
    st.caption("Built with LangChain · FAISS · OpenAI")

# Chat UI
if not st.session_state.vectorstore:
    st.info("👈 Upload a PDF from the sidebar to get started.")
else:
    # Display history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot"> {msg["content"]}</div>', unsafe_allow_html=True)
            if msg.get("sources"):
                with st.expander("📎 Source passages"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f'<div class="source-box"><b>Passage {i}:</b> {src}</div>', unsafe_allow_html=True)

    # Input
    user_input = st.chat_input("Ask a question about your document…")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        with st.spinner("Thinking…"):
            result = get_answer(
                question=user_input,
                vectorstore=st.session_state.vectorstore,
                chat_history=st.session_state.chat_history[:-1]
            )

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"]
        })
        st.rerun()