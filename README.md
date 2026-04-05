# 📄 DocuMind — AI Document Q&A Chatbot

A **Retrieval-Augmented Generation (RAG)** powered chatbot that lets you upload any PDF and ask questions about it in natural language. Built with Python, LangChain, FAISS, and OpenAI.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-green?style=flat)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--3.5-orange?style=flat&logo=openai)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat&logo=streamlit)

---

## 🚀 Demo

Upload a PDF → Ask a question → Get an accurate, grounded answer with source passages.

---

## ✨ Features

- 📂 Upload any PDF (research papers, textbooks, manuals, reports)
- 💬 Ask questions in natural language
- 🔍 Answers grounded in your document — no hallucinations
- 🧠 Multi-turn conversation with chat history
- 📎 View the exact source passages used to generate each answer
- ⚡ Fast semantic search with FAISS vector store

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
PyPDF2 (parse pages)
    │
    ▼
RecursiveCharacterTextSplitter (chunk text)
    │
    ▼
OpenAI Embeddings (text-embedding-ada-002)
    │
    ▼
FAISS Vector Store (store & index chunks)
    │
    ▼
User Question ──► Similarity Search (top-4 chunks)
                        │
                        ▼
                  GPT-3.5-turbo (generate answer)
                        │
                        ▼
                   Answer + Sources
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| LLM | OpenAI GPT-3.5-turbo |
| Embeddings | OpenAI text-embedding-ada-002 |
| Vector Store | FAISS |
| RAG Framework | LangChain |
| PDF Parsing | PyPDF2 |

---

## 📁 Project Structure

```
documind/
├── app.py              # Streamlit UI & chat interface
├── rag_pipeline.py     # Core RAG logic (retrieval + generation)
├── embeddings.py       # PDF ingestion & FAISS vector store
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── .gitignore
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/adventurecodeing/Documind.git
cd Documind
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your OpenAI API key
```bash
cp .env.example .env
```
Open `.env` and replace the placeholder with your real key:
```
OPENAI_API_KEY=sk-your-real-key-here
```
Get a key at [platform.openai.com](https://platform.openai.com) — new accounts get free credits.

### 5. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 💡 How to Use

1. Upload a PDF using the sidebar
2. Wait for the document to be processed (a few seconds)
3. Type your question in the chat box
4. Read the answer and expand **"Source passages"** to see where it came from
5. Ask follow-up questions — the bot remembers the conversation

---

## 🔑 Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key |

---

## 📦 Dependencies

```
streamlit>=1.32.0
langchain>=0.2.0
langchain-openai>=0.1.0
langchain-community>=0.2.0
faiss-cpu>=1.7.4
pypdf>=4.0.0
python-dotenv>=1.0.0
tiktoken>=0.6.0
openai>=1.20.0
```

---

## 🚀 Deploy for Free

Deploy on **Hugging Face Spaces** in 3 steps:
1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces) → choose **Streamlit**
2. Push this repository to the Space
3. Add `OPENAI_API_KEY` as a **Secret** in Space Settings

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

[MIT](https://choosealicense.com/licenses/mit/)

---

## 👤 Author

**Dipas** · [github.com/adventurecodeing](https://github.com/adventurecodeing)
