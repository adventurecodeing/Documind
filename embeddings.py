"""
embeddings.py
-------------
Loads a PDF, splits it into chunks, embeds each chunk
with OpenAI embeddings, and stores them in a FAISS index.
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def load_and_split(pdf_path: str, chunk_size: int = 800, chunk_overlap: int = 150):
    """Load PDF pages and split into overlapping text chunks."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()                      

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    return chunks


def build_vectorstore(pdf_path: str) -> FAISS:
    """
    End-to-end pipeline:
      PDF  →  chunks  →  embeddings  →  FAISS index

    Returns the FAISS vectorstore ready for similarity search.
    """
    chunks = load_and_split(pdf_path)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def save_vectorstore(vectorstore: FAISS, path: str = "faiss_index"):
    vectorstore.save_local(path)

def load_vectorstore(path: str = "faiss_index") -> FAISS:
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)