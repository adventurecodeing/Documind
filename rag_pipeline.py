"""
rag_pipeline.py
---------------
Core RAG logic:
  1. Retrieve top-K relevant chunks from the FAISS vectorstore.
  2. Build a prompt with retrieved context + conversation history.
  3. Call GPT-3.5-turbo to generate a grounded answer.
"""
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.vectorstores import FAISS

# ── Prompt template ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are DocuMind, a helpful document assistant.
Answer the user's question using ONLY the context excerpts provided below.
If the answer is not in the context, say "I couldn't find that in the document."
Keep answers concise, accurate, and well-structured.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

# ── LLM ───────────────────────────────────────────────────────────────────────
llm = ChatOllama(
    model="llama3",
    temperature=0.2
)

# ── Main function ──────────────────────────────────────────────────────────────

def get_answer(
    question: str,
    vectorstore: FAISS,
    chat_history: list[dict],
    k: int = 4,
) -> dict:
    """
    Retrieve relevant chunks and generate an answer.

    Parameters
    ----------
    question      : user's current question
    vectorstore   : FAISS index built from the uploaded PDF
    chat_history  : list of {"role": "user"|"assistant", "content": str}
    k             : number of chunks to retrieve

    Returns
    -------
    {"answer": str, "sources": list[str]}
    """

    # Step 1 — retrieve top-K chunks
    docs = vectorstore.similarity_search(question, k=k)
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    sources = [doc.page_content[:300] + "…" for doc in docs]  

    # Step 2 — convert chat history to LangChain message objects
    history_messages = []
    for msg in chat_history:
        if msg["role"] == "user":
            history_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history_messages.append(AIMessage(content=msg["content"]))

    # Step 3 — build prompt and call LLM
    chain = prompt | llm
    response = chain.invoke({
        "context": context,
        "history": history_messages,
        "question": question,
    })

    return {
        "answer": response.content,
        "sources": sources,
    }