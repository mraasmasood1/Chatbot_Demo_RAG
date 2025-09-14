# app.py
import os
import time
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

load_dotenv()
if "OPENAI_API_KEY" not in os.environ:
    raise RuntimeError("Set OPENAI_API_KEY in .env before running app.py")

app = FastAPI(title="RAG Chatbot Demo")

# load embeddings + chroma
emb = OpenAIEmbeddings()
vect = Chroma(persist_directory="chroma_db", embedding_function=emb)
retriever = vect.as_retriever(search_kwargs={"k": 4})

# LLM (ChatOpenAI wrapper)
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.0)
qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)

class Query(BaseModel):
    question: str

@app.post("/query")
def query(q: Query):
    t0 = time.perf_counter()
    try:
        res = qa({"query": q.question})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    answer = res.get("result", "")
    docs = res.get("source_documents", [])
    sources = []
    for d in docs[:4]:
        # include short excerpt + metadata if available
        excerpt = d.page_content.replace("\n", " ").strip()
        sources.append(excerpt[:500])
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {"answer": answer, "sources": sources, "elapsed_ms": elapsed_ms}

@app.get("/health")
def health():
    return {"status": "ok"}
