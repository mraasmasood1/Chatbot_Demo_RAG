import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_openai import OpenAIEmbeddings, OpenAI
from langchain.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from fastapi.responses import FileResponse

# Load environment variables
load_dotenv()
print("OPENAI_API_KEY loaded?", os.getenv("OPENAI_API_KEY")[:10])
if "OPENAI_API_KEY" not in os.environ:
    raise RuntimeError("Set OPENAI_API_KEY in .env before running app.py")

# Initialize FastAPI
app = FastAPI()

# --- Homepage route ---
@app.get("/")
async def serve_index():
    return FileResponse(os.path.join("static", "index.html"))

# Load vector store (created by ingest.py)
emb = OpenAIEmbeddings()
vect = Chroma(persist_directory="chroma_db", embedding_function=emb)

# Create retriever + memory
retriever = vect.as_retriever()
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Define LLM
llm = OpenAI(temperature=0)

# Create QA chain
qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
)

# Request body model
class QueryRequest(BaseModel):
    question: str

# API endpoint
@app.post("/query")
async def query(req: QueryRequest):
    try:
        result = qa_chain.invoke({"question": req.question})
        return {"answer": result["answer"]}
    except Exception as e:
        import traceback
        print("ERROR in /query:", traceback.format_exc())
        return {"error": str(e)}