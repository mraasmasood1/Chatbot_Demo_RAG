# ingest.py
import os
from dotenv import load_dotenv
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma

load_dotenv()
if "OPENAI_API_KEY" not in os.environ:
    raise RuntimeError("Set OPENAI_API_KEY in .env before running ingest.py")

# load docs
loader = TextLoader("data/knowledge_base.txt", encoding="utf8")
docs = loader.load()

# split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_documents(docs)

# embeddings and chroma (local)
emb = OpenAIEmbeddings()
vect = Chroma.from_documents(documents=chunks, embedding=emb, persist_directory="chroma_db")
vect.persist()

print(f"Indexed {len(chunks)} chunks into chroma_db")
