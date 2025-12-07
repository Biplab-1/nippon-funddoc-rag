# ingest.py
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

folder = "scheme_docs"
docs = []

for fname in os.listdir(folder):
    path = os.path.join(folder, fname)
    if os.path.isfile(path) and fname.lower().endswith(".pdf"):
        loader = PyPDFLoader(path)
        pdf_docs = loader.load()
        for d in pdf_docs:
            d.metadata["scheme_file"] = fname  # 👈 key line
        docs.extend(pdf_docs)
        print(f"✅ Loaded {fname} with {len(pdf_docs)} pages")

if not docs:
    raise RuntimeError("No PDF documents loaded from scheme_docs.")

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print(f"✂️ Created {len(chunks)} chunks")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    chunks,
    embedding=embeddings,
    persist_directory="./nippon-chroma",
)

print("🎉 Vector store ready at ./nippon-chroma")
