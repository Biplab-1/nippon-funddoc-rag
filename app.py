import os

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# Read OpenAI key from environment (set it in Windows, not in code)
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")


@st.cache_resource
def load_vectorstore():
    """Load Chroma vector store built by ingest.py."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vs = Chroma(
        persist_directory="./nippon-chroma",
        embedding_function=embeddings,
    )
    return vs


vectorstore = load_vectorstore()

# Get list of scheme files from metadata
all_docs = vectorstore.get()
scheme_files = sorted(set(m.get("scheme_file", "") for m in all_docs["metadatas"]))

st.set_page_config(layout="wide")
st.title("🔍 Nippon MF RAG Demo (OpenAI)")
st.caption(
    "Answers questions about Nippon schemes using only the content from uploaded PDFs "
    "(RAG over scheme_docs). Not investment advice."
)

scheme = st.selectbox("Select scheme (by PDF file):", scheme_files)

question = st.text_input(
    "Your question about the scheme:",
    "What is the NAV computation rule in this scheme?",
)

if st.button("Get Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("🔍 Retrieving relevant clauses from scheme PDFs..."):
            retriever = vectorstore.as_retriever(
                search_kwargs={
                    "k": 8,
                    "filter": {"scheme_file": scheme},  # use selected scheme
                }
            )
            docs = retriever.invoke(question)

        if not docs:
            st.error("No documents found in the vector store. Did you run ingest.py?")
        else:
            # Build context from retrieved chunks
            context_snippet = "\n\n---\n\n".join(d.page_content for d in docs)

            # OpenAI chat model (key only from environment)
            llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.0,
                api_key=OPENAI_KEY,
            )

            prompt = ChatPromptTemplate.from_template(
                "You are a Nippon India Mutual Fund documentation expert. "
                "You MUST answer strictly and only from the context below. "
                "If the answer is not fully supported by the context, say exactly: "
                "'I cannot find this information in the scheme documents provided.' "
                "Do NOT guess or use outside knowledge.\n\n"
                "Question:\n{question}\n\n"
                "Context from scheme PDFs:\n{context}\n\n"
                "Answer:"
            )

            chain = prompt | llm
            resp = chain.invoke(
                {"question": question, "context": context_snippet}
            )

            st.subheader("💡 Answer")
            st.write(resp.content)

            st.subheader("📚 Sources (retrieved text snippets)")
            for i, d in enumerate(docs, 1):
                with st.expander(f"Source {i}"):
                    st.write(d.page_content[:800] + "...")
