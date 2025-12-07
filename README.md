# FundDoc RAG – Nippon India Mutual Fund

FundDoc RAG is a retrieval‑augmented generation (RAG) prototype that answers Nippon India Mutual Fund scheme questions (NAV rules, minimum investment, exit load, basic eligibility) strictly from official scheme PDFs. It is designed to reduce chatbot hallucinations by forcing clause‑backed answers and an explicit “not found” fallback.

> Demo only. Not investment advice. Always verify details on the official Nippon India Mutual Fund website.

---

## Features

- **PDF‑based knowledge**: Ingests Nippon scheme PDFs (SIDs, presentations, factsheets) into a Chroma vector store. [file:2][file:3][file:4]
- **Scheme‑scoped retrieval**: UI dropdown lets you select a specific scheme file; all answers are restricted to that scheme only. [file:2]
- **Hallucination guardrails**: Prompt enforces strict use of context; when information is missing, the model answers: `Not found in scheme documents.`
- **Transparent citations**: Shows retrieved text snippets for every answer so users can verify the exact clause in the PDF. [file:2]
- **Offline evaluation harness**: `eval.py` + `tests.csv` compute accuracy and fallback rates on a small labelled Q&A set.

Current internal eval (3 PDFs, 12 questions):

- Accuracy: **41.67%** (5 / 12 questions contain the expected keyword).
- Fallback usage: **33.33%** (4 / 12 explicitly say “Not found in scheme documents.”).

No hallucinations were observed in this test set (model never guessed where clauses were missing). [file:2][file:3][file:4]

---

## Project Structure

- `scheme_docs/` – Nippon scheme PDFs used as the data source.
- `ingest.py` – Loads PDFs, attaches `scheme_file` metadata, chunks text, and builds the Chroma index.
- `app.py` – Streamlit UI + LangChain RAG pipeline (Chroma + HuggingFace embeddings + OpenAI Chat model).
- `tests.csv` – Small labelled test set for NAV / minimum amount / exit load / objective questions.
- `eval.py` – Offline evaluation harness that runs the RAG chain on `tests.csv` and reports accuracy and fallback rates.
- `nippon-chroma/` – Persisted Chroma vector store.

---

## Setup

1. **Create and activate a virtualenv** (already done as `nippon-env` in local dev):

python -m venv nippon-env

Windows PowerShell
.\nippon-env\Scripts\Activate.ps1

2. **Install dependencies** (versions match the working app):

pip install streamlit langchain-openai langchain-chroma langchain-huggingface chromadb sentence-transformers pypdf

3. **Set OpenAI API key**

setx OPENAI_API_KEY "sk-proj-..." # restart terminal after this

or (for local dev) by hard‑coding in `app.py` / `eval.py`:

import os
OPENAI_KEY = "sk-proj-..."
os.environ["OPENAI_API_KEY"] = OPENAI_KEY

---

## Building the Index

Place Nippon scheme PDFs into `scheme_docs/`, then run:

python ingest.py

This will:

- Load each PDF with `PyPDFLoader`.
- Attach `metadata["scheme_file"] = <pdf filename>`.
- Chunk text with `RecursiveCharacterTextSplitter`.
- Create / update the `./nippon-chroma` vector store. [file:2][file:3][file:4]

---

## Running the RAG App

From the `nippon-rag-demo` folder with the virtualenv active:

streamlit run app.py

Then open the URL shown (usually `http://localhost:8501`).

Workflow in the UI:

1. Select a **scheme PDF** from the dropdown (e.g. `NipponIndia-Growth-Fund.pdf`).
2. Ask a question, such as:
   - “What is the NAV computation rule in this scheme?”
   - “What is the minimum application amount?”
   - “What is the exit load?”
3. Click **Get Answer** to see:
   - A grounded natural‑language answer from the LLM.
   - Retrieved text snippets from the chosen scheme PDF.

If the relevant clause is missing, the model responds: `Not found in scheme documents.`

---

## Offline Evaluation

To quantify performance on NAV / eligibility questions, use:

1. **Labelled test set**

`tests.csv` contains rows of the form:

question,expected_answer_keyword,scheme_file
"What is the NAV computation rule in this scheme?","Market/Fair Value of Scheme","NipponIndia-Growth-Fund.pdf"

2. **Run eval**

python eval.py

The script will:

- For each question:
  - Retrieve chunks from Chroma filtered by `scheme_file`. [file:2]
  - Run the same RAG chain as the app.
  - Check if `expected_answer_keyword` appears in the answer (case‑insensitive).
- Print per‑question debug info (retrieved docs, answer, correctness).
- Save detailed results to `eval_results.csv`.
- Print overall:
  - `accuracy = correct / total`
  - `fallback_rate = fallback_used / total`

Use this to extend the test set (20–30+ Qs) and track improvements as you tweak retrieval and prompts.

---

## Future Improvements

- Scale ingestion to 100+ / 10k+ scheme PDFs and KIMs.
- Add multi‑query retrievers or hybrid search (text + metadata) for better recall on tricky clauses.
- Expose an API endpoint (FastAPI) behind the Streamlit UI for integration with existing chat frontends.
- Deploy a containerized version on cloud (e.g., Azure / AWS) with secure key management.

---

## Disclaimer

This repository is for technical demonstration and research. It is **not** an official Nippon India Mutual Fund product, and it does **not** provide investment advice. Always verify any information with official scheme documents and the fund house’s website.
