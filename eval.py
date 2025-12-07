import os
import csv
from datetime import datetime

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# ---------- CONFIG: OPENAI KEY ----------
# Read from environment only (set OPENAI_API_KEY in your system, not in code)
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")

# ---------- 1. LOAD VECTORSTORE ----------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="./nippon-chroma",
    embedding_function=embeddings,
)

# ---------- 2. DEFINE RAG CHAIN ----------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.0,
    api_key=OPENAI_KEY,
)

prompt = ChatPromptTemplate.from_template(
    "You are a Nippon India Mutual Fund documentation expert. "
    "Use ONLY the context below (from official scheme PDFs) to answer. "
    "If the information is clearly not present in the context, "
    "answer exactly: 'Not found in scheme documents.'\n\n"
    "Question:\n{question}\n\n"
    "Context:\n{context}\n\n"
    "Answer:"
)

chain = prompt | llm

# ---------- 3. LOAD TEST CASES ----------
tests = []
with open("tests.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        tests.append(row)

total = len(tests)
correct = 0
fallback_count = 0
results = []

# ---------- 4. RUN EVAL LOOP ----------
for t in tests:
    q = t["question"]
    expected_keyword = t["expected_answer_keyword"]
    scheme_file = t["scheme_file"]

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 12,
            "filter": {"scheme_file": scheme_file},
        }
    )

    docs = retriever.invoke(q)

    # Optional debug: see what was retrieved
    print("\n[TEST] Question:", q)
    print("[TEST] Scheme:", scheme_file)
    print("[TEST] Expected keyword:", expected_keyword)
    print("[DEBUG] Retrieved", len(docs), "docs")
    for i, d in enumerate(docs, 1):
        print(f"[DOC {i}] meta:", d.metadata.get("scheme_file", ""))
        print(d.page_content[:250].replace("\n", " "), "...\n")

    context = "\n\n---\n\n".join(d.page_content for d in docs)

    resp = chain.invoke({"question": q, "context": context})
    answer = resp.content

    used_fallback = "Not found in scheme documents." in answer
    fallback_count += int(used_fallback)

    is_correct = (expected_keyword.lower() in answer.lower()) and not used_fallback
    correct += int(is_correct)

    print("Answer:", answer[:400].replace("\n", " "))
    print("Correct:", is_correct, "| Fallback:", used_fallback)

    results.append(
        {
            "timestamp": datetime.utcnow().isoformat(),
            "question": q,
            "scheme_file": scheme_file,
            "expected_keyword": expected_keyword,
            "answer": answer,
            "is_correct": is_correct,
            "is_fallback": used_fallback,
        }
    )

# ---------- 5. SAVE RESULTS + SUMMARY ----------
if results:
    with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

accuracy = correct / total if total else 0.0
fallback_rate = fallback_count / total if total else 0.0

print("\nTotal:", total)
print(f"Correct: {correct} ({accuracy:.2%})")
print(f"Fallback used: {fallback_count} ({fallback_rate:.2%})")
