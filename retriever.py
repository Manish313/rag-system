import os
import asyncio
import json
import re
from typing import List, Callable

from pinecone_client import retrieve_documents
from sentence_transformers import CrossEncoder, SentenceTransformer

from langchain_groq import ChatGroq

from datasets import Dataset
from ragas import evaluate as ragas_evaluate
from ragas.metrics import faithfulness, answer_relevancy

from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric
from deepeval import evaluate as deepeval_evaluate

from prompts import LLM_EVAL_PROMPT, HYDE_PROMPT, MULTI_QUERY_PROMPT
from guardrails import input_guardrail, filter_contexts

# -------------------------
# CONFIG
# -------------------------
MODEL = "llama-3.1-8b-instant"  # Groq model
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# -------------------------
# LLM (GROQ)
# -------------------------
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name=MODEL,
    temperature=0
)

# -------------------------
# EMBEDDINGS (FREE - 768 DIM)
# -------------------------
embedding_model = SentenceTransformer("all-mpnet-base-v2")

# -------------------------
# RERANKER
# -------------------------
reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

hyde_cache = {}
multi_query_cache = {}

# -------------------------
# HELPERS
# -------------------------
def embed_query(text: str):
    return embedding_model.encode(text).tolist()

def normalize_question(question: str) -> str:
    return re.sub(
        r"\b(mathematically|statistically|theoretically|conceptually)\b",
        "based strictly on the provided text",
        question,
        flags=re.IGNORECASE
    ).strip()

# -------------------------
# HYDE
# -------------------------
def generate_hyde(question: str) -> str:
    res = llm.invoke(HYDE_PROMPT.format(question=question))
    return res.content.strip() if res else question

def generate_hyde_cached(question: str) -> str:
    if question in hyde_cache:
        return hyde_cache[question]
    hyde = generate_hyde(question)
    hyde_cache[question] = hyde
    return hyde

# -------------------------
# MULTI QUERY
# -------------------------
def generate_multi_queries(question: str) -> List[str]:
    res = llm.invoke(MULTI_QUERY_PROMPT.format(question=question))
    if not res:
        return [question]

    queries = [q.strip("- ").strip() for q in res.content.split("\n") if q.strip()]
    queries.append(question)
    return list(set(queries))

def generate_multi_queries_cached(question: str) -> List[str]:
    if question in multi_query_cache:
        return multi_query_cache[question]
    queries = generate_multi_queries(question)
    multi_query_cache[question] = queries
    return queries

# -------------------------
# RERANK
# -------------------------
def dedupe_and_rerank(question: str, docs: List, top_k=8) -> List:
    seen = set()
    filtered_docs = []
    pairs = []

    for d in docs:
        text = d.get('text', '').strip()
        if text not in seen:
            pairs.append((question, text))
            filtered_docs.append(d)
            seen.add(text)

    if not pairs:
        return []

    scores = reranker_model.predict(pairs)
    ranked = sorted(zip(filtered_docs, scores), key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in ranked[:top_k]]

# -------------------------
# CONTEXT
# -------------------------
def build_context(docs: List, max_len=8000) -> str:
    chunks = []
    length = 0

    for i, d in enumerate(docs):
        text = (d['text'] or "").strip()
        if not text:
            continue

        if length + len(text) > max_len:
            break

        chunks.append(f"Source {i+1}: {text}")
        length += len(text)

    return "\n\n".join(chunks)

# -------------------------
# MAIN PIPELINE
# -------------------------
async def stream_answer_async_optimized(question: str, on_token: Callable[[str], None]):

    if not question.strip():
        msg = "I don’t have that information."
        on_token(msg)
        return msg, []

    try:
        hyde_query, multi_queries = await asyncio.gather(
            asyncio.to_thread(generate_hyde_cached, question),
            asyncio.to_thread(generate_multi_queries_cached, question)
        )

        query_weights = {question: 1.0, hyde_query: 0.8}
        for q in multi_queries:
            query_weights[q] = 0.6

        async def retrieve_task(q, weight):
            vec = await asyncio.to_thread(embed_query, q)
            docs = await asyncio.to_thread(retrieve_documents, vec, 15)
            return [(d['metadata'], d['score'] * weight) for d in docs]

        results = await asyncio.gather(
            *[retrieve_task(q, w) for q, w in query_weights.items()]
        )

        combined = []
        for r in results:
            combined.extend(r)

        if not combined:
            msg = "No relevant data found."
            on_token(msg)
            return msg, []

        combined.sort(key=lambda x: x[1], reverse=True)
        docs = [doc for doc, _ in combined[:30]]

        dense_docs = await asyncio.to_thread(
            dedupe_and_rerank,
            question,
            docs
        )

        dense_docs = filter_contexts(dense_docs)

        context = build_context(dense_docs)

        res = await asyncio.to_thread(
            llm.invoke,
            f"Context:\n{context}\n\nQuestion: {question}"
        )

        answer = res.content.strip()

        for word in answer.split():
            on_token(word + " ")
            await asyncio.sleep(0)

        return {
            "answer": answer,
            "retrieved_contexts": dense_docs
        }, dense_docs

    except Exception as e:
        msg = f"Error: {str(e)}"
        on_token(msg)
        return msg, []

async def query_rag(question: str):
    tokens = []

    result, contexts = await stream_answer_async_optimized(
        question,
        lambda t: tokens.append(t)
    )

    # 🔥 normalize output (FIXED)
    if isinstance(result, dict):
        return {
            "answer": result.get("answer", "").strip(),
            "retrieved_contexts": contexts,   # ✅ FIXED KEY
            "evaluations": {},                # ✅ prevent crashes
            "source": "rag"
        }

    return {
        "answer": str(result),
        "retrieved_contexts": [],
        "evaluations": {},
        "source": "rag"
    }