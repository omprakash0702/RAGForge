import time
import uuid
import os

from fastapi import APIRouter, Request
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.vector_store import VectorRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

router = APIRouter()


class QueryRequest(BaseModel):
    query: str


# ---------------------------
# Query Expansion
# ---------------------------
def expand_query(query: str) -> str:
    words = query.strip().split()
    if len(words) <= 3:
        return (
            f"Explain {query} in detail. "
            f"What is {query}? "
            f"Describe the concept of {query}."
        )
    return query


# ---------------------------
# Summary Detection
# ---------------------------
def is_summary_request(query: str) -> bool:
    summary_keywords = ["summarize", "summary", "overview"]
    return query.strip().lower() in summary_keywords


# ---------------------------
# Lazy Model Loader
# ---------------------------
def ensure_models_loaded(request: Request):
    if not hasattr(request.app.state, "embedder"):
        from sentence_transformers import SentenceTransformer
        request.app.state.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    if not hasattr(request.app.state, "reranker"):
        request.app.state.reranker = CrossEncoderReranker()


# ---------------------------
# Main Route
# ---------------------------
@router.post("/ask")
async def ask_question(request: Request, data: QueryRequest):

    query_id = str(uuid.uuid4())
    query = data.query.strip()

    if not hasattr(request.app.state, "active_index") or request.app.state.active_index is None:
        return {"message": "No document uploaded."}

    ensure_models_loaded(request)

    index_objects = request.app.state.active_index
    reranker = request.app.state.reranker

    total_start = time.time()

    # ---------------------------------
    # SUMMARY MODE
    # ---------------------------------
    if is_summary_request(query):
        context = "\n\n".join(index_objects["corpus"][:20])
        retrieval_time = 0
        rerank_time = 0

    # ---------------------------------
    # QA MODE
    # ---------------------------------
    else:
        bm25 = BM25Retriever(
            index_objects["bm25"],
            index_objects["corpus"],
            index_objects["metadata"]
        )

        vector = VectorRetriever(
            index_objects["faiss"],
            index_objects["embedder"],
            index_objects["corpus"],
            index_objects["metadata"]
        )

        hybrid = HybridRetriever(bm25, vector)

        expanded_query = expand_query(query)

        # Retrieval
        start = time.time()
        hybrid_results = hybrid.search(expanded_query, top_k=15)
        retrieval_time = time.time() - start

        # Rerank
        start = time.time()
        final_results = reranker.rerank(query, hybrid_results, top_k=5)
        rerank_time = time.time() - start

        if not final_results:
            return {"answer": "Not found in document."}

        # -----------------------------
        # Sentence Window Expansion
        # -----------------------------
        window_size = 1
        expanded_chunks = []
        used_indices = set()

        for r in final_results:
            idx = r["metadata"].get("index")

            if idx is None:
                continue

            for i in range(idx - window_size, idx + window_size + 1):
                if 0 <= i < len(index_objects["corpus"]) and i not in used_indices:
                    expanded_chunks.append(index_objects["corpus"][i])
                    used_indices.add(i)

        context = "\n\n".join(expanded_chunks)

    # ---------------------------------
    # GENERATION
    # ---------------------------------
    gen_start = time.time()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Answer only using the provided context."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ]
    )

    generation_time = time.time() - gen_start
    total_time = time.time() - total_start

    answer = response.choices[0].message.content

    return {
        "query_id": query_id,
        "answer": answer,
        "latency": {
            "retrieval": retrieval_time,
            "rerank": rerank_time,
            "generation": generation_time,
            "total": total_time
        }
    }