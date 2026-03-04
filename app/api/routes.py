import time
import uuid
from fastapi import APIRouter, Request
from pydantic import BaseModel
from app.core.logger import get_logger

router = APIRouter()
logger = get_logger()

class QueryRequest(BaseModel):
    query: str


@router.post("/ask")
def ask_question(request: QueryRequest, fastapi_request: Request):
    start_time = time.time()
    query_id = str(uuid.uuid4())
    query = request.query

    hybrid = fastapi_request.app.state.hybrid
    reranker = fastapi_request.app.state.reranker
    generator = fastapi_request.app.state.generator

    logger.info(f"[{query_id}] Query received: {query}")

    # 🔹 Retrieval
    t1 = time.time()
    hybrid_results = hybrid.search(query, top_k=8)
    retrieval_time = time.time() - t1

    # 🔹 Rerank
    t2 = time.time()
    final_results = reranker.rerank(query, hybrid_results, top_k=5)
    rerank_time = time.time() - t2

    # 🔹 Generation
    t3 = time.time()
    answer = generator.generate(query, final_results)
    generation_time = time.time() - t3

    total_time = time.time() - start_time

    logger.info(
        f"[{query_id}] retrieval={retrieval_time:.3f}s | "
        f"rerank={rerank_time:.3f}s | "
        f"generation={generation_time:.3f}s | "
        f"total={total_time:.3f}s"
    )

    return {
        "query_id": query_id,
        "query": query,
        "answer": answer,
        "latency": {
            "retrieval": retrieval_time,
            "rerank": rerank_time,
            "generation": generation_time,
            "total": total_time
        }
    }