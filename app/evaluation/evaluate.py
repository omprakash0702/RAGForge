import json
from app.ingestion.index_builder import IndexBuilder
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.vector_store import VectorRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.evaluation.metrics import recall_at_k, mean_reciprocal_rank

def run_evaluation():
    with open("app/evaluation/dataset.json", "r") as f:
        dataset = json.load(f)

    builder = IndexBuilder("data/raw_docs")
    index_objects = builder.build()

    bm25 = BM25Retriever(index_objects["bm25"], index_objects["corpus"], index_objects["metadata"])
    vector = VectorRetriever(index_objects["faiss"], index_objects["embedder"], index_objects["corpus"], index_objects["metadata"])
    hybrid = HybridRetriever(bm25, vector)
    reranker = CrossEncoderReranker()

    total_recall = 0
    total_mrr = 0

    for item in dataset:
        query = item["query"]
        relevant = item["relevant_chunks"]

        hybrid_results = hybrid.search(query, top_k=8)
        final_results = reranker.rerank(query, hybrid_results, top_k=5)

        retrieved_ids = [r["metadata"]["chunk_id"] for r in final_results]

        total_recall += recall_at_k(retrieved_ids, relevant, k=5)
        total_mrr += mean_reciprocal_rank(retrieved_ids, relevant)

    avg_recall = total_recall / len(dataset)
    avg_mrr = total_mrr / len(dataset)

    print(f"Recall@5: {avg_recall:.3f}")
    print(f"MRR: {avg_mrr:.3f}")


if __name__ == "__main__":
    run_evaluation()