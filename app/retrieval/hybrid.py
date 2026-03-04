class HybridRetriever:
    def __init__(self, bm25_retriever, vector_retriever, alpha=0.5):
        self.bm25 = bm25_retriever
        self.vector = vector_retriever
        self.alpha = alpha  # weight between bm25 and vector

    def search(self, query, top_k=5):
        bm25_results = self.bm25.search(query, top_k)
        vector_results = self.vector.search(query, top_k)

        combined = {}

        for item in bm25_results:
            chunk_id = item["metadata"]["chunk_id"]
            combined[chunk_id] = {
                "text": item["text"],
                "metadata": item["metadata"],
                "score": self.alpha * item["score"]
            }

        for item in vector_results:
            chunk_id = item["metadata"]["chunk_id"]
            if chunk_id in combined:
                combined[chunk_id]["score"] += (1 - self.alpha) * item["score"]
            else:
                combined[chunk_id] = {
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "score": (1 - self.alpha) * item["score"]
                }

        # Sort by combined score
        sorted_results = sorted(
            combined.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        return sorted_results[:top_k]