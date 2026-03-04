from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    def __init__(self):
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def rerank(self, query, retrieved_docs, top_k=5):
        pairs = [(query, doc["text"]) for doc in retrieved_docs]

        scores = self.model.predict(pairs)

        for doc, score in zip(retrieved_docs, scores):
            doc["rerank_score"] = float(score)

        sorted_docs = sorted(
            retrieved_docs,
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return sorted_docs[:top_k]