import numpy as np

class BM25Retriever:
    def __init__(self, bm25, corpus, metadata):
        self.bm25 = bm25
        self.corpus = corpus
        self.metadata = metadata

    def search(self, query, top_k=5):
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "text": self.corpus[idx],
                "metadata": self.metadata[idx],
                "score": float(scores[idx])
            })

        return results