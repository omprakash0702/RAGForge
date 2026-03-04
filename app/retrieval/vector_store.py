import numpy as np

class VectorRetriever:
    def __init__(self, faiss_index, embedder, corpus, metadata):
        self.index = faiss_index
        self.embedder = embedder
        self.corpus = corpus
        self.metadata = metadata

    def search(self, query, top_k=5):
        query_embedding = self.embedder.encode([query])
        distances, indices = self.index.search(np.array(query_embedding), top_k)

        results = []
        for idx, score in zip(indices[0], distances[0]):
            results.append({
                "text": self.corpus[idx],
                "metadata": self.metadata[idx],
                "score": float(score)
            })

        return results