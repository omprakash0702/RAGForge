import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from app.ingestion.loader import load_documents
from app.ingestion.chunker import chunk_text


class IndexBuilder:
    def __init__(self, data_path, embedder):
        self.data_path = data_path
        self.embedder = embedder

    def build(self):
        documents = load_documents(self.data_path)

        corpus = []
        metadata = []

        for doc in documents:
            chunks = chunk_text(doc["text"])

            for i, chunk in enumerate(chunks):
                corpus.append(chunk)

                metadata.append({
                    "doc_id": doc["doc_id"],
                    "chunk_id": f"{doc['doc_id']}_chunk_{i}",
                    "index": len(corpus) - 1
                })

        # BM25
        tokenized_corpus = [doc.split() for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)

        # FAISS
        embeddings = self.embedder.encode(corpus)
        dimension = embeddings.shape[1]

        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings))

        return {
            "bm25": bm25,
            "faiss": index,
            "corpus": corpus,
            "metadata": metadata,
            "embedder": self.embedder
        }