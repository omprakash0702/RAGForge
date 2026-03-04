# RAGForge – Hybrid Retrieval-Augmented Generation System

RAGForge is a production-oriented **Retrieval-Augmented Generation (RAG)** system designed to answer questions from uploaded documents with high retrieval precision. The system combines **lexical search (BM25)** and **vector similarity search (FAISS embeddings)**, enhanced with **cross-encoder reranking and sentence-window expansion** to deliver context-grounded responses.

The project demonstrates real-world **AI engineering practices**, focusing on retrieval quality, modular architecture, evaluation, and deployment readiness rather than simple LLM wrappers.

---

# Features

* **Hybrid Retrieval Architecture**

  * BM25 lexical search
  * FAISS vector similarity search
* **Cross-Encoder Reranking**

  * Improves relevance of retrieved passages
* **Sentence Window Expansion**

  * Expands surrounding context for better answers
* **Query Expansion**

  * Automatically reformulates short queries
* **Multi-Format Document Support**

  * PDF
  * DOCX
  * TXT
* **Context-Grounded Answer Generation**

  * OpenAI LLM responses strictly constrained to retrieved context
* **Latency Tracking**

  * Retrieval time
  * Reranking time
  * Generation time
* **Evaluation Pipeline**

  * Metrics such as Recall@K and MRR
* **Simple Web Interface**

  * Upload documents
  * Ask questions interactively

---

# System Architecture

```
Document Upload
      │
      ▼
Document Loader
(PDF / DOCX / TXT)
      │
      ▼
Text Chunking
      │
      ▼
Indexing
 ├─ BM25 Index
 └─ FAISS Vector Index
      │
      ▼
User Query
      │
      ▼
Query Expansion
      │
      ▼
Hybrid Retrieval
(BM25 + Vector Search)
      │
      ▼
Cross Encoder Reranking
      │
      ▼
Sentence Window Expansion
      │
      ▼
Context Selection
      │
      ▼
LLM Answer Generation
```

---

# Tech Stack

**Backend**

* FastAPI
* Python

**Retrieval & NLP**

* FAISS
* Sentence Transformers
* BM25 (rank-bm25)

**LLM Integration**

* OpenAI API

**Document Processing**

* PyPDF
* python-docx

**Frontend**

* HTML
* CSS

---

# Project Structure

```
RAGForge
│
├── app
│   ├── ingestion        # Document loading and chunking
│   ├── retrieval        # BM25, vector search, hybrid retrieval
│   ├── generation       # LLM answer generation
│   ├── routes           # API routes (ask, upload)
│   ├── evaluation       # Retrieval evaluation metrics
│   ├── templates        # HTML UI
│   └── static           # CSS
│
├── data/raw_docs        # Example documents
├── tests                # Retrieval tests
├── requirements.txt
└── run.py
```

---

# Installation

Clone the repository:

```
git clone https://github.com/omprakash0702/RAGForge.git
cd RAGForge
```

Create a virtual environment:

```
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```
pip install -r requirements.txt
```

Set environment variable:

```
OPENAI_API_KEY=your_api_key
```

Run the server:

```
uvicorn app.main:app --reload
```

Open in browser:

```
http://localhost:8000
```

---

# Usage

1. Upload a document (PDF, DOCX, or TXT).
2. Ask questions about the document.
3. The system retrieves relevant chunks using hybrid retrieval.
4. An LLM generates answers using only the retrieved context.

---

# Example Response

```
Query: What is BIOS?

Answer:
BIOS (Basic Input/Output System) is firmware stored on the motherboard that initializes hardware during the boot process and performs a Power-On Self-Test before loading the operating system.
```

Latency metrics are also returned:

```
retrieval: 0.03s
rerank: 0.22s
generation: 2.8s
```

---

# Evaluation

The system includes an evaluation pipeline that measures retrieval effectiveness using:

* Recall@K
* Mean Reciprocal Rank (MRR)

Run evaluation:

```
python app/evaluation/evaluate.py
```

---

# Current Status

* Core RAG pipeline implemented
* Hybrid retrieval functioning
* Cross-encoder reranking implemented
* Local system stable
* Cloud deployment optimization in progress

---

# Future Improvements

* Distributed vector storage
* Query caching
* Streaming responses
* Multi-document indexing
* Improved evaluation datasets

---

# License

MIT License

---

# Author

Om Prakash

GitHub:
[https://github.com/omprakash0702](https://github.com/omprakash0702)

---

