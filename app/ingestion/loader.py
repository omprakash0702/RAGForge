import os
from pypdf import PdfReader
from docx import Document


def load_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def load_docx(path):
    doc = Document(path)
    return "\n".join([p.text for p in doc.paragraphs])


def load_documents(data_path: str):
    documents = []

    for filename in os.listdir(data_path):
        full_path = os.path.join(data_path, filename)

        if filename.endswith(".txt"):
            text = load_txt(full_path)

        elif filename.endswith(".pdf"):
            text = load_pdf(full_path)

        elif filename.endswith(".docx"):
            text = load_docx(full_path)

        else:
            continue

        documents.append({
            "doc_id": filename,
            "text": text
        })

    return documents