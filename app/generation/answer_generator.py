import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class AnswerGenerator:
    def generate(self, query, retrieved_docs):
        context = ""

        for doc in retrieved_docs:
            chunk_id = doc["metadata"]["chunk_id"]
            context += f"\n[{chunk_id}]\n{doc['text']}\n"

        prompt = f"""
You are a strict retrieval-based assistant.

Answer the question using ONLY the provided context.
You MUST cite sources using their chunk_id like this: [chunk_id].
If the answer is not in context, say: "Not found in documents."

Context:
{context}

Question:
{query}

Answer:
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You answer strictly from provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        return response.choices[0].message.content