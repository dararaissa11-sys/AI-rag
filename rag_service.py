import os
import requests
import numpy as np

API_KEY = os.getenv("OPENAI_API_KEY")

class RAGService:

    def __init__(self):
        self.documents = self.load_documents()
        self.embeddings = [self.generate_embedding(doc) for doc in self.documents]

    def load_documents(self):
        return [
            "Machine learning é um subcampo da inteligência artificial.",
            "Redes neurais são modelos inspirados no cérebro humano.",
            "Engenharia química envolve processos industriais e transformação de matéria."
        ]

    def generate_embedding(self, text):
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "text-embedding-3-small",
            "input": text
        }

        response = requests.post(url, headers=headers, json=data)

        if response.status_code == 200:
            return response.json()["data"][0]["embedding"]
        else:
            raise Exception("Erro ao gerar embedding")

    def cosine_similarity(self, v1, v2):
        v1 = np.array(v1)
        v2 = np.array(v2)
        return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    def retrieve(self, question):
        question_embedding = self.generate_embedding(question)
        scores = [self.cosine_similarity(question_embedding, emb) for emb in self.embeddings]
        best_doc = self.documents[scores.index(max(scores))]
        return best_doc

    def ask(self, question):
        context = self.retrieve(question)

        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        prompt = f"""
        Responda a pergunta utilizando apenas o contexto abaixo:

        Contexto:
        {context}

        Pergunta:
        {question}
        """

        data = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "Você é um especialista técnico."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3
        }

        response = requests.post(url, headers=headers, json=data)

        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            return "Erro ao gerar resposta"
