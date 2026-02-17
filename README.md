# AI RAG Pro 🚀

Sistema avançado de Retrieval-Augmented Generation (RAG).

## Funcionalidades
- Geração de embeddings
- Busca semântica com similaridade cosseno
- Integração com LLM
- API REST com FastAPI
- Arquitetura modular

## Tecnologias
- Python
- FastAPI
- OpenAI API
- NumPy

## Execução

1. Criar ambiente virtual
2. pip install -r requirements.txt
3. Exportar variável OPENAI_API_KEY
4. Executar:
   uvicorn main:app --reload

## Endpoint

POST /ask
{
  "question": "O que é machine learning?"
}
