"""
main.py — API REST do Chatbot (FastAPI)

"""

from pathlib import Path
import sys
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

from bot import ChatbotACEC

# Inicialização
app = FastAPI(
    title="Chatbot ACEC — API",
    description="API do Chatbot da Associação Cívica Esperança Criciúma",
    version="1.0.0",
)

# Permissão de CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instância global do bot
bot = ChatbotACEC()


@app.on_event("startup")
async def inicializar_bot():
    """Carrega o modelo ao subir o servidor (ou treina se necessário)."""
    print("[API] Inicializando chatbot...")
    bot.inicializar()
    print("[API] Chatbot pronto para uso.")


# Schemas de request/response
class MensagemRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500, description="Mensagem do usuário")


class MensagemResponse(BaseModel):
    resposta: str
    confianca: float
    intencao: str
    entendido: bool


# Endpoints
@app.get("/health")
async def health_check():
    """
    Verifica se a API está funcionando.
    Usado para checar o status antes de iniciar o frontend.
    """
    return {
        "status": "ok",
        "servico": "Chatbot ACEC",
        "versao": "1.0.0",
        "modelo_carregado": bot.treinado,
    }

@app.post("/chat", response_model=MensagemResponse)
async def chat(request: MensagemRequest):
    """
    Endpoint principal do chatbot.

    Recebe a mensagem do usuário, processa com PLN e retorna a resposta.
    O campo 'confianca' indica o score de similaridade (0.0 a 1.0).
    O campo 'entendido' indica se o bot encontrou uma intenção acima do limiar.
    """
    if not bot.treinado:
        raise HTTPException(status_code=503, detail="Modelo ainda não carregado. Aguarde.")

    try:
        resultado = bot.responder(request.message)
        return MensagemResponse(
            resposta=resultado['resposta'],
            confianca=resultado['confianca'],
            intencao=resultado['intencao'],
            entendido=resultado['entendido'],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao processar mensagem: {str(e)}")

@app.get("/info")
async def info():
    """
    Retorna informações sobre o modelo treinado.
    Útil para debugging e para a apresentação.
    """
    if not bot.treinado:
        return {"modelo_carregado": False}

    return {
        "modelo_carregado": True,
        "total_pares_treino": len(bot.perguntas_originais),
        "total_intencoes": len(bot.listar_intencoes()),
        "intencoes": bot.listar_intencoes(),
        "tamanho_vocabulario": len(bot.vetorizador.vocabulary_) if bot.vetorizador else 0,
    }
