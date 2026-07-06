"""
evaluate.py — Avaliação do Modelo de Chatbot com Métricas de PLN

Métricas calculadas:
  - Acurácia geral
  - Precisão, Recall e F1-Score por intenção
  - Matriz de Confusão (salva como imagem em backend/resultados/)

Uso:
  python evaluate.py

O conjunto de teste (test_set.json) contém perguntas diferentes das de treino,
escritas de outras formas, para testar a generalização do modelo.
"""

import json
import sys
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # renderização sem janela gráfica (necessário para ambientes sem display)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))

from bot import ChatbotACEC, MENSAGEM_FALLBACK

# Caminhos
CAMINHO_TESTE = Path(__file__).parent / 'data' / 'test_set.json'
CAMINHO_RESULTADOS = Path(__file__).parent / 'resultados'
CAMINHO_RESULTADOS.mkdir(exist_ok=True)


# Funções de avaliação
def carregar_conjunto_teste() -> list:
    """Carrega o arquivo de perguntas de teste rotuladas."""
    with open(CAMINHO_TESTE, 'r', encoding='utf-8') as f:
        dados = json.load(f)
    print(f"[Avaliação] {len(dados)} perguntas de teste carregadas.")
    return dados


def mapear_resposta_para_intencao(resposta: str, mapa: dict) -> str:
    """
    Mapeia a resposta retornada pelo bot de volta para o ID de intenção.
    Compara a resposta com as respostas conhecidas do FAQ.
    Se não encontrar correspondência, retorna 'nao_entendeu'.
    """
    if resposta == MENSAGEM_FALLBACK:
        return 'nao_entendeu'

    # Busca a intenção pela resposta exata
    intencao = mapa.get(resposta)
    if intencao:
        return intencao

    # Busca parcial caso haja pequenas diferenças de formatação
    resposta_lower = resposta.lower().strip()
    for resp_conhecida, intenc in mapa.items():
        if resp_conhecida.lower().strip() == resposta_lower:
            return intenc

    return 'desconhecido'


def avaliar(bot: ChatbotACEC, conjunto_teste: list) -> dict:
    """
    Roda cada pergunta no bot e coleta os resultados.
    Retorna dicionário com y_real, y_pred, acertos e erros.
    """
    mapa_resposta_intencao = bot.obter_mapeamento_respostas()

    y_real = []
    y_pred = []
    acertos = []
    erros = []
    scores = []

    for item in conjunto_teste:
        pergunta = item['pergunta']
        intencao_esperada = item['intencao_esperada']

        resultado = bot.responder(pergunta)
        intencao_predita = resultado['intencao']
        confianca = resultado['confianca']

        y_real.append(intencao_esperada)
        y_pred.append(intencao_predita)
        scores.append(confianca)

        entrada = {
            'pergunta': pergunta,
            'intencao_esperada': intencao_esperada,
            'intencao_predita': intencao_predita,
            'confianca': confianca,
            'resposta': resultado['resposta'][:80] + '...',
        }

        if intencao_esperada == intencao_predita:
            acertos.append(entrada)
        else:
            erros.append(entrada)

    return {
        'y_real': y_real,
        'y_pred': y_pred,
        'acertos': acertos,
        'erros': erros,
        'scores': scores,
    }


def gerar_relatorio(y_real: list, y_pred: list):
    """Calcula e imprime as métricas de classificação."""
    acuracia = accuracy_score(y_real, y_pred)
    relatorio = classification_report(
        y_real, y_pred,
        zero_division=0,
        output_dict=False,
    )
    return acuracia, relatorio


def plotar_matriz_confusao(y_real: list, y_pred: list):
    """Gera e salva a matriz de confusão como imagem PNG."""
    labels = sorted(list(set(y_real + y_pred)))
    cm = confusion_matrix(y_real, y_pred, labels=labels)

    # Configura o tamanho da figura com base no número de classes
    tamanho = max(8, len(labels) * 0.9)
    fig, ax = plt.subplots(figsize=(tamanho, tamanho * 0.85))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        linewidths=0.5,
    )

    ax.set_xlabel('Intenção Predita', fontsize=12, labelpad=10)
    ax.set_ylabel('Intenção Real', fontsize=12, labelpad=10)
    ax.set_title('Matriz de Confusão — Chatbot ACEC', fontsize=14, pad=15)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    caminho_imagem = CAMINHO_RESULTADOS / 'matriz_confusao.png'
    plt.savefig(caminho_imagem, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[Avaliação] Matriz de confusão salva em: {caminho_imagem}")
    return caminho_imagem


def plotar_distribuicao_confianca(scores: list, y_real: list, y_pred: list):
    """Plota a distribuição dos scores de confiança (acertos vs erros)."""
    acertos_scores = [s for s, r, p in zip(scores, y_real, y_pred) if r == p]
    erros_scores = [s for s, r, p in zip(scores, y_real, y_pred) if r != p]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(acertos_scores, bins=10, alpha=0.7, label='Acertos', color='steelblue', edgecolor='white')
    ax.hist(erros_scores, bins=10, alpha=0.7, label='Erros', color='salmon', edgecolor='white')
    ax.axvline(x=0.20, color='red', linestyle='--', linewidth=1.5, label='Limiar de Confiança (0.20)')
    ax.set_xlabel('Score de Confiança', fontsize=11)
    ax.set_ylabel('Frequência', fontsize=11)
    ax.set_title('Distribuição de Scores de Confiança', fontsize=13)
    ax.legend()
    plt.tight_layout()

    caminho = CAMINHO_RESULTADOS / 'distribuicao_confianca.png'
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Avaliação] Gráfico de confiança salvo em: {caminho}")


def imprimir_exemplos(acertos: list, erros: list, n: int = 5):
    """Imprime exemplos de acertos e erros para discussão no pitch."""
    print("\n" + "=" * 65)
    print(f"  Exemplos de ACERTOS (primeiros {min(n, len(acertos))})")
    print("=" * 65)
    for item in acertos[:n]:
        print(f"  ✅ '{item['pergunta']}'")
        print(f"     Intenção: {item['intencao_predita']} | Confiança: {item['confianca']:.2%}")
        print()

    print("=" * 65)
    print(f"  Exemplos de ERROS (primeiros {min(n, len(erros))})")
    print("=" * 65)
    if erros:
        for item in erros[:n]:
            print(f"  ❌ '{item['pergunta']}'")
            print(f"     Esperado : {item['intencao_esperada']}")
            print(f"     Predito  : {item['intencao_predita']} | Confiança: {item['confianca']:.2%}")
            print()
    else:
        print("  Nenhum erro encontrado! 🎉\n")


# Execução principal
def main():
    print("\n" + "=" * 65)
    print("  Avaliação do Chatbot ACEC")
    print("  Associação Cívica Esperança Criciúma")
    print("=" * 65 + "\n")

    # Inicializa o bot
    bot = ChatbotACEC()
    bot.inicializar()

    # Carrega conjunto de teste
    conjunto_teste = carregar_conjunto_teste()

    # Executa avaliação
    print("[Avaliação] Testando perguntas...")
    resultados = avaliar(bot, conjunto_teste)

    y_real = resultados['y_real']
    y_pred = resultados['y_pred']
    acertos = resultados['acertos']
    erros = resultados['erros']
    scores = resultados['scores']

    # Métricas
    print("\n" + "=" * 65)
    print("  Relatório de Classificação (sklearn)")
    print("=" * 65)
    acuracia, relatorio = gerar_relatorio(y_real, y_pred)
    print(relatorio)

    print(f"  Acurácia Geral : {acuracia:.2%} ({len(acertos)}/{len(conjunto_teste)} acertos)")
    print(f"  Score médio    : {np.mean(scores):.4f}")
    print(f"  Score mínimo   : {np.min(scores):.4f}")
    print(f"  Score máximo   : {np.max(scores):.4f}")

    # Visualizações
    plotar_matriz_confusao(y_real, y_pred)
    plotar_distribuicao_confianca(scores, y_real, y_pred)

    # Exemplos
    imprimir_exemplos(acertos, erros)

    print("=" * 65)
    print(f"  Avaliação concluída! Resultados salvos em: {CAMINHO_RESULTADOS}")
    print("=" * 65 + "\n")


if __name__ == '__main__':
    main()
