"""
train.py — Script de (Re)Treinamento do Chatbot

Uso:
  python train.py           # treina apenas se não houver modelo salvo
  python train.py --retrain # força o retreinamento a partir do faq.yml

Este script é separado do servidor para permitir atualizar o modelo
sem derrubar a API. Após atualizar o faq.yml, execute:
  python train.py --retrain
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bot import ChatbotACEC
from nlp_utils import preprocessar_detalhado


def demonstrar_pipeline(bot: ChatbotACEC):
    """Exibe uma demonstração do pipeline de PLN para fins didáticos."""
    print("\n" + "=" * 65)
    print("  Demonstração do Pipeline de Pré-processamento (NLTK)")
    print("=" * 65)

    exemplos = [
        "Como faço para me associar à associação?",
        "Quais são as reuniões semanais?",
        "Quero fazer uma doação para vocês",
    ]

    for frase in exemplos:
        r = preprocessar_detalhado(frase)
        print(f"\n  Entrada    : \"{r['original']}\"")
        print(f"  Normalizado: \"{r['normalizado']}\"")
        print(f"  Tokens     : {r['tokens']}")
        print(f"  Sem stops  : {r['sem_stopwords']}")
        print(f"  Radicais   : {r['radicais']}")
        print(f"  → Final    : \"{r['resultado_final']}\"")
    print()


def testar_bot(bot: ChatbotACEC):
    """Testa o bot com perguntas variadas para validar o treinamento."""
    print("=" * 65)
    print("  Testes de Validação do Bot Treinado")
    print("=" * 65)

    testes = [
        ("Quero ser sócio", "associar_se"),
        ("Como participo das reuniões?", "reunioes"),
        ("Tem como ajudar sem mensalidade?", "doar"),
        ("Qual o endereço da sede?", "localizacao"),
        ("Bom dia!", "saudacao"),
        ("Quais projetos sociais vocês têm?", "acoes_sociais"),
        ("Quanto custa pra entrar?", "mensalidade"),
        ("xpto zzz abc123 sem sentido", "nao_entendeu"),   # deve acionar fallback
    ]

    acertos = 0
    for pergunta, intencao_esperada in testes:
        resultado = bot.responder(pergunta)
        correto = resultado['intencao'] == intencao_esperada
        acertos += int(correto)
        status = "✅" if correto else "❌"
        print(f"\n  {status} Pergunta  : {pergunta}")
        print(f"     Esperado  : {intencao_esperada}")
        print(f"     Detectado : {resultado['intencao']} ({resultado['confianca']:.2%})")

    print(f"\n  Resultado: {acertos}/{len(testes)} acertos "
          f"({acertos/len(testes):.0%})\n")


def main():
    parser = argparse.ArgumentParser(
        description='Treina o chatbot a partir do faq.yml'
    )
    parser.add_argument(
        '--retrain',
        action='store_true',
        help='Força o retreinamento mesmo que o modelo já exista'
    )
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Exibe demonstração do pipeline de PLN após o treino'
    )
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  Chatbot — Script de Treinamento")
    print("  Associação Cívica Esperança Criciúma")
    print("=" * 65 + "\n")

    # Inicializa e treina o bot
    bot = ChatbotACEC()
    bot.inicializar(forcar_retreino=args.retrain)

    if args.demo:
        demonstrar_pipeline(bot)

    testar_bot(bot)

    print("Treinamento concluído")
    print("Para iniciar a API: uvicorn main:app --reload\n")


if __name__ == '__main__':
    main()
