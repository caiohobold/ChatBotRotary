"""
nlp_utils.py — Módulo de Pré-processamento de PLN (Processamento de Linguagem Natural)

Este módulo demonstra explicitamente as etapas de NLP aplicadas pelo chatbot:
  1. Normalização (converter para minúsculas, remover pontuação)
  2. Tokenização (dividir o texto em palavras — NLTK)
  3. Remoção de stopwords em português (artigos, preposições, etc.)
  4. Stemming com algoritmo RSLP (Removedor de Sufixos da Língua Portuguesa)

O módulo é usado tanto internamente pelo bot quanto serve como demonstração
didática para a apresentação acadêmica.
"""

import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer


def _baixar_recursos_nltk():
    """Garante que os recursos do NLTK necessários estão baixados."""
    recursos = {
        'tokenizers/punkt_tab': 'punkt_tab',
        'tokenizers/punkt': 'punkt',
        'corpora/stopwords': 'stopwords',
        'stemmers/rslp': 'rslp',
    }
    for caminho, nome in recursos.items():
        try:
            nltk.data.find(caminho)
        except LookupError:
            print(f"[NLTK] Baixando recurso: {nome}...")
            nltk.download(nome, quiet=True)


# Executa o download na importação do módulo
_baixar_recursos_nltk()

# Instancia o stemmer RSLP — algoritmo desenvolvido especificamente para português
_stemmer = RSLPStemmer()

# Carrega lista de stopwords em português do NLTK
_stopwords_pt = set(stopwords.words('portuguese'))

# Adiciona stopwords extras relevantes para o contexto do chatbot
_stopwords_extras = {
    'oi', 'olá', 'ola', 'ei', 'hey',
    'gostaria', 'saber', 'dizer', 'falar',
    'aí', 'ai', 'lá', 'la',
}
_stopwords_pt.update(_stopwords_extras)


def normalizar(texto: str) -> str:
    """
    Etapa 1 — Normalização.
    Converte o texto para minúsculas, remove acentos problemáticos e pontuação,
    e colapsa múltiplos espaços em um único.
    """
    texto = texto.lower()
    # Remove caracteres que não sejam letras, números ou espaços
    texto = re.sub(r'[^\w\s]', ' ', texto)
    # Colapsa múltiplos espaços
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto


def tokenizar(texto: str) -> list:
    """
    Etapa 2 — Tokenização.
    Divide o texto em uma lista de tokens
    Usa o tokenizador do NLTK treinado para o português.
    """
    try:
        return word_tokenize(texto, language='portuguese')
    except Exception:
        # Fallback simples se o tokenizador NLTK falhar
        return texto.split()


def remover_stopwords(tokens: list) -> list:
    """
    Etapa 3 — Remoção de Stopwords.
    Remove palavras sem significado semântico relevante:
    artigos, preposições, conjunções, pronomes etc.
    Ex: ['como', 'me', 'associar', 'à', 'associação']
     -> ['associar', 'associação']
    """
    return [
        token for token in tokens
        if token not in _stopwords_pt and len(token) > 1
    ]


def stemmizar(tokens: list) -> list:
    """
    Etapa 4 — Stemming com RSLP.
    Reduz cada palavra ao seu radical (stem), eliminando sufixos e flexões.
    O algoritmo RSLP (Orengo & Huyck, 2001) foi desenvolvido especificamente
    para o português brasileiro.
    Ex: ['associar', 'associação', 'associado'] -> ['associ', 'associ', 'associ']
    Isso permite que 'associar', 'associação' e 'associado' sejam tratados
    como a mesma palavra pelo modelo.
    """
    return [_stemmer.stem(token) for token in tokens]


def preprocessar(texto: str) -> str:
    """
    Pipeline completo de pré-processamento.
    Executa normalizar -> tokenizar -> remover_stopwords -> stemmizar
    e retorna uma única string com os radicais separados por espaço.

    Esta string é a entrada para o vetorizador TF-IDF.
    """
    normalizado = normalizar(texto)
    tokens = tokenizar(normalizado)
    sem_stopwords = remover_stopwords(tokens)
    radicais = stemmizar(sem_stopwords)

    # Filtra tokens vazios resultantes do processo
    radicais = [r for r in radicais if r.strip()]

    return ' '.join(radicais)


def preprocessar_detalhado(texto: str) -> dict:
    """
    Versão detalhada do pipeline — retorna cada etapa separadamente.
    Usada para fins didáticos e para exibir o processo na apresentação.
    """
    etapa1 = normalizar(texto)
    etapa2 = tokenizar(etapa1)
    etapa3 = remover_stopwords(etapa2)
    etapa4 = stemmizar(etapa3)
    etapa4 = [r for r in etapa4 if r.strip()]

    return {
        'original': texto,
        'normalizado': etapa1,
        'tokens': etapa2,
        'sem_stopwords': etapa3,
        'radicais': etapa4,
        'resultado_final': ' '.join(etapa4),
    }


# Execução direta para demonstração
if __name__ == '__main__':
    exemplos = [
        "Como faço para me associar à associação?",
        "Quero saber sobre as reuniões da semana",
        "Vocês fazem doações para a caridade?",
        "Quando são as próximas reuniões?",
        "Preciso de informações sobre mensalidades",
    ]

    print("=" * 60)
    print("  Demonstração do Pipeline de Pré-processamento PLN")
    print("=" * 60)

    for frase in exemplos:
        r = preprocessar_detalhado(frase)
        print(f"\nEntrada    : {r['original']}")
        print(f"Normalizado: {r['normalizado']}")
        print(f"Tokens     : {r['tokens']}")
        print(f"Sem stops  : {r['sem_stopwords']}")
        print(f"Radicais   : {r['radicais']}")
        print(f"Final      : {r['resultado_final']}")
        print("-" * 60)
