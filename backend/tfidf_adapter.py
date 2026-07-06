"""
tfidf_adapter.py — Logic Adapter customizado para o ChatterBot

Substitui o BestMatch padrão por TF-IDF + Cosine Similarity,
aproveitando o pré-processamento NLTK (normalização + stemming RSLP)
para melhor matching em português.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chatterbot.logic import LogicAdapter
from chatterbot.conversation import Statement

from nlp_utils import preprocessar


class TfidfLogicAdapter(LogicAdapter):
    """
    Logic Adapter baseado em TF-IDF + Cosine Similarity.

    Pré-processa as perguntas com o pipeline NLTK (normalização,
    tokenização e stemming RSLP) antes de vetorizar, o que melhora
    significativamente o matching em português.

    Uso no ChatBot:
        logic_adapters=[{
            'import_path': 'tfidf_adapter.TfidfLogicAdapter',
            'limiar': 0.25,
        }]

    O método fit() deve ser chamado ANTES de get_response():
        adapter.fit(pares_pergunta_resposta)
    """

    def __init__(self, chatbot, **kwargs):
        super().__init__(chatbot, **kwargs)
        self.limiar: float = kwargs.get('limiar', 0.25)
        self.vectorizer: TfidfVectorizer | None = None
        self.perguntas_originais: list[str] = []
        self.respostas: list[str] = []

    # API pública
    def fit(self, pares: list[list[str]]) -> None:
        """
        Treina o vectorizer TF-IDF com o corpus de perguntas do FAQ.
        pares: lista de [pergunta_original, resposta]
        """
        self.perguntas_originais = [p[0] for p in pares]
        self.respostas = [p[1] for p in pares]

        # Pré-processa com NLTK (normalização + tokenização + RSLP stemmer)
        corpus_processado = [preprocessar(p) for p in self.perguntas_originais]

        self.vectorizer = TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),  # unigramas + bigramas
            min_df=1,
            sublinear_tf=True,
        )
        self.vectorizer.fit(corpus_processado)

    def can_process(self, statement: Statement) -> bool:
        return self.vectorizer is not None

    def process(
        self,
        input_statement: Statement,
        additional_response_selection_parameters=None,
    ) -> Statement:
        """Retorna a resposta mais similar; confidence = cosine similarity."""
        pergunta_proc = preprocessar(input_statement.text)
        vetor_entrada = self.vectorizer.transform([pergunta_proc])

        # Vetor zero -> palavra completamente desconhecida
        if vetor_entrada.nnz == 0:
            resposta = Statement(text=self.chatbot.get_response.__self__  # type: ignore
                                 if hasattr(self.chatbot, '_default_response') else '')
            resposta = Statement(text='')
            resposta.confidence = 0.0
            return resposta

        vetores_corpus = self.vectorizer.transform(
            [preprocessar(p) for p in self.perguntas_originais]
        )
        similaridades = cosine_similarity(vetor_entrada, vetores_corpus).flatten()
        melhor_idx = int(np.argmax(similaridades))
        confianca = float(similaridades[melhor_idx])

        if confianca < self.limiar:
            resposta = Statement(text='')
            resposta.confidence = 0.0
        else:
            resposta = Statement(text=self.respostas[melhor_idx])
            resposta.confidence = confianca

        return resposta
