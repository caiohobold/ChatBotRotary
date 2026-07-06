"""
bot.py: Motor do Chatbot usando ChatterBot + NLTK + TF-IDF

Arquitetura:
  1. Carregar o faq.yml e extrair pares pergunta/resposta por intenção
  2. Pré-processar as perguntas com NLTK (nlp_utils) — pipeline didático
  3. Treinar o ChatterBot com ListTrainer (armazena pares no SQLite)
  4. Treinar o TfidfLogicAdapter (custom adapter que faz o matching real)
     - Vetoriza perguntas com TF-IDF após stemming RSLP (NLTK)
     - Usa cosine similarity para encontrar a resposta mais próxima
  5. Para cada pergunta nova:
     a. NLTK pré-processa (didático)
     b. ChatterBot.get_response() -> TfidfLogicAdapter faz o matching
     c. Se confidence < limiar -> mensagem de fallback

Por que essa arquitetura?
  - ChatterBot provê o framework (storage SQLite, pipeline de adapters)
  - NLTK + TF-IDF provê o algoritmo PLN (superior ao BestMatch padrão
    para português, pois pt_core_news_sm não tem word vectors)
"""

import os
import yaml
from pathlib import Path

from chatterbot import ChatBot, languages
from chatterbot.trainers import ListTrainer

from nlp_utils import preprocessar, preprocessar_detalhado
from tfidf_adapter import TfidfLogicAdapter

# Configs
LIMIAR_CONFIANCA = 0.25

CAMINHO_DB = str(Path(__file__).parent / 'data' / 'chatterbot.sqlite3')
CAMINHO_FAQ = Path(__file__).parent / 'data' / 'faq.yml'

MENSAGEM_FALLBACK = (
    'Desculpe, não consegui entender bem sua pergunta. '
    'Posso te ajudar com temas como: como se associar, mensalidades, '
    'reuniões, projetos sociais, doações, localização e contato. '
    'Tente reformular sua pergunta!'
)


# Classe principal
class ChatbotACEC:
    """
    Chatbot usando ChatterBot como framework e TF-IDF como
    algoritmo de matching (via TfidfLogicAdapter customizado).

    NLTK é usado para normalização e stemming (RSLP) no pré-processamento
    das perguntas — tanto no treinamento quanto na inferência.
    """

    def __init__(self):
        self.chatterbot: ChatBot = None
        self.adapter: TfidfLogicAdapter = None
        self.intencoes_por_resposta: dict = {}
        self.treinado: bool = False

    # Instância ChatterBot
    def _criar_chatterbot(self) -> ChatBot:
        """Cria e configura a instância do ChatterBot com o TfidfLogicAdapter."""
        return ChatBot(
            'ACEC',
            tagger_language=languages.POR,   # carrega pt_core_news_sm via spaCy
            storage_adapter='chatterbot.storage.SQLStorageAdapter',
            database_uri=f'sqlite:///{CAMINHO_DB}',
            logic_adapters=[
                {
                    # TfidfLogicAdapter: matching por TF-IDF + cosine similarity
                    # com pré-processamento NLTK (stemming RSLP em português)
                    'import_path': 'tfidf_adapter.TfidfLogicAdapter',
                    'limiar': LIMIAR_CONFIANCA,
                }
            ],
            preprocessors=['chatterbot.preprocessors.clean_whitespace'],
            read_only=False,
        )

    # Carga do FAQ
    def _carregar_faq(self) -> list:
        """
        Lê o faq.yml e retorna lista de pares [pergunta, resposta].
        Também popula o mapa resposta -> intenção para avaliação.
        """
        with open(CAMINHO_FAQ, 'r', encoding='utf-8') as f:
            dados = yaml.safe_load(f)

        pares = []
        self.intencoes_por_resposta = {}

        for intencao in dados['intencoes']:
            resposta = intencao['resposta'].strip()
            self.intencoes_por_resposta[resposta] = intencao['id']
            for pergunta in intencao['perguntas']:
                pares.append([pergunta, resposta])

        print(f'[Bot] FAQ carregado: {len(pares)} pares em {len(dados["intencoes"])} intenções.')
        return pares

    # Treinamento
    def treinar(self):
        """
        Treina o ChatterBot:
          1. Remove banco SQLite anterior
          2. Cria nova instância do ChatterBot (com TfidfLogicAdapter)
          3. Treina o ListTrainer (armazena pares no SQLite)
          4. Treina o TfidfLogicAdapter com TF-IDF
        """
        # Remove banco antigo (incluindo arquivos WAL/SHM do SQLite)
        for ext in ('', '-shm', '-wal'):
            p = CAMINHO_DB + ext
            if os.path.exists(p):
                os.remove(p)
        print('[Bot] Banco anterior removido.')

        pares = self._carregar_faq()

        self.chatterbot = self._criar_chatterbot()

        # Treina o ListTrainer (storage SQLite do ChatterBot)
        trainer = ListTrainer(self.chatterbot)
        print(f'[Bot] Treinando ChatterBot com {len(pares)} pares...')
        for par in pares:
            trainer.train(par)

        # Treina o TfidfLogicAdapter (TF-IDF + NLTK)
        self.adapter = self._obter_adapter()
        self.adapter.fit(pares)
        print('[Bot] TF-IDF treinado com sucesso.')

        self.treinado = True
        print('[Bot] Treinamento concluído.')

    def inicializar(self, forcar_retreino: bool = False):
        """
        Inicializa o bot. Se o banco SQLite já existir e não for
        forçado retreino, carrega o ChatterBot sem retreinar o SQLite,
        mas reconstrói o TF-IDF a partir do FAQ.
        """
        ja_tem_banco = os.path.exists(CAMINHO_DB)

        if forcar_retreino or not ja_tem_banco:
            self.treinar()
        else:
            print('[Bot] Banco encontrado — carregando sem retreinar SQLite.')
            pares = self._carregar_faq()
            self.chatterbot = self._criar_chatterbot()
            self.adapter = self._obter_adapter()
            self.adapter.fit(pares)
            self.treinado = True
            print('[Bot] ChatterBot pronto.')

    def _obter_adapter(self) -> TfidfLogicAdapter:
        """Retorna o TfidfLogicAdapter registrado no ChatterBot."""
        for adapter in self.chatterbot.logic_adapters:
            if isinstance(adapter, TfidfLogicAdapter):
                return adapter
        raise RuntimeError('TfidfLogicAdapter não encontrado no ChatterBot.')

    # Inferência
    def responder(self, pergunta: str) -> dict:
        """
        Recebe a pergunta do usuário e retorna:
          - resposta    : texto da resposta
          - confianca   : score 0.0–1.0 (cosine similarity TF-IDF)
          - intencao    : ID da intenção detectada
          - entendido   : True se confiança ≥ limiar
          - nlp_pipeline: etapas do pré-processamento NLTK (para a demo)
        """
        if not self.treinado:
            self.inicializar()

        # Pipeline NLTK: normalização -> tokenização -> stopwords -> RSLP
        pipeline = preprocessar_detalhado(pergunta)

        # ChatterBot.get_response() -> TfidfLogicAdapter.process()
        resposta_obj = self.chatterbot.get_response(pergunta)
        confianca = float(resposta_obj.confidence)
        texto_resposta = str(resposta_obj)

        entendido = confianca >= LIMIAR_CONFIANCA and bool(texto_resposta)
        intencao = self.intencoes_por_resposta.get(texto_resposta, 'nao_entendeu')

        if not entendido:
            intencao = 'nao_entendeu'
            texto_resposta = MENSAGEM_FALLBACK

        return {
            'resposta': texto_resposta,
            'confianca': round(confianca, 4),
            'intencao': intencao,
            'entendido': entendido,
            'nlp_pipeline': pipeline,
        }

    # Utils
    def obter_mapeamento_respostas(self) -> dict:
        """Retorna {resposta -> intenção}. Usado pelo evaluate.py."""
        return dict(self.intencoes_por_resposta)

    def listar_intencoes(self) -> list:
        return list(dict.fromkeys(self.intencoes_por_resposta.values()))


# Teste pelo terminal
if __name__ == '__main__':
    bot = ChatbotACEC()
    bot.inicializar(forcar_retreino=True)

    testes = [
        'Quero fazer parte da ACEC',
        'Quando vocês se reúnem?',
        'Como fazer uma doação?',
        'Qual o endereço de vocês?',
        'Quais são os projetos sociais?',
        'Qual a mensalidade?',
        'xpto nonsense 123',
    ]

    print('\n' + '=' * 60)
    print('  Teste do Chatbot ACEC (ChatterBot + TF-IDF + NLTK)')
    print('=' * 60)
    for p in testes:
        r = bot.responder(p)
        status = '✓' if r['entendido'] else '✗'
        print(f'\n{status} {p}')
        print(f"  NLTK → {r['nlp_pipeline']['resultado_final']}")
        print(f"  Intenção: {r['intencao']} ({r['confianca']:.0%})")
        print(f"  Resposta: {r['resposta'][:80]}...")
