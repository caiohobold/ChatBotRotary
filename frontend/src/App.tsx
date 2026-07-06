import { useState, useRef, useCallback } from 'react';
import ChatWindow, { type Mensagem, type TipoMensagem } from './components/ChatWindow';
import { enviarMensagem } from './api';

type ExtrasBot = Pick<Mensagem, 'confianca' | 'intencao'>;

const App = () => {
    const [mensagens, setMensagens] = useState<Mensagem[]>([]);
    const [inputTexto, setInputTexto] = useState('');
    const [digitando, setDigitando] = useState(false);
    const [erroConexao, setErroConexao] = useState(false);

    const inputRef = useRef<HTMLTextAreaElement>(null);
    const contadorId = useRef(0);

    const proximoId = (): number => {
        contadorId.current += 1;
        return contadorId.current;
    };

    const adicionarMensagem = useCallback(
        (tipo: TipoMensagem, texto: string, extras: Partial<ExtrasBot> = {}) => {
            setMensagens(prev => [...prev, { id: proximoId(), tipo, texto, ...extras }]);
        },
        [],
    );

    const handleEnviar = useCallback(async () => {
        const texto = inputTexto.trim();
        if (!texto || digitando) return;

        adicionarMensagem('usuario', texto);
        setInputTexto('');
        setDigitando(true);
        setErroConexao(false);

        try {
            const resposta = await enviarMensagem(texto);
            adicionarMensagem('bot', resposta.resposta, {
                confianca: resposta.confianca,
                intencao: resposta.intencao,
            });
        } catch (erro) {
            const msg = erro instanceof Error ? erro.message : 'Erro desconhecido.';
            setErroConexao(true);
            adicionarMensagem(
                'erro',
                `Falha ao conectar com o servidor. Verifique se o backend está rodando. (${msg})`,
            );
        } finally {
            setDigitando(false);
            setTimeout(() => inputRef.current?.focus(), 50);
        }
    }, [inputTexto, digitando, adicionarMensagem]);

    const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleEnviar();
        }
    };

    const sugestoes: string[] = [
        'Como me associar?',
        'Quando são as reuniões?',
        'Quais projetos sociais?',
        'Como fazer doação?',
        'Qual o endereço?',
    ];

    const handleSugestao = (texto: string) => {
        setInputTexto(texto);
        inputRef.current?.focus();
    };

    return (
        <div className='app'>
            <header className='header'>
                <div className='header__sigla'>ACEC</div>
                <div className='header__info'>
                    <h1 className='header__titulo'>Atendimento ao Cidadão</h1>
                    <p className='header__subtitulo'>Associação Cívica Esperança Criciúma</p>
                </div>
            </header>

            {erroConexao && (
                <div className='aviso-erro' role='alert'>
                    Backend desconectado. Execute: <code>uvicorn main:app --reload</code> na pasta
                    backend/
                </div>
            )}

            <main className='chat-container'>
                <ChatWindow mensagens={mensagens} digitando={digitando} />
            </main>

            {mensagens.length === 0 && (
                <div className='sugestoes'>
                    <p className='sugestoes__titulo'>Perguntas frequentes</p>
                    <div className='sugestoes__lista'>
                        {sugestoes.map(s => (
                            <button
                                key={s}
                                className='sugestao-btn'
                                onClick={() => handleSugestao(s)}
                            >
                                {s}
                            </button>
                        ))}
                    </div>
                </div>
            )}

            <footer className='input-area'>
                <div className='input-wrapper'>
                    <textarea
                        ref={inputRef}
                        className='input-texto'
                        value={inputTexto}
                        onChange={e => setInputTexto(e.target.value)}
                        onKeyDown={handleKeyDown}
                        placeholder='Escreva sua dúvida...'
                        rows={1}
                        disabled={digitando}
                        aria-label='Campo de mensagem'
                        maxLength={500}
                    />
                    <button
                        className='btn-enviar'
                        onClick={handleEnviar}
                        disabled={digitando || !inputTexto.trim()}
                        aria-label='Enviar mensagem'
                    >
                        Enviar
                    </button>
                </div>
            </footer>
        </div>
    );
};

export default App;
