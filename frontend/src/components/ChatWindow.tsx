import { useEffect, useRef } from 'react';

export type TipoMensagem = 'usuario' | 'bot' | 'erro';

export interface Mensagem {
    id: number;
    tipo: TipoMensagem;
    texto: string;
    confianca?: number;
    intencao?: string;
}

interface ChatWindowProps {
    mensagens: Mensagem[];
    digitando: boolean;
}

const ChatWindow = ({ mensagens, digitando }: ChatWindowProps) => {
    const fimRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        fimRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [mensagens, digitando]);

    return (
        <div className='chat-window' aria-live='polite' aria-label='Histórico de conversa'>
            {mensagens.length === 0 && (
                <div className='chat-vazio'>
                    <p className='chat-vazio__titulo'>
                        Olá, seja bem-vindo à <span>ACEC</span>.
                    </p>
                    <p className='chat-vazio__desc'>
                        Posso te ajudar com dúvidas sobre associação, reuniões, projetos
                        sociais, doações e muito mais.
                    </p>
                </div>
            )}

            {mensagens.map(msg => (
                <div key={msg.id} className={`mensagem mensagem--${msg.tipo}`}>
                    {msg.tipo === 'bot' && (
                        <div className='mensagem__avatar' aria-hidden='true'>
                            AC
                        </div>
                    )}

                    <div className='mensagem__conteudo'>
                        <p className='mensagem__texto'>{msg.texto}</p>

                        {msg.tipo === 'bot' && msg.confianca !== undefined && (
                            <p
                                className='mensagem__confianca'
                                title={`Intenção detectada: ${msg.intencao}`}
                            >
                                chatterbot · tfidf · <strong>{(msg.confianca * 100).toFixed(0)}%</strong>{' '}
                                · {msg.intencao}
                            </p>
                        )}
                    </div>
                </div>
            ))}

            {digitando && (
                <div className='mensagem mensagem--bot'>
                    <div className='mensagem__avatar' aria-hidden='true'>
                        AC
                    </div>
                    <div className='digitando'>
                        <span className='ponto' />
                        <span className='ponto' />
                        <span className='ponto' />
                    </div>
                </div>
            )}

            <div ref={fimRef} />
        </div>
    );
};

export default ChatWindow;
