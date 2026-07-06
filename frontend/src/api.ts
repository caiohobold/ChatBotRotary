import axios, { AxiosError } from 'axios';

export interface MensagemRequest {
    message: string;
}

export interface MensagemResponse {
    resposta: string;
    confianca: number; // score de similaridade TF-IDF (0.0 a 1.0)
    intencao: string; // ID da intenção detectada (ex: "associar_se", "nao_entendeu")
    entendido: boolean; // true se confiança ≥ limiar definido no backend
}

export interface HealthResponse {
    status: string;
    servico: string;
    versao: string;
    modelo_carregado: boolean;
}

const api = axios.create({
    baseURL: '',
    headers: { 'Content-Type': 'application/json' },
    timeout: 10000,
});

export const enviarMensagem = async (mensagem: string): Promise<MensagemResponse> => {
    try {
        const { data } = await api.post<MensagemResponse>('/chat', {
            message: mensagem,
        } satisfies MensagemRequest);
        return data;
    } catch (err) {
        const axiosErr = err as AxiosError<{ detail?: string }>;
        const detalhe = axiosErr.response?.data?.detail;
        throw new Error(detalhe ?? axiosErr.message);
    }
};

export const verificarSaude = async (): Promise<boolean> => {
    try {
        await api.get<HealthResponse>('/health');
        return true;
    } catch {
        return false;
    }
};
