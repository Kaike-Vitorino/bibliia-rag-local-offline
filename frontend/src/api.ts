import type {
  ChatCreateRequest,
  ChatListItem,
  ChatRequest,
  ChatMessagesResponse,
  ChatResponse,
  ChatsResponse,
  DocItem,
  DocsResponse,
  HighlightResponse,
  HealthResponse,
  IngestStatusResponse,
  UploadResponse
} from "./types";
import { expireSession, getValidAccessToken, loadAuthConfig } from "./auth";
import { API_BASE_URL } from "./apiBase";
import { readJsonLines } from "./stream";

async function http<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (!(init?.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const token = await getValidAccessToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers
  });
  if (response.status === 401 && token) expireSession();
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`HTTP ${response.status} - ${text || response.statusText}`);
  }
  return (await response.json()) as T;
}

export async function postChat(payload: ChatRequest): Promise<ChatResponse> {
  return http<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify(payload)
  });
}

export async function getChats(): Promise<ChatsResponse> {
  return http<ChatsResponse>("/chats");
}

export async function createChat(
  payload?: ChatCreateRequest,
  signal?: AbortSignal
): Promise<ChatListItem> {
  return http<ChatListItem>("/chats", {
    method: "POST",
    body: JSON.stringify(payload ?? {}),
    signal
  });
}

export async function renameChat(chatId: string, title: string): Promise<ChatListItem> {
  return http<ChatListItem>(`/chats/${encodeURIComponent(chatId)}`, {
    method: "PATCH",
    body: JSON.stringify({ title })
  });
}

export async function deleteChat(chatId: string): Promise<{ ok: boolean }> {
  return http<{ ok: boolean }>(`/chats/${encodeURIComponent(chatId)}`, {
    method: "DELETE"
  });
}

export async function getChatMessages(chatId: string): Promise<ChatMessagesResponse> {
  return http<ChatMessagesResponse>(`/chats/${encodeURIComponent(chatId)}/messages`);
}

export async function postChatMessage(
  chatId: string,
  question: string,
  mode: "search" | "chat" = "search",
  options?: {
    generationId?: string;
    messageId?: string;
    signal?: AbortSignal;
  }
): Promise<ChatResponse> {
  return http<ChatResponse>(`/chats/${encodeURIComponent(chatId)}/messages`, {
    method: "POST",
    body: JSON.stringify({
      question,
      mode,
      generation_id: options?.generationId,
      message_id: options?.messageId
    }),
    signal: options?.signal
  });
}

export async function cancelChatGeneration(
  chatId: string,
  generationId: string
): Promise<{ ok: boolean; active_here: boolean }> {
  return http<{ ok: boolean; active_here: boolean }>(
    `/chats/${encodeURIComponent(chatId)}/generations/${encodeURIComponent(generationId)}/cancel`,
    { method: "POST" }
  );
}

export async function regenerateChatMessage(
  chatId: string,
  messageId: string,
  question: string,
  mode: "search" | "chat",
  generationId: string,
  signal?: AbortSignal
): Promise<ChatResponse> {
  return http<ChatResponse>(
    `/chats/${encodeURIComponent(chatId)}/messages/${encodeURIComponent(messageId)}/regenerate`,
    {
      method: "POST",
      body: JSON.stringify({
        question,
        mode,
        generation_id: generationId,
        message_id: messageId
      }),
      signal
    }
  );
}

export type ChatStreamEvent = {
  type: "start" | "content" | "final" | "error" | "cancelled" | "end";
  content?: string;
  replace?: boolean;
  response?: ChatResponse;
  message?: string;
  generation_id?: string;
};

type StreamOptions = {
  generationId?: string;
  messageId?: string;
  signal?: AbortSignal;
};

async function* streamChatRequest(
  path: string,
  question: string,
  mode: "search" | "chat",
  options?: StreamOptions
): AsyncGenerator<ChatStreamEvent, void, unknown> {
  const url = `${API_BASE_URL}${path}${path.includes("?") ? "&" : "?"}stream=true`;
  const token = await getValidAccessToken();
  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {})
    },
    body: JSON.stringify({
      question,
      mode,
      generation_id: options?.generationId,
      message_id: options?.messageId
    }),
    signal: options?.signal
  });

  if (response.status === 401 && token) expireSession();

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`HTTP ${response.status} - ${text || response.statusText}`);
  }

  if (!response.body) {
    throw new Error("No response body");
  }

  yield* readJsonLines<ChatStreamEvent>(response.body);
}

export function postChatMessageStream(
  chatId: string,
  question: string,
  mode: "search" | "chat" = "search",
  options?: StreamOptions
): AsyncGenerator<ChatStreamEvent, void, unknown> {
  return streamChatRequest(
    `/chats/${encodeURIComponent(chatId)}/messages`, question, mode, options
  );
}

export function regenerateChatMessageStream(
  chatId: string,
  messageId: string,
  question: string,
  mode: "search" | "chat",
  generationId: string,
  signal?: AbortSignal
): AsyncGenerator<ChatStreamEvent, void, unknown> {
  return streamChatRequest(
    `/chats/${encodeURIComponent(chatId)}/messages/${encodeURIComponent(messageId)}/regenerate`,
    question,
    mode,
    { generationId, messageId, signal }
  );
}

export async function getDocs(): Promise<DocsResponse> {
  return http<DocsResponse>("/docs");
}

export async function updateDoc(docId: string, isEnabled: boolean): Promise<DocItem> {
  return http<DocItem>(`/docs/${encodeURIComponent(docId)}`, {
    method: "PATCH",
    body: JSON.stringify({ is_enabled: isEnabled })
  });
}

export async function deleteDoc(docId: string): Promise<{ ok: boolean }> {
  return http<{ ok: boolean }>(`/docs/${encodeURIComponent(docId)}`, {
    method: "DELETE"
  });
}

export async function startIngest(docsPath = "docs"): Promise<{ job_id: string; status: string }> {
  return http<{ job_id: string; status: string }>("/ingest", {
    method: "POST",
    body: JSON.stringify({ docs_path: docsPath })
  });
}

export async function getIngestJob(jobId: string): Promise<IngestStatusResponse> {
  return http<IngestStatusResponse>(`/ingest/${encodeURIComponent(jobId)}`);
}

export async function continueIngestJob(jobId: string): Promise<IngestStatusResponse> {
  return http<IngestStatusResponse>(`/ingest/${encodeURIComponent(jobId)}/continue`, { method: "POST" });
}

export async function retryIngestJob(jobId: string): Promise<IngestStatusResponse> {
  return http<IngestStatusResponse>(`/ingest/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
}

export async function getHealth(): Promise<HealthResponse> {
  return http<HealthResponse>("/health");
}

export async function getHighlight(sourceId: string, snippet?: string): Promise<HighlightResponse> {
  const base = `/highlights/${encodeURIComponent(sourceId)}`;
  if (!snippet?.trim()) {
    return http<HighlightResponse>(base);
  }
  const query = new URLSearchParams({ snippet });
  return http<HighlightResponse>(`${base}?${query.toString()}`);
}

export function getPdfUrl(docId: string): string {
  return `${API_BASE_URL}/docs/${encodeURIComponent(docId)}/pdf`;
}

export async function getPageText(docId: string, pageNumber: number): Promise<{ text: string }> {
  return http<{ text: string }>(`/docs/${encodeURIComponent(docId)}/page/${pageNumber}/text`);
}

export async function uploadDocument(
  file: File,
  onProgress?: (progressPercent: number) => void
): Promise<UploadResponse> {
  const config = await loadAuthConfig();
  if (!file.size) throw new Error("O arquivo está vazio.");
  if (!/\.(pdf|txt|md)$/i.test(file.name)) throw new Error("Escolha um arquivo PDF, TXT ou Markdown.");
  if (config.upload_max_bytes && file.size > config.upload_max_bytes) {
    throw new Error(`O arquivo excede o limite de ${Math.floor(config.upload_max_bytes / 1024 / 1024)} MB.`);
  }
  if (config.upload_mode === "direct") {
    const prepared = await http<{
      upload_url: string;
      upload_token: string;
      method: string;
      headers: Record<string, string>;
    }>("/upload/prepare", {
      method: "POST",
      body: JSON.stringify({ file_name: file.name, content_type: file.type || undefined, size_bytes: file.size })
    });
    await new Promise<void>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open(prepared.method, prepared.upload_url);
      xhr.timeout = 10 * 60 * 1000;
      Object.entries(prepared.headers).forEach(([name, value]) => xhr.setRequestHeader(name, value));
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) onProgress?.(Math.round(event.loaded / event.total * 100));
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) resolve();
        else reject(new Error(`Não foi possível enviar o arquivo ao armazenamento (HTTP ${xhr.status}). Tente novamente.`));
      };
      xhr.onerror = () => reject(new Error("Falha de rede durante o envio. Verifique sua conexão e tente novamente."));
      xhr.ontimeout = () => reject(new Error("O envio demorou demais. Verifique sua conexão e tente novamente."));
      xhr.onabort = () => reject(new Error("Envio cancelado."));
      // Signed Storage URLs carry their own scoped token; never forward the app session.
      xhr.send(file);
    });
    return http<UploadResponse>("/upload/complete", {
      method: "POST",
      body: JSON.stringify({ upload_token: prepared.upload_token })
    });
  }
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    let requestHadToken = false;

    xhr.upload.onprogress = (event) => {
      if (!onProgress) return;
      if (!event.lengthComputable) {
        onProgress(0);
        return;
      }
      const progress = Math.round((event.loaded / event.total) * 100);
      onProgress(progress);
    };

    xhr.onload = () => {
      const body = xhr.responseText || "";
      if (xhr.status === 401 && requestHadToken) expireSession();
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(body) as UploadResponse);
        } catch {
          reject(new Error("Resposta invalida do servidor no upload."));
        }
        return;
      }
      let message = body.trim() || xhr.statusText || "Falha no upload.";
      try {
        const parsed = JSON.parse(body) as { detail?: string };
        if (parsed?.detail) {
          message = parsed.detail;
        }
      } catch {
        // Keep plain text message.
      }
      reject(new Error(`HTTP ${xhr.status} - ${message}`));
    };

    xhr.onerror = () => reject(new Error("Falha de rede durante upload."));
    xhr.ontimeout = () => reject(new Error("O envio demorou demais. Verifique sua conexão e tente novamente."));
    xhr.onabort = () => reject(new Error("Upload cancelado."));
    getValidAccessToken()
      .then((token) => {
        xhr.open("POST", `${API_BASE_URL}/upload`);
        xhr.timeout = 10 * 60 * 1000;
        if (token) {
          requestHadToken = true;
          xhr.setRequestHeader("Authorization", `Bearer ${token}`);
        }
        xhr.send(formData);
      })
      .catch(() => reject(new Error("Nao foi possivel validar a sessao.")));
  });
}

export { API_BASE_URL };
