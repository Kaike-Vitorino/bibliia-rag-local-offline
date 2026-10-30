import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import {
  API_BASE_URL,
  cancelChatGeneration,
  createChat,
  continueIngestJob,
  deleteChat,
  getChatMessages,
  getChats,
  getDocs,
  getHealth,
  getHighlight,
  getIngestJob,
  postChatMessage,
  postChatMessageStream,
  regenerateChatMessage,
  regenerateChatMessageStream,
  renameChat,
  retryIngestJob,
  startIngest,
  updateDoc,
  deleteDoc as deleteDocument,
  uploadDocument,
  type ChatStreamEvent
} from "./api";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import ChatInput from "./components/ChatInput";
import ChatMessage from "./components/ChatMessage";
import UserMessage from "./components/UserMessage";
import SourceViewer from "./components/SourceViewer";
import { useFocusScope, useMediaQuery } from "./hooks/useFocusScope";
import { loadAuthConfig } from "./auth";
import type { ChatHistoryMessage, ChatListItem, ChatResponse, DocItem, HealthResponse, IngestStatusResponse, SourceSelection } from "./types";
import type { SourceLike } from "./components/SourceChip";

type Theme = "dark" | "light";

const THEME_STORAGE_KEY = "biblioai-theme";

type UserTurn = {
  id: string;
  role: "user";
  text: string;
  createdAt?: string;
};

type AssistantTurn = {
  id: string;
  role: "assistant";
  response: ChatResponse | null;
  error?: string;
  createdAt?: string;
};

type Turn = UserTurn | AssistantTurn;

type ActiveGeneration = {
  id: string;
  chatId: string | null;
  controller: AbortController;
};

function makeId(prefix: string): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}`;
}

function makeMessageId(): string {
  return `msg_${crypto.randomUUID().replace(/-/g, "")}`;
}

function makeGenerationId(): string {
  return `gen_${crypto.randomUUID().replace(/-/g, "")}`;
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function formatDate(dateString: string | undefined | null): string {
  if (!dateString) return "";
  const date = new Date(dateString);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString("pt-BR", { day: "2-digit", month: "2-digit", year: "2-digit" });
}

function formatIngestProgress(status: IngestStatusResponse): string {
  const progress = status.progress || {};
  const filesDone = progress.files_done ?? 0;
  const filesTotal = progress.files_total ?? 0;
  const pagesDone = progress.pages_done ?? 0;
  return `${filesDone}/${filesTotal} arquivos · ${pagesDone} páginas processadas`;
}

function readStoredTheme(): Theme {
  if (typeof document !== "undefined" && document.documentElement.dataset.theme === "light") {
    return "light";
  }
  return "dark";
}

function normalizeHistoryMessageToTurn(item: ChatHistoryMessage): Turn | null {
  if (item.role === "user") {
    const question = String(item.content?.question ?? item.content?.text ?? "").trim();
    if (!question) return null;
    return {
      id: item.id,
      role: "user",
      text: question,
      createdAt: item.created_at
    };
  }
  if (item.role === "assistant") {
    const content = item.content as Partial<ChatResponse>;
    if (!content || typeof content !== "object") return null;
    const response: ChatResponse = {
      conversation_id: String(content.conversation_id ?? ""),
      question: String(content.question ?? ""),
      mode: content.mode === "chat" ? "chat" : "search",
      searched_terms: Array.isArray(content.searched_terms) ? content.searched_terms as string[] : [],
      all_references: Array.isArray(content.all_references) ? content.all_references : [],
      not_found: Boolean(content.not_found),
      message: content.message ? String(content.message) : null,
      answer: String(content.answer ?? ""),
      synopsis: String(content.synopsis ?? ""),
      key_points: Array.isArray(content.key_points) ? content.key_points as string[] : [],
      suggested_qa: Array.isArray(content.suggested_qa) ? content.suggested_qa : [],
      claims: Array.isArray(content.claims) ? content.claims : [],
      sources: Array.isArray(content.sources) ? content.sources : []
    };
    return {
      id: item.id,
      role: "assistant",
      response,
      createdAt: item.created_at
    };
  }
  return null;
}

export default function App() {
  const [backendStatus, setBackendStatus] = useState<"connecting" | "online" | "offline">("connecting");
  const [healthInfo, setHealthInfo] = useState<HealthResponse | null>(null);
  const [chats, setChats] = useState<ChatListItem[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [loading, setLoading] = useState(false);
  const [chatHistoryLoading, setChatHistoryLoading] = useState(false);
  const [streamingContent, setStreamingContent] = useState<string>("");
  const [menuChatId, setMenuChatId] = useState<string | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [mobileViewerOpen, setMobileViewerOpen] = useState(false);
  const [chatMode, setChatMode] = useState<'search' | 'chat'>('search'); // 'search' = pesquisa única, 'chat' = memória
  const [readerMode, setReaderMode] = useState(false);
  const [theme, setTheme] = useState<Theme>(readStoredTheme);
  const [appError, setAppError] = useState<string | null>(null);
  const [showLatest, setShowLatest] = useState(false);

  const [docs, setDocs] = useState<DocItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadMessage, setUploadMessage] = useState<string>("");
  const [ingestStatus, setIngestStatus] = useState<IngestStatusResponse | null>(null);

  const [viewerError, setViewerError] = useState<string | null>(null);
  const [viewerSources, setViewerSources] = useState<SourceSelection[]>([]);
  const [viewerIndex, setViewerIndex] = useState(0);
  const [viewerOpenId, setViewerOpenId] = useState(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const messageListRef = useRef<HTMLDivElement | null>(null);
  const activeChatIdRef = useRef<string | null>(null);
  const navigationVersionRef = useRef(0);
  const viewerRequestVersionRef = useRef(0);
  const messagesCacheRef = useRef<Map<string, Turn[]>>(new Map());
  const messageRequestsRef = useRef<Map<string, Promise<Turn[]>>>(new Map());
  const activeGenerationRef = useRef<ActiveGeneration | null>(null);
  const viewerPanelRef = useRef<HTMLElement | null>(null);
  const sidebarRef = useRef<HTMLElement | null>(null);
  const chatPanelRef = useRef<HTMLElement | null>(null);
  const followMessagesRef = useRef(true);
  const mountedRef = useRef(true);
  const compactViewer = useMediaQuery("(max-width: 1100px)");
  const compactSidebar = useMediaQuery("(max-width: 900px)");
  const viewerIsModal = readerMode || (compactViewer && mobileViewerOpen);
  const sidebarIsModal = compactSidebar && mobileSidebarOpen && !viewerIsModal;
  useFocusScope(sidebarIsModal, sidebarRef);
  useFocusScope(viewerIsModal, viewerPanelRef);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  useEffect(() => {
    if (chatPanelRef.current) chatPanelRef.current.inert = viewerIsModal || sidebarIsModal;
    if (sidebarRef.current) sidebarRef.current.inert = viewerIsModal || (compactSidebar && !mobileSidebarOpen);
    if (viewerPanelRef.current) viewerPanelRef.current.inert = sidebarIsModal || (compactViewer && !mobileViewerOpen && !readerMode);
  }, [viewerIsModal, sidebarIsModal, compactSidebar, mobileSidebarOpen, compactViewer, mobileViewerOpen, readerMode]);

  const activeViewerSource = viewerSources.length ? viewerSources[Math.min(viewerIndex, viewerSources.length - 1)] : null;
  const viewerHasSources = viewerSources.length > 0;
  const lanUrl = healthInfo?.lan_url?.trim() || "";
  const enabledDocsCount = docs.filter((doc) => doc.is_enabled).length;

  const backendStatusLabel =
    backendStatus === "online" ? "Conectado" : backendStatus === "offline" ? "Indisponivel" : "Conectando";

  function clearViewer() {
    viewerRequestVersionRef.current += 1;
    setViewerError(null);
    setViewerSources([]);
    setViewerIndex(0);
    setMobileViewerOpen(false);
    setReaderMode(false);
  }

  function closeViewer() {
    viewerRequestVersionRef.current += 1;
    setMobileViewerOpen(false);
    setReaderMode(false);
  }

  async function refreshDocs() {
    const data = await getDocs();
    setDocs(data.docs);
  }

  function fetchChatTurns(chatId: string): Promise<Turn[]> {
    const cached = messagesCacheRef.current.get(chatId);
    if (cached) return Promise.resolve(cached);
    const pending = messageRequestsRef.current.get(chatId);
    if (pending) return pending;

    const request = getChatMessages(chatId).then((payload) => {
      const mapped = payload.messages
        .map(normalizeHistoryMessageToTurn)
        .filter((item): item is Turn => item !== null);
      // A slow prefetch must not overwrite messages sent while it was in flight.
      const current = messagesCacheRef.current.get(chatId);
      if (current) return current;
      messagesCacheRef.current.set(chatId, mapped);
      return mapped;
    }).finally(() => {
      messageRequestsRef.current.delete(chatId);
    });
    messageRequestsRef.current.set(chatId, request);
    return request;
  }

  async function loadMessages(chatId: string) {
    const requestedNavigation = navigationVersionRef.current;
    setChatHistoryLoading(!messagesCacheRef.current.has(chatId));
    try {
      const mapped = await fetchChatTurns(chatId);
      if (
        activeChatIdRef.current === chatId
        && navigationVersionRef.current === requestedNavigation
      ) {
        setTurns(mapped);
      }
    } finally {
      if (activeChatIdRef.current === chatId) setChatHistoryLoading(false);
    }
  }

  function prefetchChat(chatId: string) {
    if (messagesCacheRef.current.has(chatId)) return;
    void fetchChatTurns(chatId).catch(() => undefined);
  }

  async function refreshChats(preferredChatId?: string | null) {
    const requestedNavigation = navigationVersionRef.current;
    const payload = await getChats();
    const list = payload.chats;
    setChats(list);
    if (navigationVersionRef.current !== requestedNavigation) return;
    if (!list.length) {
      setChats([]);
      activeChatIdRef.current = null;
      setActiveChatId(null);
      setTurns([]);
      return;
    }
    setChats(list);
    const nextActive = preferredChatId && list.some((chat) => chat.id === preferredChatId)
      ? preferredChatId
      : list[0].id;
    activeChatIdRef.current = nextActive;
    setActiveChatId(nextActive);
    await loadMessages(nextActive);
    // Aquece as conversas recentes em segundo plano; os cliques seguintes
    // trocam de tela sem aguardar uma nova ida ao banco remoto.
    list.slice(0, 6).forEach((chat) => {
      if (chat.id !== nextActive) prefetchChat(chat.id);
    });
  }

  // Persiste o tema e aplica no <html>, onde os tokens CSS estao definidos.
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Modo privativo pode bloquear storage; o tema segue valido na sessao.
    }
  }, [theme]);

  // Esc fecha, do mais efemero para o mais estrutural.
  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
    if (event.defaultPrevented) return;
    if (menuChatId) {
        setMenuChatId(null);
        return;
      }
      if (mobileViewerOpen || readerMode) {
        closeViewer();
        return;
      }
      if (mobileSidebarOpen) {
        setMobileSidebarOpen(false);
        return;
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [menuChatId, mobileViewerOpen, mobileSidebarOpen, readerMode]);

  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      for (let attempt = 0; attempt < 12; attempt += 1) {
        try {
          const health = await getHealth();
          if (cancelled) return;
          setHealthInfo(health);
          if (health.status === "ok") {
            setBackendStatus("online");
            break;
          }
        } catch {
          if (!cancelled) setBackendStatus("connecting");
        }
        await sleep(1000);
      }
      if (cancelled) return;
      try {
        const health = await getHealth();
        if (cancelled) return;
        setHealthInfo(health);
        setBackendStatus(health.status === "ok" ? "online" : "offline");
      } catch {
        if (!cancelled) setBackendStatus("offline");
      }
      if (cancelled) return;
      try {
        const results = await Promise.allSettled([refreshDocs(), refreshChats(null)]);
        if (!cancelled && results.some((result) => result.status === "rejected")) {
          setAppError("Não foi possível carregar todo o acervo ou histórico. Atualize a página para tentar novamente.");
        }
      } catch {
        if (!cancelled) {
          setDocs([]);
          setChats([]);
          setTurns([]);
        }
      }
    }
    bootstrap().catch(() => {
      if (!cancelled) setBackendStatus("offline");
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const list = messageListRef.current;
    if (list && followMessagesRef.current) list.scrollTop = list.scrollHeight;
  }, [turns, loading, streamingContent]);

  useEffect(() => {
    followMessagesRef.current = true;
    setShowLatest(false);
  }, [activeChatId]);

  function createAndSelectNewChat() {
    navigationVersionRef.current += 1;
    activeChatIdRef.current = null;
    setActiveChatId(null);
    setTurns([]);
    setChatHistoryLoading(false);
    clearViewer();
    setMenuChatId(null);
    setMobileSidebarOpen(false);
  }

  async function handleSelectChat(chatId: string) {
    if (chatId === activeChatIdRef.current) {
      setMenuChatId(null);
      setMobileSidebarOpen(false);
      return;
    }
    navigationVersionRef.current += 1;
    setMenuChatId(null);
    setMobileSidebarOpen(false);
    activeChatIdRef.current = chatId;
    setActiveChatId(chatId);
    setTurns(messagesCacheRef.current.get(chatId) ?? []);
    clearViewer();
    try {
      await loadMessages(chatId);
    } catch {
      if (activeChatIdRef.current === chatId) {
        setChatHistoryLoading(false);
        setTurns([]);
      }
    }
  }

  async function handleRenameChat(chat: ChatListItem) {
    const nextTitle = window.prompt("Novo nome do chat:", chat.title)?.trim();
    if (!nextTitle) return;
    try {
      const updated = await renameChat(chat.id, nextTitle);
      setChats((prev) => prev.map((item) => (item.id === chat.id ? updated : item)));
      setMenuChatId(null);
    } catch {
      setAppError("Não foi possível renomear a conversa. Tente novamente.");
    }
  }

  async function handleDeleteChat(chat: ChatListItem) {
    const confirmed = window.confirm(`Apagar o chat "${chat.title}"?`);
    if (!confirmed) return;
    try {
      await deleteChat(chat.id);
    } catch {
      setAppError("Não foi possível apagar a conversa. Tente novamente.");
      return;
    }
    messagesCacheRef.current.delete(chat.id);
    const remaining = chats.filter((item) => item.id !== chat.id);
    setChats(remaining);
    setMenuChatId(null);
    if (!remaining.length) {
      createAndSelectNewChat();
      return;
    }
    const nextActive = activeChatId === chat.id ? remaining[0].id : activeChatId;
    setChats(remaining);
    if (nextActive) {
      navigationVersionRef.current += 1;
      activeChatIdRef.current = nextActive;
      setActiveChatId(nextActive);
      clearViewer();
      await loadMessages(nextActive);
    }
  }

  async function monitorIngestJob(jobId: string) {
    const cloud = (await loadAuthConfig()).upload_mode === "direct";
    const startedAt = Date.now();
    let state = await getIngestJob(jobId);
    while (mountedRef.current && Date.now() - startedAt <= 60 * 60 * 1000) {
      setIngestStatus(state);
      setUploadMessage(`Preparando seu documento: ${formatIngestProgress(state)}`);
      if (state.progress?.phase === "retry") {
        throw new Error("O processamento foi interrompido. Seu arquivo está salvo; use Retomar processamento para tentar novamente.");
      }
      const statusValue = state.status.toLowerCase();
      if (statusValue === "completed" || statusValue === "completed_with_errors") {
        await refreshDocs();
        if (statusValue === "completed_with_errors") {
          setUploadMessage(`Ingestao concluida com avisos: ${(state.errors || []).join(" | ")}`);
        } else {
          setUploadMessage("Ingestao concluida.");
        }
        return;
      }
      if (statusValue === "failed") {
        throw new Error(`Ingestao falhou: ${(state.errors || []).join(" | ")}`);
      }
      await sleep(cloud ? 500 : 1500);
      if (!mountedRef.current) return;
      // Serverless jobs advance in bounded requests; polling alone never processes them.
      state = cloud ? await continueIngestJob(jobId) : await getIngestJob(jobId);
    }
    if (mountedRef.current) throw new Error("O processamento demorou mais que o esperado. Você pode retomá-lo.");
  }

  async function handleRetryIngest() {
    if (!ingestStatus || uploading) return;
    setUploading(true);
    try {
      if ((await loadAuthConfig()).upload_mode === "direct") await retryIngestJob(ingestStatus.job_id);
      await monitorIngestJob(ingestStatus.job_id);
    } catch (error) {
      setUploadMessage(error instanceof Error ? error.message : "Não foi possível retomar o processamento.");
    } finally {
      setUploading(false);
    }
  }

  async function handleFilesUpload(files: File[]) {
    if (!files.length) return;
    setUploading(true);
    setIngestStatus(null);
    try {
      for (const file of files) {
        setUploadProgress(0);
        setUploadMessage(`Enviando: ${file.name}`);
        const uploaded = await uploadDocument(file, (progress) => setUploadProgress(progress));
        setUploadMessage(`Salvo: ${uploaded.saved_as}`);
        setUploadProgress(100);
        await refreshDocs();
        if (uploaded.job_id) {
          await monitorIngestJob(uploaded.job_id);
        }
      }
    } catch (error) {
      setUploadMessage(error instanceof Error ? error.message : "Falha no upload.");
    } finally {
      setUploading(false);
      setUploadProgress(0);
    }
  }

  async function handleManualIngest() {
    if (backendStatus !== "online") return;
    setUploading(true);
    setUploadMessage("Iniciando ingestao...");
    try {
      const started = await startIngest("docs");
      await monitorIngestJob(started.job_id);
    } catch (error) {
      setUploadMessage(error instanceof Error ? error.message : "Falha ao iniciar ingestao.");
    } finally {
      setUploading(false);
      setUploadProgress(0);
    }
  }

  async function handleToggleDoc(doc: DocItem, enabled: boolean) {
    try {
      const updated = await updateDoc(doc.id, enabled);
      setDocs((prev) => prev.map((item) => (item.id === doc.id ? updated : item)));
    } catch (error) {
      setUploadMessage(error instanceof Error ? error.message : "Falha ao atualizar documento.");
      await refreshDocs();
    }
  }

  async function handleDeleteDoc(doc: DocItem) {
    const confirmed = window.confirm(`Apagar o documento "${doc.file_name}"?`);
    if (!confirmed) return;
    try {
      await deleteDocument(doc.id);
      setDocs((prev) => prev.filter((item) => item.id !== doc.id));
      setUploadMessage(`Documento removido: ${doc.file_name}`);
    } catch (error) {
      setUploadMessage(error instanceof Error ? error.message : "Falha ao apagar documento.");
      await refreshDocs();
    }
  }

  function onFileInputChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = Array.from(event.target.files ?? []);
    event.currentTarget.value = "";
    void handleFilesUpload(selected);
  }

  async function stopActiveGeneration() {
    const active = activeGenerationRef.current;
    if (!active) return;
    activeGenerationRef.current = null;
    active.controller.abort();
    setLoading(false);
    setStreamingContent("");
    if (!active.chatId) return;
    try {
      await cancelChatGeneration(active.chatId, active.id);
    } catch (error) {
      if (!isAbortError(error)) {
        console.warn("Nao foi possivel confirmar o cancelamento no backend.", error);
      }
    }
  }

  async function copyUserMessage(text: string) {
    if (!navigator.clipboard?.writeText) {
      throw new Error("Clipboard nao suportado neste navegador.");
    }
    await Promise.all([
      navigator.clipboard.writeText(text),
      stopActiveGeneration(),
    ]);
  }

  async function consumeChatStream(
    events: AsyncGenerator<ChatStreamEvent, void, unknown>,
    generationId: string
  ): Promise<ChatResponse> {
    let finalResponse: ChatResponse | undefined;
    for await (const event of events) {
      if (activeGenerationRef.current?.id !== generationId) {
        throw new DOMException("Geracao cancelada.", "AbortError");
      }
      if (event.type === "content" && typeof event.content === "string") {
        setStreamingContent((current) => event.replace ? event.content! : current + event.content);
      } else if (event.type === "final" && event.response) {
        finalResponse = event.response;
      } else if (event.type === "error") {
        throw new Error(event.message || "A transmissao da resposta falhou.");
      } else if (event.type === "cancelled") {
        throw new DOMException("Geracao cancelada.", "AbortError");
      }
    }
    if (!finalResponse) {
      throw new Error("A transmissao terminou antes de entregar a resposta final.");
    }
    return finalResponse;
  }

  async function handleSend(question: string, replacementMessageId?: string) {
    if (activeGenerationRef.current) return;
    followMessagesRef.current = true;
    setShowLatest(false);
    const responseMode = chatMode;
    let chatId = activeChatIdRef.current;
    const userTurn: UserTurn = {
      id: replacementMessageId || makeMessageId(),
      role: "user",
      text: question,
    };
    const needsNewChat = !chatId || (responseMode === "search" && turns.length > 0);
    let requestNavigation = navigationVersionRef.current;
    const generation: ActiveGeneration = {
      id: makeGenerationId(),
      chatId,
      controller: new AbortController(),
    };
    activeGenerationRef.current = generation;

    if (needsNewChat) {
      requestNavigation = navigationVersionRef.current + 1;
      navigationVersionRef.current = requestNavigation;
      activeChatIdRef.current = null;
      setActiveChatId(null);
      setTurns([userTurn]);
      setChatHistoryLoading(false);
      clearViewer();
    } else {
      const existingChatId = chatId as string;
      setTurns((prev) => {
        const next = [...prev, userTurn];
        messagesCacheRef.current.set(existingChatId, next);
        return next;
      });
    }
    setLoading(true);
    setStreamingContent("");

    try {
      if (!chatId || needsNewChat) {
        const created = await createChat({
          title: question.substring(0, 60) || (responseMode === "chat" ? "Novo chat" : "Nova pesquisa")
        }, generation.controller.signal);
        chatId = created.id;
        generation.chatId = chatId;
        if (activeGenerationRef.current?.id !== generation.id) return;
        messagesCacheRef.current.set(chatId, [userTurn]);
        setChats((prev) => [created, ...prev.filter((item) => item.id !== created.id)]);
        if (navigationVersionRef.current === requestNavigation) {
          activeChatIdRef.current = chatId;
          setActiveChatId(chatId);
        }
      }

      const requestOptions = {
        generationId: generation.id,
        messageId: userTurn.id,
        signal: generation.controller.signal,
      };
      const finalResponse = responseMode === "chat"
        ? await consumeChatStream(
            postChatMessageStream(chatId, question, responseMode, requestOptions),
            generation.id
          )
        : await postChatMessage(chatId, question, responseMode, requestOptions);
      if (activeGenerationRef.current?.id !== generation.id) return;
      const assistantTurn: AssistantTurn = {
        id: makeId("a"),
        role: "assistant",
        response: finalResponse
      };
      const cachedTurns = messagesCacheRef.current.get(chatId) ?? [userTurn];
      const completedTurns = [...cachedTurns, assistantTurn];
      messagesCacheRef.current.set(chatId, completedTurns);
      if (
        activeChatIdRef.current === chatId
        && navigationVersionRef.current === requestNavigation
      ) {
        setTurns(completedTurns);
      }
      setStreamingContent("");

      void getChats().then((refreshed) => setChats(refreshed.chats)).catch(() => undefined);
    } catch (error) {
      if (isAbortError(error) || activeGenerationRef.current?.id !== generation.id) {
        return;
      }
      const assistantTurn: AssistantTurn = {
        id: makeId("a"),
        role: "assistant",
        response: null,
        error: error instanceof Error ? error.message : "Falha ao consultar o backend."
      };
      if (chatId) {
        const cachedTurns = messagesCacheRef.current.get(chatId) ?? [userTurn];
        const failedTurns = [...cachedTurns, assistantTurn];
        messagesCacheRef.current.set(chatId, failedTurns);
        if (
          activeChatIdRef.current === chatId
          && navigationVersionRef.current === requestNavigation
        ) {
          setTurns(failedTurns);
        }
      } else if (navigationVersionRef.current === requestNavigation) {
        setTurns([userTurn, assistantTurn]);
      }
      setStreamingContent("");
    } finally {
      if (activeGenerationRef.current?.id === generation.id) {
        activeGenerationRef.current = null;
        setLoading(false);
      }
    }
  }

  async function handleEditUserMessage(messageId: string, question: string) {
    await stopActiveGeneration();
    const chatId = activeChatIdRef.current;
    const targetIndex = turns.findIndex(
      (turn) => turn.role === "user" && turn.id === messageId
    );
    if (targetIndex < 0) return;

    const editedTurn: UserTurn = { ...turns[targetIndex] as UserTurn, text: question };
    const baseTurns = [...turns.slice(0, targetIndex), editedTurn];
    setTurns(baseTurns);
    clearViewer();

    if (!chatId) {
      await handleSend(question, messageId);
      return;
    }

    messagesCacheRef.current.set(chatId, baseTurns);
    const responseMode = chatMode;
    const requestNavigation = navigationVersionRef.current;
    const generation: ActiveGeneration = {
      id: makeGenerationId(),
      chatId,
      controller: new AbortController(),
    };
    activeGenerationRef.current = generation;
    setLoading(true);
    setStreamingContent("");

    try {
      const finalResponse = responseMode === "chat"
        ? await consumeChatStream(
            regenerateChatMessageStream(
              chatId,
              messageId,
              question,
              responseMode,
              generation.id,
              generation.controller.signal
            ),
            generation.id
          )
        : await regenerateChatMessage(
            chatId,
            messageId,
            question,
            responseMode,
            generation.id,
            generation.controller.signal
          );
      if (activeGenerationRef.current?.id !== generation.id) return;
      const completedTurns: Turn[] = [
        ...baseTurns,
        { id: makeId("a"), role: "assistant", response: finalResponse },
      ];
      messagesCacheRef.current.set(chatId, completedTurns);
      if (
        activeChatIdRef.current === chatId
        && navigationVersionRef.current === requestNavigation
      ) {
        setTurns(completedTurns);
      }
      void getChats().then((refreshed) => setChats(refreshed.chats)).catch(() => undefined);
    } catch (error) {
      if (isAbortError(error) || activeGenerationRef.current?.id !== generation.id) {
        return;
      }
      const failedTurns: Turn[] = [
        ...baseTurns,
        {
          id: makeId("a"),
          role: "assistant",
          response: null,
          error: error instanceof Error ? error.message : "Falha ao consultar o backend.",
        },
      ];
      messagesCacheRef.current.set(chatId, failedTurns);
      if (activeChatIdRef.current === chatId) setTurns(failedTurns);
    } finally {
      if (activeGenerationRef.current?.id === generation.id) {
        activeGenerationRef.current = null;
        setLoading(false);
      }
    }
  }

  const openSource = useCallback((source: SourceLike, orderedSources: SourceLike[] = [source]) => {
    const requestVersion = ++viewerRequestVersionRef.current;
    setViewerOpenId((current) => current + 1);
    setViewerError(null);
    const uniqueOrderedSources = [...orderedSources, source].filter(
      (item, index, arr) => arr.findIndex((candidate) => candidate.source_id === item.source_id) === index
    );
    const selections: SourceSelection[] = uniqueOrderedSources.map((item) => {
      const sourceQuote = "quote" in item ? item.quote : "";
      const fileName = item.file_name || item.doc_id;
      return {
        sourceId: item.source_id,
        docId: item.doc_id,
        fileName,
        pageNumber: Math.max(1, item.page_start || 1),
        snippet: sourceQuote,
        isPdf: fileName.toLowerCase().endsWith(".pdf"),
        method: "citation",
        highlightQuery: "highlight_query" in item ? item.highlight_query : undefined,
      };
    });
    const nextIndex = Math.max(0, selections.findIndex((item) => item.sourceId === source.source_id));
    setViewerSources(selections);
    setViewerIndex(nextIndex);
    setMobileViewerOpen(true);
    setMobileSidebarOpen(false);
    setReaderMode(true);

    // A fonte abre com os dados da propria citacao. O endpoint de highlight
    // refina apenas o item clicado em segundo plano, sem bloquear o viewer.
    const sourceQuote = "quote" in source ? source.quote : "";
    void getHighlight(source.source_id, sourceQuote)
      .then((details) => {
        if (requestVersion !== viewerRequestVersionRef.current) return;
        const first = details.highlights[0];
        setViewerSources((current) => current.map((item) => {
          if (item.sourceId !== source.source_id) return item;
          return {
            ...item,
            docId: details.doc_id || item.docId,
            pageNumber: first?.page_number ?? details.page_start ?? item.pageNumber,
            snippet: first?.snippet || item.snippet,
            start: first?.start,
            end: first?.end,
            method: details.method || item.method,
          };
        }));
      })
      .catch(() => {
        // A citacao ja contem documento, pagina e trecho suficientes para leitura.
      });
  }, []);

  function renderViewerPanel() {
    return (
      <div className={`viewer-shell ${readerMode ? "viewer-shell-reader" : ""}`}>
        <div className="viewer-topbar">
          <h2 id="viewer-title">{readerMode ? "Leitura" : "Fontes"}</h2>
          <div className="viewer-source-nav">
            {(!readerMode || !compactViewer) && <button
              type="button"
              className="small-action"
              disabled={!viewerHasSources}
              aria-pressed={readerMode}
              onClick={() => setReaderMode((prev) => !prev)}
            >
              {readerMode ? "Ver ao lado" : "Expandir leitura"}
            </button>}
            {viewerSources.length > 1 && <><button
              type="button"
              className="small-action"
              disabled={viewerSources.length < 2}
              aria-label="Fonte anterior"
              onClick={() => {
                if (!viewerHasSources) return;
                setViewerIndex((prev) => (prev - 1 + viewerSources.length) % viewerSources.length);
              }}
            >
              Anterior
            </button>
            <button
              type="button"
              className="small-action"
              disabled={viewerSources.length < 2}
              aria-label="Próxima fonte"
              onClick={() => {
                if (!viewerHasSources) return;
                setViewerIndex((prev) => (prev + 1) % viewerSources.length);
              }}
            >
              Próxima
            </button></>}
            <button
              type="button"
              className={`small-action viewer-sheet-close ${readerMode ? "reader-close" : ""}`}
              onClick={closeViewer}
            >
              Fechar
            </button>
          </div>
        </div>
        {viewerHasSources && !readerMode ? (
          <div className="viewer-source-list">
            {viewerSources.map((item, idx) => (
              <button
                key={`${item.sourceId}-${idx}`}
                type="button"
                className={`viewer-source-pill ${idx === viewerIndex ? "active" : ""}`}
                aria-current={idx === viewerIndex}
                title={`${item.fileName} · p. ${item.pageNumber}`}
                onClick={() => setViewerIndex(idx)}
              >
                {item.fileName} · p. {item.pageNumber}
              </button>
            ))}
          </div>
        ) : !viewerHasSources ? (
          <p className="viewer-empty-tip">Clique em uma citação no chat para abrir a fonte.</p>
        ) : null}
        {viewerError ? <p className="error-text viewer-error">{viewerError}</p> : null}
        <div className="viewer-body">
          <SourceViewer key={viewerOpenId} source={activeViewerSource} readerMode={readerMode} />
        </div>
      </div>
    );
  }

  const activeChat = useMemo(() => chats.find((item) => item.id === activeChatId) ?? null, [chats, activeChatId]);

  async function copyLanUrl() {
    if (!lanUrl) return;
    try {
      await navigator.clipboard.writeText(lanUrl);
    } catch {
      // Keep the link visible even if clipboard access fails.
    }
  }

  return (
    <div className={`app-root ${readerMode ? "reader-mode" : ""} ${viewerHasSources ? "has-sources" : ""}`}>
      {mobileSidebarOpen ? (
        <button
          type="button"
          className="sidebar-backdrop mobile-only"
          aria-label="Fechar menu lateral"
          onClick={() => {
            setMobileSidebarOpen(false);
            setMenuChatId(null);
          }}
        />
      ) : null}

      <aside ref={sidebarRef} className={`sidebar-column ${mobileSidebarOpen ? "open" : ""}`} aria-label="Biblioteca e conversas" role={sidebarIsModal ? "dialog" : undefined} aria-modal={sidebarIsModal || undefined} tabIndex={-1}>
        <div className="sidebar-header">
          <div className="brand">
            <h1>BiblioAI</h1>
            <span className="brand-mark" aria-hidden="true">·</span>
          </div>
          <div className="sidebar-header-actions">
            <button
              type="button"
              className="icon-button"
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
              aria-label={theme === "dark" ? "Mudar para tema claro" : "Mudar para tema escuro"}
              title={theme === "dark" ? "Tema claro" : "Tema escuro"}
            >
              <span aria-hidden="true">{theme === "dark" ? "◐" : "◑"}</span>
            </button>
            <button
              type="button"
              className="icon-button sidebar-close mobile-only"
              aria-label="Fechar menu lateral"
              onClick={() => {
                setMobileSidebarOpen(false);
                setMenuChatId(null);
              }}
            >
              <span aria-hidden="true">✕</span>
            </button>
          </div>
        </div>

        <div className="sidebar-body">
          <button
            type="button"
            className="new-chat-button"
            disabled={backendStatus !== "online"}
            onClick={() => {
              void createAndSelectNewChat();
            }}
          >
            + Novo chat
          </button>

          <div className="mode-toggle" role="group" aria-label="Modo de conversa">
            <button
              type="button"
              className={chatMode === 'search' ? 'active' : ''}
              aria-pressed={chatMode === 'search'}
              onClick={() => setChatMode('search')}
              title="Pesquisa Única: Cada consulta cria um novo chat isolado"
            >
              Pesquisa
            </button>
            <button
              type="button"
              className={chatMode === 'chat' ? 'active' : ''}
              aria-pressed={chatMode === 'chat'}
              onClick={() => setChatMode('chat')}
              title="Chat com Memória: Mantém contexto entre mensagens"
            >
              Chat
            </button>
          </div>

          <div className="sidebar-panel">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.txt,.md"
              multiple
              onChange={onFileInputChange}
              style={{ display: "none" }}
            />
            <div className="sidebar-action-row">
              <button
                type="button"
                className="sidebar-action"
                disabled={backendStatus !== "online" || uploading}
                onClick={() => fileInputRef.current?.click()}
              >
                Adicionar
              </button>
              <button
                type="button"
                className="sidebar-action"
                disabled={backendStatus !== "online" || uploading}
                onClick={() => {
                  void handleManualIngest();
                }}
              >
                Ingerir agora
              </button>
            </div>
            {uploading ? (
              <progress className="upload-progress" max={100} value={uploadProgress} aria-label="Progresso do envio" />
            ) : null}
            {uploadMessage ? (
              <p className="sidebar-status" role="status">
                {uploadMessage}
              </p>
            ) : null}
            {!uploading && ingestStatus && !["completed", "completed_with_errors", "failed"].includes(ingestStatus.status.toLowerCase()) ? (
              <button type="button" className="sidebar-action" onClick={() => void handleRetryIngest()}>Retomar processamento</button>
            ) : null}
          </div>

          <div className="docs-hub">
            <div className="section-head">
              <h2 className="section-label">Acervo</h2>
              <span className="section-count">
                {enabledDocsCount}/{docs.length} ativos
              </span>
            </div>
            <p className="docs-hub-help">Marque os documentos que a IA deve considerar na busca.</p>
            <div className="docs-hub-list">
              {docs.length ? docs.map((doc) => (
                <article key={doc.id} className="docs-hub-item">
                  <label className="docs-hub-toggle">
                    <input
                      type="checkbox"
                      checked={doc.is_enabled}
                      onChange={(event) => {
                        void handleToggleDoc(doc, event.target.checked);
                      }}
                    />
                    <span title={doc.file_name}>{doc.file_name}</span>
                  </label>
                  <button
                    type="button"
                    className="docs-hub-delete"
                    aria-label={`Apagar documento ${doc.file_name}`}
                    onClick={() => {
                      void handleDeleteDoc(doc);
                    }}
                  >
                    Apagar
                  </button>
                </article>
              )) : <p className="sidebar-status">Nenhum documento carregado.</p>}
            </div>
          </div>

          <div className="docs-hub">
            <div className="section-head">
              <h2 className="section-label">Conversas</h2>
              <span className="section-count">{chats.length}</span>
            </div>
            <div className="chat-list">
              {menuChatId ? (
                <button
                  type="button"
                  className="chat-menu-backdrop"
                  aria-label="Fechar menu do chat"
                  onClick={() => setMenuChatId(null)}
                />
              ) : null}
              {chats.map((chat) => (
                <article
                  key={chat.id}
                  className={`chat-list-item ${chat.id === activeChatId ? "active" : ""} ${menuChatId === chat.id ? "menu-open" : ""}`}
                >
                  <button
                    type="button"
                    className="chat-select"
                    aria-current={chat.id === activeChatId}
                    onMouseEnter={() => prefetchChat(chat.id)}
                    onFocus={() => prefetchChat(chat.id)}
                    onClick={() => {
                      void handleSelectChat(chat.id);
                    }}
                  >
                    <span className="chat-title">{chat.title}</span>
                    <span className="chat-date">{formatDate(chat.updated_at || chat.created_at)}</span>
                  </button>
                  <button
                    type="button"
                    className="chat-menu-button"
                    aria-label={`Acoes do chat ${chat.title}`}
                    aria-expanded={menuChatId === chat.id}
                    onClick={(event) => {
                      event.stopPropagation();
                      setMenuChatId((prev) => (prev === chat.id ? null : chat.id));
                    }}
                  >
                    <span aria-hidden="true">⋯</span>
                  </button>
                  {menuChatId === chat.id ? (
                    <div className="chat-menu" onClick={(event) => event.stopPropagation()}>
                      <button
                        type="button"
                        onClick={() => {
                          void handleRenameChat(chat);
                        }}
                      >
                        Renomear
                      </button>
                      <button
                        type="button"
                        className="danger"
                        onClick={() => {
                          void handleDeleteChat(chat);
                        }}
                      >
                        Apagar
                      </button>
                    </div>
                  ) : null}
                </article>
              ))}
            </div>
          </div>
        </div>
      </aside>

      <section className="chat-column" ref={chatPanelRef} aria-label="Conversa">
        <header className="chat-header">
          <div className="chat-header-left">
            <button
              type="button"
              className="hamburger mobile-only"
              aria-label="Abrir menu lateral"
              onClick={() => setMobileSidebarOpen(true)}
            >
              <span aria-hidden="true">☰</span>
            </button>
            <h2>{activeChat?.title || "Novo chat"}</h2>
          </div>
          <div className="chat-header-right">
            <span className="backend-pill" title={`Backend: ${API_BASE_URL}`}>
              <span className={`status-dot ${backendStatus}`} aria-hidden="true" />
              {backendStatusLabel}
            </span>
            <button
              type="button"
              className="small-action viewer-modal-trigger"
              onClick={() => setMobileViewerOpen(true)}
            >
              Fontes
            </button>
          </div>
        </header>

        {lanUrl ? (
          <div className="network-overlay">
            <div className="network-overlay-copy">
              <span className="network-overlay-label">Rede local</span>
              <a className="network-overlay-link" href={lanUrl} target="_blank" rel="noreferrer">
                {lanUrl}
              </a>
            </div>
            <button type="button" className="small-action" onClick={() => void copyLanUrl()}>
              Copiar link
            </button>
          </div>
        ) : null}

        {backendStatus === "connecting" ? <p className="status-line">Conectando ao backend...</p> : null}
        {backendStatus === "offline" ? <p className="status-line error-text">Backend indisponivel.</p> : null}

        {appError ? <div className="app-notice" role="alert"><span>{appError}</span><button type="button" className="small-action" onClick={() => setAppError(null)}>Fechar aviso</button></div> : null}

        <div className="message-list" ref={messageListRef} onScroll={(event) => {
          const list = event.currentTarget;
          const nearBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 100;
          followMessagesRef.current = nearBottom;
          setShowLatest(!nearBottom);
        }}>
          {!turns.length && !chatHistoryLoading ? (
            <div className="turn turn-intro">
              <article className="intro">
                <div className="intro-ornament" aria-hidden="true">❦</div>
                <h3>Seu acervo, novas descobertas</h3>
                <p>Faça uma pergunta e explore respostas com citações. Abra uma fonte para ler a página original com conforto.</p>
                <div className="intro-rule" aria-hidden="true" />
              </article>
            </div>
          ) : null}
          {chatHistoryLoading ? (
            <div className="turn" aria-live="polite">
              <article className="assistant-card typing-card">
                <p>Carregando conversa</p>
              </article>
            </div>
          ) : null}
          {turns.map((turn) => {
            if (turn.role === "user") {
              return (
                <div key={turn.id} className="turn turn-user">
                  <UserMessage
                    messageId={turn.id}
                    text={turn.text}
                    onBeginEdit={stopActiveGeneration}
                    onEdit={handleEditUserMessage}
                    onCopy={copyUserMessage}
                  />
                </div>
              );
            }
            if (turn.error) {
              return (
                <div key={turn.id} className="turn">
                  <article className="assistant-card assistant-card-not-found">
                    <h3>Erro</h3>
                    <p className="error-text">{turn.error}</p>
                  </article>
                </div>
              );
            }
            return (
              <div key={turn.id} className="turn">
                {turn.response ? <ChatMessage response={turn.response} onOpenSource={openSource} /> : null}
              </div>
            );
          })}
          {loading ? (
            <div className="turn">
              <article className="assistant-card typing-card" aria-live="polite">
                <p>{streamingContent ? "Respondendo" : "Consultando o acervo"}</p>
                {streamingContent && (
                  <div className="chat-answer streaming-content">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{streamingContent}</ReactMarkdown>
                  </div>
                )}
              </article>
            </div>
          ) : null}
        </div>

        {showLatest ? <button type="button" className="jump-to-latest small-action" onClick={() => {
          followMessagesRef.current = true;
          const list = messageListRef.current;
          if (list) list.scrollTop = list.scrollHeight;
          setShowLatest(false);
        }}>Ir para a última mensagem ↓</button> : null}

        <ChatInput
          disabled={backendStatus !== "online"}
          isGenerating={loading}
          onSend={handleSend}
          onStop={stopActiveGeneration}
        />
      </section>

      {mobileViewerOpen ? (
        <button
          type="button"
          className="viewer-backdrop"
          aria-label="Fechar painel de fontes"
          onClick={closeViewer}
        />
      ) : null}

      {/* Um unico viewer no DOM. Ate 1100px o CSS o transforma em folha
          inferior — sem duplicar o PDF.js nem o breakpoint em JS. */}
      <aside ref={viewerPanelRef} className={`viewer-column ${mobileViewerOpen ? "open" : ""}`} aria-labelledby="viewer-title" role={viewerIsModal ? "dialog" : undefined} aria-modal={viewerIsModal || undefined} tabIndex={-1}>
        {renderViewerPanel()}
      </aside>
    </div>
  );
}
