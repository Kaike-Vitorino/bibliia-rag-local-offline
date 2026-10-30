import { useEffect, useRef, useState } from "react";
import {
  GlobalWorkerOptions,
  TextLayer,
  getDocument,
  type PDFDocumentProxy,
  type PDFDocumentLoadingTask,
  type RenderTask,
} from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { getValidAccessToken } from "../auth";

GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

type PDFPageViewerProps = {
  pdfUrl: string;
  pageNumber: number;
  snippet: string;
  highlightQuery: string;
  matchIndex: number;
  onPageCount?: (pageCount: number) => void;
  onMatchCount?: (matchCount: number) => void;
  onScaleChange?: (scale: number) => void;
  zoom?: number;
  fitWidth?: boolean;
  maxFitWidth?: number;
};

function normalizeForMatch(text: string): string {
  return text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ").replace(/\s+/g, " ").trim();
}

function extractQueryTerms(query: string): string[] {
  const stopwords = new Set(["que", "como", "para", "isso", "essa", "esse", "tem", "mais", "sobre", "dos", "das", "uma", "umas", "uns", "por", "com", "sem", "ser", "foi", "sao", "so", "ter"]);
  return [...new Set(normalizeForMatch(query).split(" "))]
    .filter((term) => term.length >= 3 && !stopwords.has(term));
}

export default function PDFPageViewer({
  pdfUrl, pageNumber, snippet, highlightQuery, matchIndex,
  onPageCount, onMatchCount, onScaleChange, zoom = 1.35, fitWidth = true, maxFitWidth,
}: PDFPageViewerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const textLayerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const callbacks = useRef({ onPageCount, onMatchCount, onScaleChange });
  callbacks.current = { onPageCount, onMatchCount, onScaleChange };
  const [documentState, setDocumentState] = useState<{ url: string; doc: PDFDocumentProxy } | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [rendering, setRendering] = useState(false);
  const [retry, setRetry] = useState(0);
  const [stageWidth, setStageWidth] = useState(0);
  const [renderVersion, setRenderVersion] = useState(0);
  const [transitionClass, setTransitionClass] = useState("");
  const renderedPage = useRef<{ url: string; page: number } | null>(null);
  const lastScrolledMatch = useRef("");
  const doc = documentState?.url === pdfUrl ? documentState.doc : null;
  const boundedPage = Math.min(Math.max(1, pageNumber), doc?.numPages ?? Infinity);
  // The fitted scale is reported to the toolbar, but must not restart its own render.
  const manualScale = fitWidth ? 1 : zoom;
  const availableWidth = fitWidth ? stageWidth : 0;

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    let frame = 0;
    const observer = new ResizeObserver(([entry]) => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => setStageWidth(Math.floor(entry.contentRect.width)));
    });
    observer.observe(stage);
    return () => { observer.disconnect(); cancelAnimationFrame(frame); };
  }, []);

  useEffect(() => {
    let cancelled = false;
    let task: PDFDocumentLoadingTask | undefined;
    setLoading(true);
    setLoadError(null);
    setDocumentState(null);
    renderedPage.current = null;
    lastScrolledMatch.current = "";
    callbacks.current.onPageCount?.(0);
    callbacks.current.onMatchCount?.(0);
    async function loadPdf() {
      try {
        const token = await getValidAccessToken();
        if (cancelled) return;
        task = getDocument({ url: pdfUrl, httpHeaders: token ? { Authorization: `Bearer ${token}` } : undefined });
        const loaded = await task.promise;
        if (cancelled) return;
        setDocumentState({ url: pdfUrl, doc: loaded });
        callbacks.current.onPageCount?.(loaded.numPages);
      } catch {
        if (!cancelled) setLoadError("Não foi possível abrir o PDF. Tente novamente ou abra a opção Texto legível.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    void loadPdf();
    return () => {
      cancelled = true;
      // Also abort outstanding network requests and release the previous PDF worker.
      void task?.destroy().catch(() => undefined);
    };
  }, [pdfUrl, retry]);

  useEffect(() => {
    if (!doc || (fitWidth && availableWidth <= 0)) return;
    let cancelled = false;
    let renderTask: RenderTask | undefined;
    let layer: TextLayer | undefined;
    setRendering(true);
    setLoadError(null);
    setTransitionClass("");
    callbacks.current.onMatchCount?.(0);

    async function renderPage() {
      const page = await doc!.getPage(boundedPage);
      if (cancelled) return;
      const original = page.getViewport({ scale: 1 });
      const fittedWidth = Math.min(availableWidth, maxFitWidth ?? Infinity);
      const scale = fitWidth ? Math.max(0.2, Math.min(3, fittedWidth / original.width)) : manualScale;
      const viewport = page.getViewport({ scale });
      // Preserve sharp text on Retina screens while bounding memory on large pages.
      const outputScale = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(12_000_000 / (viewport.width * viewport.height)));
      const buffer = document.createElement("canvas");
      buffer.width = Math.ceil(viewport.width * outputScale);
      buffer.height = Math.ceil(viewport.height * outputScale);
      const context = buffer.getContext("2d");
      if (!context) throw new Error("Canvas indisponível");
      renderTask = page.render({
        canvasContext: context,
        viewport,
        transform: outputScale === 1 ? undefined : [outputScale, 0, 0, outputScale, 0, 0],
      });
      const [, textContent] = await Promise.all([renderTask.promise, page.getTextContent()]);
      if (cancelled) return;
      const textContainer = document.createElement("div");
      textContainer.className = "pdf-text-layer";
      textContainer.style.setProperty("--scale-factor", String(scale));
      layer = new TextLayer({ textContentSource: textContent, container: textContainer, viewport });
      await layer.render();
      if (cancelled) return;

      const canvas = canvasRef.current;
      const textHost = textLayerRef.current;
      const stage = stageRef.current;
      if (!canvas || !textHost || !stage) return;
      // Commit canvas and selection layer together; cancelled renders never touch the visible page.
      canvas.width = buffer.width;
      canvas.height = buffer.height;
      canvas.style.width = `${viewport.width}px`;
      canvas.style.height = `${viewport.height}px`;
      canvas.getContext("2d")?.drawImage(buffer, 0, 0);
      textHost.replaceChildren(textContainer);
      const previous = renderedPage.current;
      if (!previous || previous.url !== pdfUrl || previous.page !== boundedPage) {
        stage.scrollTop = 0;
        stage.scrollLeft = 0;
        if (previous?.url === pdfUrl) setTransitionClass(boundedPage > previous.page ? "page-transition-next" : "page-transition-prev");
      }
      renderedPage.current = { url: pdfUrl, page: boundedPage };
      callbacks.current.onScaleChange?.(scale);
      setRenderVersion((version) => version + 1);
      setRendering(false);
    }
    void renderPage().catch(() => {
      if (!cancelled) {
        setRendering(false);
        setLoadError("Não foi possível exibir esta página. Tente novamente ou leia o texto extraído.");
      }
    });
    return () => { cancelled = true; renderTask?.cancel(); layer?.cancel(); };
  }, [doc, pdfUrl, boundedPage, fitWidth, availableWidth, manualScale, maxFitWidth]);

  // Moving between matches never rerenders the PDF or downloads the document again.
  useEffect(() => {
    if (renderedPage.current?.url !== pdfUrl || renderedPage.current.page !== boundedPage) return;
    const spans = Array.from(textLayerRef.current?.querySelectorAll<HTMLSpanElement>("span:not(.markedContent)") ?? []);
    const terms = extractQueryTerms(highlightQuery || snippet);
    const matches = spans.filter((span) => {
      span.classList.remove("matched-highlight", "active-highlight");
      const text = normalizeForMatch(span.textContent ?? "");
      return terms.some((term) => text.includes(term));
    });
    callbacks.current.onMatchCount?.(matches.length);
    matches.forEach((span) => span.classList.add("matched-highlight"));
    if (!matches.length) return;
    const anchor = matches[((matchIndex % matches.length) + matches.length) % matches.length];
    anchor.classList.add("active-highlight");
    const selectionKey = `${pdfUrl}:${boundedPage}:${highlightQuery || snippet}:${matchIndex}`;
    const stage = stageRef.current;
    if (stage && lastScrolledMatch.current !== selectionKey) {
      lastScrolledMatch.current = selectionKey;
      const anchorBounds = anchor.getBoundingClientRect();
      const stageBounds = stage.getBoundingClientRect();
      stage.scrollTo({
        top: stage.scrollTop + anchorBounds.top - stageBounds.top - stage.clientHeight / 3,
        behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      });
    }
  }, [renderVersion, pdfUrl, boundedPage, highlightQuery, snippet, matchIndex]);

  const busy = loading || rendering;
  return (
    <div className="pdf-viewer">
      <div className="pdf-status" role="status" aria-live="polite">
        {busy ? <span>{loading ? "Abrindo documento…" : `Preparando página ${boundedPage}…`}</span> :
          !loadError && doc ? <span>Página {boundedPage} de {doc.numPages} · selecione um trecho para copiar</span> : null}
      </div>
      <div ref={stageRef} className={`pdf-stage ${transitionClass} ${busy ? "is-rendering" : ""} ${loadError ? "has-error" : ""}`}
        tabIndex={0} role="region" aria-label={`Página ${boundedPage} do PDF`} aria-busy={busy}>
        {busy && <div className="pdf-loading-indicator" aria-hidden="true"><span />Carregando página</div>}
        {loadError && <div className="reader-error" role="alert"><p>{loadError}</p><button type="button" onClick={() => setRetry((value) => value + 1)}>Tentar novamente</button></div>}
        <div className="pdf-page-surface" onAnimationEnd={() => setTransitionClass("")} aria-hidden={busy || !!loadError}>
          <canvas ref={canvasRef} aria-hidden="true" />
          <div ref={textLayerRef} className="pdf-text-host" />
        </div>
      </div>
    </div>
  );
}
