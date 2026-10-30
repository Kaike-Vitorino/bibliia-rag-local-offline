import { Suspense, lazy, useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { getPageText, getPdfUrl } from "../api";
import type { SourceSelection } from "../types";

// Load PDF.js only after the first PDF citation is opened.
const PDFPageViewer = lazy(() => import("./PDFPageViewer"));

type SourceViewerProps = {
  source: SourceSelection | null;
  onClose?: () => void;
  readerMode?: boolean;
};

export default function SourceViewer({ source, onClose, readerMode = false }: SourceViewerProps) {
  const panelRef = useRef<HTMLElement>(null);
  const userNavigated = useRef(false);
  const pageInputId = useId();
  const [pageNumber, setPageNumber] = useState(source?.pageNumber || 1);
  const [pageInput, setPageInput] = useState(String(source?.pageNumber || 1));
  const [pageCount, setPageCount] = useState(0);
  const [matchIndex, setMatchIndex] = useState(0);
  const [matchCount, setMatchCount] = useState(0);
  const [mode, setMode] = useState<"pdf" | "text">("pdf");
  const [textPageContent, setTextPageContent] = useState("");
  const [textLoading, setTextLoading] = useState(false);
  const [textError, setTextError] = useState<string | null>(null);
  const [textRetry, setTextRetry] = useState(0);
  const [textSize, setTextSize] = useState(20);
  const [zoom, setZoom] = useState(1.35);
  const [fitWidth, setFitWidth] = useState(true);
  const [copyStatus, setCopyStatus] = useState("");
  const showPdf = !!source?.isPdf && mode === "pdf";

  useEffect(() => {
    userNavigated.current = false;
    setPageNumber(Math.max(1, source?.pageNumber || 1));
    setMatchIndex(0);
    setMatchCount(0);
    setCopyStatus("");
  }, [source?.docId, source?.sourceId]);

  useEffect(() => {
    // A delayed citation refinement must not interrupt someone already reading another page.
    if (!userNavigated.current) setPageNumber(Math.max(1, source?.pageNumber || 1));
  }, [source?.pageNumber]);

  useEffect(() => {
    setPageCount(0);
    setMode("pdf");
    setFitWidth(true);
  }, [source?.docId]);

  useEffect(() => {
    if (pageCount > 0) setPageNumber((current) => Math.min(current, pageCount));
  }, [pageCount]);

  useEffect(() => {
    setPageInput(String(pageNumber));
    setMatchIndex(0);
    setCopyStatus("");
  }, [pageNumber]);

  useEffect(() => {
    if (!copyStatus) return;
    const timer = window.setTimeout(() => setCopyStatus(""), 4000);
    return () => window.clearTimeout(timer);
  }, [copyStatus]);

  useEffect(() => {
    if (!source || showPdf) return;
    let cancelled = false;
    setTextLoading(true);
    setTextError(null);
    setTextPageContent("");
    void getPageText(source.docId, pageNumber).then((data) => {
      if (!cancelled) setTextPageContent(data.text || "");
    }).catch(() => {
      if (!cancelled) setTextError("Não foi possível carregar o texto desta página.");
    }).finally(() => {
      if (!cancelled) setTextLoading(false);
    });
    return () => { cancelled = true; };
  }, [source?.docId, showPdf, pageNumber, textRetry]);

  async function copySelectedText() {
    const selection = window.getSelection();
    const text = selection?.toString().trim() || "";
    if (!text || !selection?.anchorNode || !selection.focusNode ||
      !panelRef.current?.contains(selection.anchorNode) || !panelRef.current.contains(selection.focusNode)) {
      setCopyStatus("Selecione um trecho desta página para copiar.");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      setCopyStatus("Trecho copiado.");
    } catch {
      setCopyStatus("Use Ctrl+C ou ⌘C para copiar o trecho selecionado.");
    }
  }

  const canGoPrevPage = pageNumber > 1;
  const canGoNextPage = !!source?.isPdf && pageCount > 0 && pageNumber < pageCount;

  function goToPage(next: number) {
    const bounded = Math.max(1, Math.min(next, pageCount || pageNumber));
    if (bounded !== pageNumber) userNavigated.current = true;
    setPageNumber(bounded);
  }

  function commitPageInput() {
    const next = Number(pageInput);
    if (Number.isInteger(next) && next > 0) goToPage(next);
    setPageInput(String(Number.isInteger(next) && next > 0 ? Math.max(1, Math.min(next, pageCount || pageNumber)) : pageNumber));
  }

  function handleKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.defaultPrevented) return;
    const target = event.target as HTMLElement;
    if (target.closest("input, textarea, select, [contenteditable='true']") || window.getSelection()?.toString()) return;
    if (event.key === "ArrowLeft" && canGoPrevPage) {
      event.preventDefault();
      goToPage(pageNumber - 1);
    } else if (event.key === "ArrowRight" && canGoNextPage) {
      event.preventDefault();
      goToPage(pageNumber + 1);
    }
  }

  if (!source) {
    return <aside className={`source-panel empty ${readerMode ? "reader-mode" : ""}`}>
      <h2>Leia junto com a fonte</h2>
      <p>Selecione uma citação na resposta para abrir o documento na página correspondente.</p>
    </aside>;
  }

  return (
    <aside ref={panelRef} className={`source-panel ${readerMode ? "reader-mode" : ""}`} aria-label={`Leitor de ${source.fileName}`} onKeyDown={handleKeyDown}>
      <div className="reader-document-heading">
        <p className="source-meta" title={source.fileName}><strong>{source.fileName}</strong></p>
        {onClose && <button className="close-button" type="button" onClick={onClose}>Fechar</button>}
      </div>
      <div className="source-controls reader-primary-controls">
        <nav className="reader-page-nav" aria-label="Páginas do documento">
          <button type="button" disabled={!canGoPrevPage} onClick={() => goToPage(pageNumber - 1)} aria-label="Página anterior" title="Página anterior (←)">
            <span aria-hidden="true">←</span>
          </button>
          <form className="reader-page-form" onSubmit={(event) => { event.preventDefault(); commitPageInput(); }}>
            <label htmlFor={pageInputId}>Página</label>
            <input id={pageInputId} type="text" inputMode="numeric" pattern="[0-9]*" value={pageInput}
              aria-label="Número da página" onChange={(event) => setPageInput(event.target.value)} onBlur={commitPageInput}
              onKeyDown={(event) => { if (event.key === "Escape") { setPageInput(String(pageNumber)); event.stopPropagation(); } }} />
            <span className="reader-page-total">{pageCount ? `de ${pageCount}` : source.isPdf ? "…" : "de 1"}</span>
          </form>
          <button type="button" disabled={!canGoNextPage} onClick={() => goToPage(pageNumber + 1)} aria-label="Próxima página" title="Próxima página (→)">
            <span aria-hidden="true">→</span>
          </button>
        </nav>
        {source.isPdf && <div className="reader-view-switch" role="group" aria-label="Visualização do documento">
          <button type="button" aria-pressed={showPdf} onClick={() => setMode("pdf")}>PDF original</button>
          <button type="button" aria-pressed={!showPdf} onClick={() => setMode("text")}>Texto legível</button>
        </div>}
      </div>
      <div className="source-controls reader-tools">
        {showPdf ? <div className="zoom-controls" role="group" aria-label="Zoom da página">
          <button type="button" aria-label="Diminuir zoom" disabled={!fitWidth && zoom <= 0.5} onClick={() => { setFitWidth(false); setZoom((current) => Math.max(0.5, current - 0.15)); }}>−</button>
          <output aria-label="Zoom atual">{Math.round(zoom * 100)}%</output>
          <button type="button" aria-label="Aumentar zoom" disabled={zoom >= 3} onClick={() => { setFitWidth(false); setZoom((current) => Math.min(3, current + 0.15)); }}>+</button>
          <button type="button" aria-pressed={fitWidth} onClick={() => setFitWidth(true)} title="Ajustar à largura disponível">Ajustar largura</button>
        </div> : <div className="zoom-controls" role="group" aria-label="Tamanho do texto">
          <button type="button" aria-label="Diminuir texto" disabled={textSize <= 16} onClick={() => setTextSize((size) => Math.max(16, size - 2))}>A−</button>
          <output aria-label="Tamanho do texto">{textSize}px</output>
          <button type="button" aria-label="Aumentar texto" disabled={textSize >= 30} onClick={() => setTextSize((size) => Math.min(30, size + 2))}>A+</button>
        </div>}
        {showPdf && <button className="reader-match-button" type="button" disabled={!matchCount}
          onClick={() => setMatchIndex((index) => index + 1)} title="Ir para o próximo destaque na página">
          {matchCount ? `Destaque ${(matchIndex % matchCount) + 1}/${matchCount}` : "Sem destaques"}
        </button>}
        <button className="reader-copy-button" type="button" onClick={() => { void copySelectedText(); }}>Copiar seleção</button>
      </div>
      {copyStatus && <p className="reader-copy-status" role="status">{copyStatus}</p>}
      {!readerMode && source.snippet && <details className="source-snippet-details"><summary>Trecho citado</summary><p className="source-snippet">{source.snippet}</p></details>}
      {source.isPdf && <div className="reader-pdf-pane" hidden={!showPdf}>
        <Suspense fallback={<p className="pdf-status" role="status">Preparando leitor de PDF…</p>}>
          <PDFPageViewer pdfUrl={getPdfUrl(source.docId)} pageNumber={pageNumber} snippet={source.snippet}
            highlightQuery={source.highlightQuery || ""} matchIndex={matchIndex} onPageCount={setPageCount}
            onMatchCount={setMatchCount} onScaleChange={setZoom} zoom={zoom} fitWidth={fitWidth} maxFitWidth={readerMode ? 1040 : undefined} />
        </Suspense>
      </div>}
      {!showPdf && <div className="text-source-panel" aria-busy={textLoading}>
        {textLoading && <p role="status">Carregando texto da página…</p>}
        {textError && <div className="reader-error" role="alert"><p>{textError}</p><button type="button" onClick={() => setTextRetry((count) => count + 1)}>Tentar novamente</button></div>}
        {!textLoading && !textError && <>
          <p className="reader-text-caption">Página {pageNumber}{source.isPdf ? " · texto extraído do documento" : " · documento de texto"}</p>
          <div key={`${source.docId}:${pageNumber}`} className="text-source-content" style={{ fontSize: `${textSize}px` }} tabIndex={0} role="region" aria-label={`Texto da página ${pageNumber}`}>
            {textPageContent || "Esta página não tem texto extraído. Consulte o PDF original para ver imagens ou páginas digitalizadas."}
          </div>
        </>}
      </div>}
      <p className="reader-keyboard-hint">Use ← e → para virar a página quando o leitor estiver em foco.</p>
    </aside>
  );
}
