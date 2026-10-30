import { useEffect, useRef, useState, type KeyboardEvent } from "react";

type UserMessageProps = {
  messageId: string;
  text: string;
  onBeginEdit: () => Promise<void> | void;
  onEdit: (messageId: string, text: string) => Promise<void> | void;
  onCopy: (text: string) => Promise<void> | void;
};

function PencilIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path d="M4 20h4l10.7-10.7a1.9 1.9 0 0 0 0-2.7l-1.3-1.3a1.9 1.9 0 0 0-2.7 0L4 16v4Z" />
      <path d="m13.5 6.5 4 4" />
    </svg>
  );
}

function CopyIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <rect x="8" y="8" width="11" height="11" rx="2" />
      <path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2" />
    </svg>
  );
}

export default function UserMessage({
  messageId,
  text,
  onBeginEdit,
  onEdit,
  onCopy,
}: UserMessageProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(text);
  const [copied, setCopied] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const copiedTimerRef = useRef<number | null>(null);

  useEffect(() => () => {
    if (copiedTimerRef.current !== null) window.clearTimeout(copiedTimerRef.current);
  }, []);

  useEffect(() => {
    if (!editing) setDraft(text);
  }, [editing, text]);

  useEffect(() => {
    if (!editing) return;
    const node = textareaRef.current;
    if (!node) return;
    node.focus();
    node.setSelectionRange(node.value.length, node.value.length);
    node.style.height = "auto";
    node.style.height = `${node.scrollHeight}px`;
  }, [editing]);

  function submitEdit() {
    const nextText = draft.trim();
    if (!nextText) return;
    setEditing(false);
    void onEdit(messageId, nextText);
  }

  function handleEditKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      setDraft(text);
      setEditing(false);
      return;
    }
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submitEdit();
    }
  }

  return (
    <div className={`user-message ${editing ? "editing" : ""}`}>
      <article className="user-bubble">
        {editing ? (
          <textarea
            ref={textareaRef}
            className="user-edit-input"
            value={draft}
            rows={1}
            aria-label="Editar mensagem"
            onChange={(event) => {
              setDraft(event.target.value);
              event.currentTarget.style.height = "auto";
              event.currentTarget.style.height = `${event.currentTarget.scrollHeight}px`;
            }}
            onKeyDown={handleEditKeyDown}
          />
        ) : (
          text
        )}
      </article>

      {editing ? (
        <div className="user-edit-actions">
          <span>Enter envia · Shift+Enter quebra linha</span>
          <button type="button" className="small-action" onClick={() => setEditing(false)}>
            Cancelar
          </button>
          <button
            type="button"
            className="small-action user-edit-submit"
            disabled={!draft.trim()}
            onClick={submitEdit}
          >
            Enviar
          </button>
        </div>
      ) : (
        <div className="user-message-actions" aria-label="Ações da mensagem">
          <button
            type="button"
            className="message-icon-action"
            aria-label="Editar mensagem"
            title="Editar mensagem"
            onClick={() => {
              void onBeginEdit();
              setDraft(text);
              setEditing(true);
            }}
          >
            <PencilIcon />
          </button>
          <button
            type="button"
            className="message-icon-action"
            aria-label="Copiar mensagem"
            title={copied ? "Mensagem copiada" : "Copiar mensagem"}
            onClick={() => {
              void Promise.resolve(onCopy(text)).then(() => {
                setCopied(true);
                if (copiedTimerRef.current !== null) {
                  window.clearTimeout(copiedTimerRef.current);
                }
                copiedTimerRef.current = window.setTimeout(() => setCopied(false), 1400);
              }).catch((error) => {
                console.warn("Nao foi possivel copiar a mensagem.", error);
              });
            }}
          >
            <CopyIcon />
          </button>
        </div>
      )}
    </div>
  );
}
