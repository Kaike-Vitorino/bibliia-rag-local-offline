import { useEffect, useRef, useState, type FormEvent } from "react";

type ChatInputProps = {
  disabled?: boolean;
  isGenerating?: boolean;
  onSend: (question: string) => Promise<void> | void;
  onStop: () => Promise<void> | void;
};

export default function ChatInput({ disabled, isGenerating, onSend, onStop }: ChatInputProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  // Cresce com o conteudo ate o teto definido em CSS (max-height), entao rola.
  useEffect(() => {
    const node = textareaRef.current;
    if (!node) return;
    node.style.height = "auto";
    node.style.height = `${node.scrollHeight}px`;
  }, [value]);

  async function sendCurrentValue() {
    const question = value.trim();
    if (!question || disabled || isGenerating) return;
    setValue("");
    await onSend(question);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    await sendCurrentValue();
  }

  return (
    <form className="composer" onSubmit={handleSubmit}>
      <div className="composer-field">
        <textarea
          ref={textareaRef}
          className="composer-input"
          rows={1}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              void sendCurrentValue();
            }
          }}
          placeholder="Pergunte algo sobre os documentos..."
          disabled={disabled || isGenerating}
          aria-label="Pergunta sobre os documentos"
        />
        <div className="composer-bar">
          <span className="composer-hint">
            <kbd>Enter</kbd> envia · <kbd>Shift</kbd>+<kbd>Enter</kbd> quebra linha
          </span>
          {isGenerating ? (
            <button
              className="composer-send composer-stop"
              type="button"
              aria-label="Parar geração"
              title="Parar geração"
              onClick={() => void onStop()}
            >
              <span aria-hidden="true" />
            </button>
          ) : (
            <button className="composer-send" type="submit" disabled={disabled || !value.trim()}>
              Enviar
            </button>
          )}
        </div>
      </div>
    </form>
  );
}
