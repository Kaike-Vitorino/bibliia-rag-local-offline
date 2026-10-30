import { useEffect, useState, type FormEvent } from "react";
import App from "../App";
import {
  AUTH_REQUIRED_EVENT,
  initializeAuth,
  signIn
} from "../auth";

type GateStatus = "loading" | "login" | "ready" | "error";

export default function AuthGate() {
  const [status, setStatus] = useState<GateStatus>("loading");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setStatus("loading");
    setMessage("");
    initializeAuth()
      .then((state) => {
        if (cancelled) return;
        setStatus(!state.config.required || state.session ? "ready" : "login");
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setMessage(error instanceof Error ? error.message : "Falha ao iniciar a autenticacao.");
        setStatus("error");
      });
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  useEffect(() => {
    function requireLogin() {
      setPassword("");
      setMessage("Sua sessao expirou. Entre novamente.");
      setStatus("login");
    }
    window.addEventListener(AUTH_REQUIRED_EVENT, requireLogin);
    return () => window.removeEventListener(AUTH_REQUIRED_EVENT, requireLogin);
  }, []);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSubmitting(true);
    setMessage("");
    try {
      await signIn(username, password);
      setPassword("");
      setStatus("ready");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Nao foi possivel entrar.");
    } finally {
      setSubmitting(false);
    }
  }

  if (status === "ready") {
    return <App />;
  }

  return (
    <main className="auth-shell">
      <section className="auth-card" aria-busy={status === "loading" || submitting}>
        <div className="auth-brand" aria-hidden="true">B</div>
        <p className="auth-eyebrow">Biblioteca particular</p>
        <h1>BiblioAI</h1>

        {status === "loading" ? (
          <p className="auth-status" role="status">Preparando sua biblioteca...</p>
        ) : status === "error" ? (
          <>
            <p className="auth-error" role="alert">{message}</p>
            <button className="auth-submit" type="button" onClick={() => setAttempt((value) => value + 1)}>
              Tentar novamente
            </button>
          </>
        ) : (
          <form className="auth-form" onSubmit={handleSubmit}>
            <p className="auth-copy">Entre para consultar o acervo e suas conversas.</p>
            <label htmlFor="auth-username">Usuario</label>
            <input
              id="auth-username"
              name="username"
              type="text"
              autoComplete="username"
              autoCapitalize="none"
              spellCheck={false}
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              disabled={submitting}
              autoFocus
              required
            />
            <label htmlFor="auth-password">Senha</label>
            <input
              id="auth-password"
              name="password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              disabled={submitting}
              required
            />
            {message ? <p className="auth-error" role="alert">{message}</p> : null}
            <button className="auth-submit" type="submit" disabled={submitting}>
              {submitting ? "Entrando..." : "Entrar"}
            </button>
          </form>
        )}
      </section>
      <p className="auth-footnote">Acesso restrito</p>
    </main>
  );
}
