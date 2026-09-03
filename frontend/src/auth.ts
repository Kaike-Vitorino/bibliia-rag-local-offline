import { API_BASE_URL } from "./apiBase";

export const AUTH_REQUIRED_EVENT = "biblioai:auth-required";

const SESSION_STORAGE_KEY = "biblioai-auth-session";
const EXPIRY_MARGIN_SECONDS = 60;

export type AuthConfig = {
  required: boolean;
  supabase_url: string;
  publishable_key: string;
  email_suffix: string;
  signup_enabled: boolean;
};

export type AuthSession = {
  accessToken: string;
  refreshToken: string;
  expiresAt: number;
  username: string;
};

export type AuthState = {
  config: AuthConfig;
  session: AuthSession | null;
};

type SupabaseSessionResponse = {
  access_token?: string;
  refresh_token?: string;
  expires_in?: number;
  expires_at?: number;
  user?: {
    email?: string;
    user_metadata?: { username?: string };
  };
  error_description?: string;
  msg?: string;
};

let authConfig: AuthConfig | null = null;
let currentSession: AuthSession | null = null;
let refreshPromise: Promise<AuthSession | null> | null = null;

function readStoredSession(): AuthSession | null {
  try {
    const raw = localStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return null;
    const value = JSON.parse(raw) as Partial<AuthSession>;
    if (
      typeof value.accessToken !== "string" ||
      typeof value.refreshToken !== "string" ||
      typeof value.expiresAt !== "number" ||
      typeof value.username !== "string"
    ) {
      localStorage.removeItem(SESSION_STORAGE_KEY);
      return null;
    }
    return value as AuthSession;
  } catch {
    return null;
  }
}

function saveSession(session: AuthSession | null): void {
  currentSession = session;
  try {
    if (session) {
      localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(session));
    } else {
      localStorage.removeItem(SESSION_STORAGE_KEY);
    }
  } catch {
    // A sessao ainda funciona na memoria quando o storage do navegador e bloqueado.
  }
}

function normalizeSession(body: SupabaseSessionResponse, fallbackUsername: string): AuthSession {
  if (!body.access_token || !body.refresh_token) {
    throw new Error("O servidor nao retornou uma sessao valida.");
  }
  const metadataUsername = body.user?.user_metadata?.username?.trim();
  const emailUsername = body.user?.email?.split("@", 1)[0]?.trim();
  return {
    accessToken: body.access_token,
    refreshToken: body.refresh_token,
    expiresAt: Number(body.expires_at) || Math.floor(Date.now() / 1000) + Number(body.expires_in || 3600),
    username: metadataUsername || emailUsername || fallbackUsername
  };
}

async function authRequest(
  config: AuthConfig,
  grantType: "password" | "refresh_token",
  payload: Record<string, string>
): Promise<SupabaseSessionResponse> {
  const response = await fetch(`${config.supabase_url}/auth/v1/token?grant_type=${grantType}`, {
    method: "POST",
    headers: {
      apikey: config.publishable_key,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload)
  });
  const body = await response.json().catch(() => ({})) as SupabaseSessionResponse;
  if (!response.ok) {
    if (response.status === 400 || response.status === 401) {
      throw new Error("Usuario ou senha incorretos.");
    }
    throw new Error(body.error_description || body.msg || "Nao foi possivel entrar. Tente novamente.");
  }
  return body;
}

export async function loadAuthConfig(): Promise<AuthConfig> {
  if (authConfig) return authConfig;
  const response = await fetch(`${API_BASE_URL}/api/auth/config`, {
    headers: { Accept: "application/json" }
  });
  if (!response.ok) {
    throw new Error("Nao foi possivel carregar a configuracao de acesso.");
  }
  authConfig = await response.json() as AuthConfig;
  return authConfig;
}

async function refreshSession(config: AuthConfig, session: AuthSession): Promise<AuthSession | null> {
  try {
    const body = await authRequest(config, "refresh_token", { refresh_token: session.refreshToken });
    const refreshed = normalizeSession(body, session.username);
    saveSession(refreshed);
    return refreshed;
  } catch {
    saveSession(null);
    return null;
  }
}

export async function initializeAuth(): Promise<AuthState> {
  const config = await loadAuthConfig();
  if (!config.required) {
    saveSession(null);
    return { config, session: null };
  }
  const stored = readStoredSession();
  if (!stored) return { config, session: null };
  currentSession = stored;
  if (stored.expiresAt > Math.floor(Date.now() / 1000) + EXPIRY_MARGIN_SECONDS) {
    return { config, session: stored };
  }
  return { config, session: await refreshSession(config, stored) };
}

export async function signIn(username: string, password: string): Promise<AuthSession> {
  const config = await loadAuthConfig();
  const normalizedUsername = username.trim().toLowerCase();
  if (!normalizedUsername || !password) {
    throw new Error("Informe o usuario e a senha.");
  }
  const suffix = config.email_suffix || "@biblioai.local";
  const email = normalizedUsername.includes("@") ? normalizedUsername : `${normalizedUsername}${suffix}`;
  const body = await authRequest(config, "password", { email, password });
  const session = normalizeSession(body, normalizedUsername);
  saveSession(session);
  return session;
}

export async function getValidAccessToken(): Promise<string | null> {
  if (!currentSession) currentSession = readStoredSession();
  if (!currentSession) return null;
  if (currentSession.expiresAt > Math.floor(Date.now() / 1000) + EXPIRY_MARGIN_SECONDS) {
    return currentSession.accessToken;
  }
  const config = await loadAuthConfig();
  if (!refreshPromise) {
    refreshPromise = refreshSession(config, currentSession).finally(() => {
      refreshPromise = null;
    });
  }
  return (await refreshPromise)?.accessToken ?? null;
}

export function expireSession(): void {
  saveSession(null);
  window.dispatchEvent(new Event(AUTH_REQUIRED_EVENT));
}

export async function signOut(): Promise<void> {
  const session = currentSession ?? readStoredSession();
  const config = authConfig;
  saveSession(null);
  if (!session || !config?.required) return;
  await fetch(`${config.supabase_url}/auth/v1/logout`, {
    method: "POST",
    headers: {
      apikey: config.publishable_key,
      Authorization: `Bearer ${session.accessToken}`
    }
  }).catch(() => undefined);
}
