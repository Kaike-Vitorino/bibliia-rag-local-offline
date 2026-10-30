import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const key = "biblioai-auth-session";
const config = {
  required: true,
  supabase_url: "https://auth.example.invalid",
  publishable_key: "public-test-key",
  email_suffix: "@biblioai.local",
  signup_enabled: false
};
const storedSession = (seconds = -10) => ({
  accessToken: "old-access",
  refreshToken: "old-refresh",
  expiresAt: Math.floor(Date.now() / 1000) + seconds,
  username: "reader"
});
const tokenResponse = (prefix = "new") => Response.json({
  access_token: `${prefix}-access`,
  refresh_token: `${prefix}-refresh`,
  expires_in: 3600
});

async function loadAuth(t, session, handler) {
  const storage = new Map(session ? [[key, JSON.stringify(session)]] : []);
  const previousStorage = globalThis.localStorage;
  const previousWindow = globalThis.window;
  globalThis.localStorage = {
    getItem: (name) => storage.get(name) ?? null,
    setItem: (name, value) => storage.set(name, value),
    removeItem: (name) => storage.delete(name)
  };
  globalThis.window = new EventTarget();
  t.after(() => {
    globalThis.localStorage = previousStorage;
    globalThis.window = previousWindow;
  });
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url.endsWith("/api/auth/config")) return Response.json(config);
    return handler(url, options);
  });
  const source = (await readFile(new URL("../src/auth.ts", import.meta.url), "utf8"))
    .replace('import { API_BASE_URL } from "./apiBase";', 'const API_BASE_URL = "https://app.example.invalid";');
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 }
  });
  const auth = await import(`data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}#${crypto.randomUUID()}`);
  return { auth, storage };
}

test("temporary refresh failures preserve the session and allow retry", async (t) => {
  let attempt = 0;
  const session = storedSession();
  const { auth, storage } = await loadAuth(t, session, () => {
    attempt += 1;
    return attempt === 1 ? new Response("unavailable", { status: 503 }) : tokenResponse();
  });
  await assert.rejects(auth.initializeAuth(), /renovar a sessao/);
  assert.deepEqual(JSON.parse(storage.get(key)), session);
  assert.equal(await auth.getValidAccessToken(), "new-access");
});

test("an unexpired access token remains usable during a network outage", async (t) => {
  const { auth, storage } = await loadAuth(t, storedSession(30), () => {
    throw new TypeError("Failed to fetch");
  });
  const state = await auth.initializeAuth();
  assert.equal(state.session.accessToken, "old-access");
  assert.equal(await auth.getValidAccessToken(), "old-access");
  assert.ok(storage.has(key));
});

test("invalid refresh tokens clear credentials and request login", async (t) => {
  const { auth, storage } = await loadAuth(t, storedSession(), () =>
    Response.json({ msg: "Invalid refresh token" }, { status: 400 })
  );
  let events = 0;
  window.addEventListener(auth.AUTH_REQUIRED_EVENT, () => { events += 1; });
  assert.equal((await auth.initializeAuth()).session, null);
  assert.equal(storage.has(key), false);
  assert.equal(events, 1);
});

test("concurrent initialization and API requests share one token refresh", async (t) => {
  let finish;
  let started;
  const waiting = new Promise((resolve) => { started = resolve; });
  let refreshes = 0;
  const { auth } = await loadAuth(t, storedSession(), () => {
    refreshes += 1;
    started();
    return new Promise((resolve) => { finish = resolve; });
  });
  const first = auth.initializeAuth();
  await waiting;
  const second = auth.initializeAuth();
  const request = auth.getValidAccessToken();
  finish(tokenResponse());
  assert.equal((await first).session.accessToken, "new-access");
  assert.equal((await second).session.accessToken, "new-access");
  assert.equal(await request, "new-access");
  assert.equal(refreshes, 1);
});

test("an in-flight refresh cannot restore a signed-out session", async (t) => {
  let finish;
  let started;
  const waiting = new Promise((resolve) => { started = resolve; });
  const { auth, storage } = await loadAuth(t, storedSession(), (url) => {
    if (url.endsWith("/logout")) return new Response(null, { status: 204 });
    started();
    return new Promise((resolve) => { finish = resolve; });
  });
  const pending = auth.initializeAuth();
  await waiting;
  await auth.signOut();
  finish(tokenResponse());
  assert.equal((await pending).session, null);
  assert.equal(await auth.getValidAccessToken(), null);
  assert.equal(storage.has(key), false);
});

test("an old refresh cannot overwrite a newer login", async (t) => {
  let finish;
  let started;
  const waiting = new Promise((resolve) => { started = resolve; });
  const { auth, storage } = await loadAuth(t, storedSession(), (url) => {
    if (url.includes("grant_type=password")) return tokenResponse("signed-in");
    started();
    return new Promise((resolve) => { finish = resolve; });
  });
  const pending = auth.initializeAuth();
  await waiting;
  await auth.signIn("another-reader", "test-password");
  finish(tokenResponse("stale"));
  assert.equal((await pending).session.accessToken, "signed-in-access");
  assert.equal(JSON.parse(storage.get(key)).accessToken, "signed-in-access");
});
