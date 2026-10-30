import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

async function setup(t, { status = 200, mode = "direct" } = {}) {
  const calls = [];
  const uploads = [];
  class Request {
    upload = {};
    headers = {};
    status = status;
    responseText = JSON.stringify({ ok: true, saved_as: "book.pdf" });
    open(method, url) { this.method = method; this.url = url; }
    setRequestHeader(name, value) { this.headers[name] = value; }
    send(body) {
      uploads.push({ method: this.method, url: this.url, headers: this.headers, body });
      queueMicrotask(() => this.onload());
    }
  }
  const previous = globalThis.XMLHttpRequest;
  globalThis.XMLHttpRequest = Request;
  t.after(() => { globalThis.XMLHttpRequest = previous; });
  t.mock.method(globalThis, "fetch", async (url, options) => {
    calls.push({ url, options });
    if (url.endsWith("/prepare")) return Response.json({
      upload_url: "https://storage.example.invalid/scoped-upload",
      upload_token: "ticket", method: "PUT", headers: { "Content-Type": "application/pdf", "x-upsert": "false" }
    });
    return Response.json({ ok: true, job_id: "job-1" });
  });
  const source = (await readFile(new URL("../src/api.ts", import.meta.url), "utf8"))
    .replace(/import \{[^\n]+\} from "\.\/auth";/, `const expireSession = () => {}; const getValidAccessToken = async () => 'app-token'; const loadAuthConfig = async () => ({upload_mode:'${mode}',upload_max_bytes:10000000});`)
    .replace('import { API_BASE_URL } from "./apiBase";', 'const API_BASE_URL = "https://app.example.invalid";')
    .replace('import { readJsonLines } from "./stream";', 'const readJsonLines = () => {};');
  const { outputText } = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } });
  const api = await import(`data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}#${crypto.randomUUID()}`);
  return { api, calls, uploads };
}

test("large cloud files go to Storage; only authenticated metadata goes to the app", async (t) => {
  const { api, calls, uploads } = await setup(t);
  const file = new File([new Uint8Array(5 * 1024 * 1024)], "book.pdf", { type: "application/pdf" });
  const result = await api.uploadDocument(file);
  assert.equal(result.job_id, "job-1");
  assert.equal(calls.length, 2);
  for (const { options } of calls) {
    assert.equal(options.headers.get("Authorization"), "Bearer app-token");
    assert.ok(options.body.length < 1000);
  }
  assert.equal(uploads[0].method, "PUT");
  assert.equal(uploads[0].body, file);
  assert.equal(uploads[0].headers.Authorization, undefined);
  assert.equal(uploads[0].headers["x-upsert"], "false");
});

test("failed Storage writes do not register an ingestion job", async (t) => {
  const { api, calls } = await setup(t, { status: 503 });
  await assert.rejects(api.uploadDocument(new File(["%PDF"], "book.pdf")), /HTTP 503/);
  assert.equal(calls.length, 1);
});

test("local uploads keep authenticated multipart behavior", async (t) => {
  const { api, calls, uploads } = await setup(t, { mode: "multipart" });
  await api.uploadDocument(new File(["%PDF"], "book.pdf"));
  assert.equal(calls.length, 0);
  assert.equal(uploads[0].method, "POST");
  assert.ok(uploads[0].body instanceof FormData);
  assert.equal(uploads[0].headers.Authorization, "Bearer app-token");
});

test("empty, unsupported and oversized files fail before any request", async (t) => {
  const { api, calls, uploads } = await setup(t);
  for (const file of [new File([], "book.pdf"), new File(["data"], "book.exe"), new File([new Uint8Array(10000001)], "book.pdf")]) {
    await assert.rejects(api.uploadDocument(file));
  }
  assert.equal(calls.length + uploads.length, 0);
});
