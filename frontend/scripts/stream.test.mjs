import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const source = await readFile(new URL("../src/stream.ts", import.meta.url), "utf8");
const { outputText } = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 }
});
const { readJsonLines } = await import(`data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}`);
const encode = (text) => new TextEncoder().encode(text);
const collect = async (stream) => {
  const result = [];
  for await (const event of readJsonLines(stream)) result.push(event);
  return result;
};

test("reads UTF-8 split across bytes, CRLF and a final event without a newline", async () => {
  const events = [{ type: "content", content: "citações 📚" }, { type: "final", response: { answer: "Sim" } }];
  const bytes = encode(events.map(JSON.stringify).join("\r\n\r\n"));
  const stream = new ReadableStream({ start(controller) {
    for (const byte of bytes) controller.enqueue(new Uint8Array([byte]));
    controller.close();
  } });
  assert.deepEqual(await collect(stream), events);
  assert.equal(stream.locked, false);
});

test("invalid JSON surfaces a failure instead of silently dropping a response", async () => {
  let cancelled = false;
  const stream = new ReadableStream({
    start(controller) { controller.enqueue(encode('{"type":\n')); },
    cancel() { cancelled = true; }
  });
  await assert.rejects(collect(stream), SyntaxError);
  assert.equal(cancelled, true);
  assert.equal(stream.locked, false);
});

test("stopping consumption cancels the network body and releases its lock", async () => {
  let cancelled = false;
  const stream = new ReadableStream({
    start(controller) { controller.enqueue(encode('{"type":"start"}\n')); },
    cancel() { cancelled = true; }
  });
  for await (const event of readJsonLines(stream)) {
    assert.equal(event.type, "start");
    break;
  }
  assert.equal(cancelled, true);
  assert.equal(stream.locked, false);
});
