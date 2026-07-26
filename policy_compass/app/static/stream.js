(function (root) {
  function parseSSEFrames(buffer) {
    const frames = buffer.split(/\r?\n\r?\n/);
    const rest = frames.pop() || "";
    const data = [];

    frames.forEach((frame) => {
      const parts = frame
        .split(/\r?\n/)
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart());
      if (parts.length) data.push(parts.join("\n"));
    });
    return { data, rest };
  }

  async function readSSE(response, onEvent) {
    if (!response.body) throw new Error("响应不支持流式读取");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parsed = parseSSEFrames(buffer);
      buffer = parsed.rest;
      parsed.data.forEach((data) => onEvent(JSON.parse(data)));
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      parseSSEFrames(buffer + "\n\n").data.forEach((data) => onEvent(JSON.parse(data)));
    }
  }

  root.PolicyCompassStream = { parseSSEFrames, readSSE };
  if (typeof module !== "undefined") module.exports = root.PolicyCompassStream;
})(globalThis);

if (typeof require !== "undefined" && require.main === module) {
  const assert = require("node:assert/strict");
  const { parseSSEFrames, readSSE } = module.exports;
  const parsed = parseSSEFrames(
    'data: {"type":"answer","content":"补贴"}\r\n\r\ndata: {"type":"final"}'
  );
  assert.deepEqual(parsed.data, ['{"type":"answer","content":"补贴"}']);
  assert.equal(parsed.rest, 'data: {"type":"final"}');

  const bytes = new TextEncoder().encode(
    'data: {"type":"answer","content":"补贴"}\r\n\r\ndata: {"type":"final"}'
  );
  let index = 0;
  const response = {
    body: {
      getReader: () => ({
        read: async () => index < bytes.length
          ? { done: false, value: bytes.slice(index, index += 7) }
          : { done: true },
      }),
    },
  };
  const events = [];
  readSSE(response, (event) => events.push(event)).then(() => {
    assert.deepEqual(events, [
      { type: "answer", content: "补贴" },
      { type: "final" },
    ]);
    console.log("stream parser self-check passed");
  }).catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}
