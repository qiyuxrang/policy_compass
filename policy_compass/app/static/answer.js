(function (root) {
  function escapeHtml(text) {
    return String(text || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function enrich(text) {
    return escapeHtml(text)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\[([1-9]\d*)\]/g, '<a class="cite-ref" href="#cite-$1">[$1]</a>');
  }

  function withBreaks(text) {
    return text.replace(/\n+/g, "<br>");
  }

  function formatAnswer(text) {
    const rich = enrich(text);
    const marker = /(?:^|\n)(结论|依据|提示|注意)：/g;
    const matches = [...rich.matchAll(marker)];
    if (!matches.length) return withBreaks(rich);

    const sections = [];
    const prefix = rich.slice(0, matches[0].index).trim();
    if (prefix) sections.push(`<p class="answer-body">${withBreaks(prefix)}</p>`);

    matches.forEach((match, index) => {
      const start = match.index + match[0].length;
      const end = index + 1 < matches.length ? matches[index + 1].index : rich.length;
      const label = match[1] === "注意" ? "提示" : match[1];
      const body = withBreaks(rich.slice(start, end).trim());
      sections.push(
        `<section class="answer-section"><div class="answer-label">${label}</div>` +
        `<p class="answer-body">${body}</p></section>`
      );
    });
    return sections.join("");
  }

  root.PolicyCompassAnswer = { formatAnswer };
  if (typeof module !== "undefined") module.exports = root.PolicyCompassAnswer;
})(globalThis);

if (typeof require !== "undefined" && require.main === module) {
  const assert = require("node:assert/strict");
  const { formatAnswer } = module.exports;
  const formatted = formatAnswer("前置信息\n结论：20个工作日 [2]\n依据：资料 **明确规定**");
  assert.match(formatted, /前置信息/);
  assert.match(formatted, /answer-section/);
  assert.match(formatted, /href="#cite-2"/);
  assert.match(formatted, /<strong>明确规定<\/strong>/);
  assert.match(formatAnswer("<script>alert(1)</script>"), /&lt;script&gt;/);
  console.log("answer formatter self-check passed");
}
