// Builds every element with textContent: nothing from the model or the
// articles is ever parsed as HTML.
const $ = (id) => document.getElementById(id);

function el(tag, text, attrs = {}) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

function safeUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "https:" && u.hostname.endsWith(".wikipedia.org") ? u.href : null;
  } catch { return null; }
}

// "... produced it [1][3]." -> text nodes with [n] turned into links to source n
function renderAnswer(text, count) {
  const box = $("answer");
  box.replaceChildren();
  let last = 0;
  for (const m of text.matchAll(/\[(\d+)\]/g)) {
    box.append(text.slice(last, m.index));
    const n = Number(m[1]);
    box.append(n >= 1 && n <= count ? el("a", m[0], { href: `#s${n}` }) : m[0]);
    last = m.index + m[0].length;
  }
  box.append(text.slice(last));
}

function renderSources(sources) {
  const list = $("sources");
  list.replaceChildren();
  for (const s of sources) {
    const li = el("li", null, { id: `s${s.n}`, class: "src" });
    const head = el("div");
    head.append(el("span", `[${s.n}] `, { class: "n" }));
    const url = safeUrl(s.url);
    const title = `${s.title} > ${s.section}`;
    head.append(url ? el("a", title, { href: url, target: "_blank", rel: "noopener noreferrer" }) : title);
    li.append(head, el("div", s.how, { class: "meta" }));
    const d = el("details");
    d.append(el("summary", "text"), el("div", s.text));
    li.append(d);
    list.append(li);
  }
}

$("f").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const question = $("q").value.trim();
  if (!question) return;
  const btn = ev.submitter || document.querySelector("button");
  btn.disabled = true;
  $("status").textContent = $("ro").checked ? "Searching…" : "Searching and writing the answer…";
  $("answer").replaceChildren();
  $("sources").replaceChildren();
  try {
    const r = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, retrieve_only: $("ro").checked }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    const bits = [];
    if (data.route) bits.push(`route: ${data.route}`);
    if (data.searched && data.searched !== question) bits.push(`searched: ${data.searched}`);
    if (!data.sources.length) bits.push("the index is empty: run index first");
    $("status").textContent = bits.join(" · ");
    if (data.answer) renderAnswer(data.answer, data.sources.length);
    renderSources(data.sources);
  } catch (e) {
    $("status").textContent = `Error: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
});
