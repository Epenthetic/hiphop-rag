// Builds every element with textContent: nothing from the model or the
// articles is ever parsed as HTML.
//
// The conversation lives here, not on the server: each request sends the
// earlier turns (question, answer, ids of the sources used).
const $ = (id) => document.getElementById(id);
const MAX_TURNS = 6;   // matches the server's limit
let turns = [];        // {question, answer, source_ids}
let busy = false;

function el(tag, text, attrs = {}) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

// Wikipedia links for article sources; any https link for web sources the
// local filter kept. Anything else is shown as plain text.
function safeUrl(url, web = false) {
  try {
    const u = new URL(url);
    if (u.protocol !== "https:") return null;
    return web || u.hostname.endsWith(".wikipedia.org") ? u.href : null;
  } catch { return null; }
}

// "... produced it [1][3]." -> text with [n] linked to source n of this turn
function answerBlock(text, count, turnNo) {
  const box = el("div", null, { class: "answer" });
  let last = 0;
  for (const m of text.matchAll(/\[(\d+)\]/g)) {
    box.append(text.slice(last, m.index));
    const n = Number(m[1]);
    box.append(n >= 1 && n <= count ? el("a", m[0], { href: `#t${turnNo}s${n}` }) : m[0]);
    last = m.index + m[0].length;
  }
  box.append(text.slice(last));
  return box;
}

function sourcesBlock(sources, turnNo, open) {
  const d = el("details", null, { class: "sources" });
  if (open) d.open = true;
  d.append(el("summary", `${sources.length} sources`));
  const list = el("ol");
  for (const s of sources) {
    const li = el("li", null, { id: `t${turnNo}s${s.n}`, class: s.web ? "src web" : "src" });
    const head = el("div");
    head.append(el("span", `[${s.n}] `, { class: "n" }));
    if (s.web) head.append(el("span", "web", { class: "tag" }));
    const url = safeUrl(s.url, s.web);
    const title = `${s.title} > ${s.section}`;
    head.append(url ? el("a", title, { href: url, target: "_blank", rel: "noopener noreferrer" }) : title);
    const text = el("details");
    text.append(el("summary", s.how), el("div", s.text));
    li.append(head, text);
    list.append(li);
  }
  d.append(list);
  return d;
}

// What the web lookup did: which provider, how many results the local model
// kept, and every discarded one with its reason (not linked).
function webBlock(web) {
  const box = el("div", null, { class: "web-note" });
  if (web.error) {
    box.textContent = `Web lookup (${web.provider}): ${web.error}. Answered from Wikipedia only.`;
    return box;
  }
  box.append(`Web lookup via ${web.provider}: the local model kept ${web.kept.length} `
    + `of ${web.kept.length + web.discarded.length} results.`);
  if (web.discarded.length) {
    const d = el("details", null, { class: "dropped" });
    d.append(el("summary", `${web.discarded.length} discarded`));
    const list = el("ul");
    for (const s of web.discarded) {
      const li = el("li", `${s.domain}: ${s.reason}`);
      const t = el("details");
      t.append(el("summary", "snippet"), el("div", s.text));
      li.append(t);
      list.append(li);
    }
    d.append(list);
    box.append(d);
  }
  return box;
}

function nextRow() {
  const row = el("div", null, { class: "next", id: "next" });
  row.append(el("span", "Did that answer your question?"));
  const more = el("button", "More detail", { type: "button" });
  more.addEventListener("click", () => send({ more: true }));
  const fresh = el("button", "New question", { type: "button" });
  fresh.addEventListener("click", reset);
  row.append(more, fresh, el("span", "Or type a follow-up below."));
  return row;
}

function reset() {
  turns = [];
  $("thread").replaceChildren();
  $("status").textContent = "";
  $("q").placeholder = "Who produced Aquemini?";
  $("q").value = "";
  $("q").focus();
}

function render(data, more, retrieveOnly) {
  const old = $("next");
  if (old) old.remove();
  const turnNo = turns.length;
  const sec = el("section", null, { class: "turn" });
  const h = el("h2");
  if (more) h.append(el("span", "More detail: ", { class: "kind" }));
  else if (turnNo > 0) h.append(el("span", "Follow-up: ", { class: "kind" }));
  h.append(data.question);
  sec.append(h);
  const bits = [];
  if (data.route) bits.push(`route: ${data.route}`);
  if (data.searched && data.searched !== data.question) bits.push(`searched: ${data.searched}`);
  if (data.route === "gated") bits.push("no close source; not sent to the model");
  else if (!data.sources.length) bits.push(more ? "no further sources" : "no sources: run index first");
  if (bits.length) sec.append(el("div", bits.join(" · "), { class: "meta" }));
  if (data.web) sec.append(webBlock(data.web));
  if (data.answer) sec.append(answerBlock(data.answer, data.sources.length, turnNo));
  if (data.withheld) {
    sec.append(el("div", "The model's answer cited none of the sources, so it was withheld.",
                  { class: "meta" }));
  }
  sec.append(sourcesBlock(data.sources, turnNo, retrieveOnly));
  $("thread").append(sec);
  if (data.answer) {
    turns.push({ question: data.question, answer: data.answer, source_ids: data.source_ids });
    turns = turns.slice(-MAX_TURNS);
    $("thread").append(nextRow());
    $("q").placeholder = "Ask a follow-up, or press New question";
  }
  sec.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function send({ question = "", more = false } = {}) {
  if (busy) return;
  busy = true;
  const retrieveOnly = $("ro").checked && !more;
  const web = webOn && $("web").checked && !retrieveOnly;
  for (const b of document.querySelectorAll("button")) b.disabled = true;
  $("status").textContent = more ? "Looking for more…"
    : retrieveOnly ? "Searching…"
    : web ? "Searching Wikipedia and the web, checking results locally…"
    : "Searching and writing the answer…";
  try {
    const r = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, more, retrieve_only: retrieveOnly, history: turns, web }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    $("status").textContent = "";
    render(data, more, retrieveOnly);
    if (!more) $("q").value = "";
  } catch (e) {
    $("status").textContent = `Error: ${e.message}`;
  } finally {
    busy = false;
    for (const b of document.querySelectorAll("button")) b.disabled = false;
  }
}

// The web lookup checkbox appears only if the site owner configured a provider.
let webOn = false;
fetch("/api/config").then((r) => r.json()).then((c) => {
  if (!c.web) return;
  webOn = true;
  $("webnote").textContent = `(sends your question to ${c.web.provider}; `
    + "results are checked by the local model)";
  $("webopt").style.display = "inline";
}).catch(() => {});

$("f").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const question = $("q").value.trim();
  if (question) send({ question });
});
