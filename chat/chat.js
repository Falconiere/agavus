const $ = (selector) => document.querySelector(selector);
const storageKey = "agathe-chat-v1";
const input = $("#message");
const composer = $("#composer") || input.form;
const documentFile = $("#document-file");
const transcript = $("#transcript");
const empty = transcript.firstElementChild;
const sidebar = $("#history");
const narrow = matchMedia("(max-width: 760px)");
const metricsPanel = $("#metrics");
const medium = matchMedia("(max-width: 1099px)");
const format = new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 2 });
let model;
let busy = false;

function readHistory() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (Array.isArray(saved?.threads)) return saved;
  } catch { /* A browser can disable local storage. */ }
  return { threads: [], activeId: "" };
}

let history = readHistory();
const active = () => history.threads.find((chat) => chat.id === history.activeId);

function save() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(history));
  } catch {
    $("#status").textContent = "Não foi possível salvar o histórico neste navegador.";
  }
}

function controls() {
  $("#new-chat").disabled = busy;
  $("#delete-chat").disabled = busy || !active();
  const query = input.value.trim();
  $("button[type=submit]").disabled = busy || !model || !query
    || /^pesquisar no acervo\s*:\s*$/i.test(query);
  composer.setAttribute("aria-busy", String(busy));
  for (const button of document.querySelectorAll("nav button")) button.disabled = busy;
}

// Agathe marks which excerpts her answer cites; the rest of the search folds below them.
function showSources(article, sources) {
  if (!sources?.length) return;
  const cited = sources.filter((source) => source.cited !== false);
  const others = sources.filter((source) => source.cited === false);
  const box = document.createElement("aside");
  box.className = "sources";
  if (cited.length) {
    const title = document.createElement("p");
    title.textContent = "Fontes citadas";
    box.append(title, sourceList(cited));
  }
  if (others.length) {
    const more = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = `Outros trechos consultados (${others.length})`;
    more.append(summary, sourceList(others));
    box.append(more);
  }
  article.append(box);
}

function sourceList(sources) {
  const list = document.createElement("ul");
  list.append(...sources.map(({ name, number, origin_ref: ref, label, url, page }) => {
    const item = document.createElement("li");
    if (ref.startsWith("document:")) {
      item.textContent = name + (page ? ", página " + page : "") + ", parágrafo " + number;
    } else if (/^https?:\/\//i.test(url || ref)) {
      const link = document.createElement("a");
      link.href = url || ref.split(", art. ")[0];
      link.target = "_blank";
      link.rel = "noreferrer";
      link.textContent = label || name + (number ? ", art. " + number : ", ementa");
      item.append(link);
    } else {
      item.textContent = label || ref;
    }
    return item;
  }));
  return list;
}

// Agathe's thought, when she thinks before answering: folded above the answer, open while it streams.
function thoughtBox(article, text = "", open = false) {
  const details = document.createElement("details");
  details.className = "thinking";
  details.open = open;
  const summary = document.createElement("summary");
  summary.textContent = "Raciocínio";
  const body = document.createElement("div");
  body.textContent = text;
  details.append(summary, body);
  article.prepend(details);
  return body;
}

function showMessage(role, text, sources, thinking) {
  const article = document.createElement("article");
  article.className = "message " + role;
  article.setAttribute("aria-label", role === "user" ? "Você" : "Agathe");
  article.textContent = text.trimStart();
  if (thinking) thoughtBox(article, thinking.trim());
  showSources(article, sources);
  transcript.append(article);
  return article;
}

function render() {
  const chat = active();
  $("#chat-title").textContent = chat?.title || "Nova conversa";
  $("#delete-chat").hidden = !chat;
  $("nav").replaceChildren(...history.threads.map((item) => {
    const button = document.createElement("button");
    button.textContent = item.title;
    button.title = item.title;
    button.setAttribute("aria-current", String(item === chat));
    button.onclick = () => select(item.id);
    return button;
  }));
  transcript.replaceChildren();
  if (!chat?.messages.length) transcript.append(empty);
  for (const message of chat?.messages || []) {
    showMessage(message.role, message.text || "Fim do texto.", message.sources, message.thinking);
  }
  const metrics = chat?.metrics;
  if ($("#source-mode")) $("#source-mode").textContent = metrics?.document
    ? "Documento local efêmero"
    : metrics?.research ? "Pesquisa em leis e publicações"
    : metrics?.help ? "Ajuda da interface"
    : (model?.chat ? "Base legal oficial" : "Contexto nativo do modelo");
  $("#elapsed").textContent = metrics ? format.format(metrics.seconds) + " s" : "—";
  $("#count").textContent = metrics ? format.format(metrics.characters) : "—";
  $("#rate").textContent = metrics?.seconds
    ? format.format(metrics.characters / metrics.seconds) : "—";
  $("#context").textContent = metrics ? metrics.used + " de " + metrics.capacity : "—";
  // Agathe's server reports tokens and speeds; the other answerers do not.
  const tokens = (count, rate) => count ? format.format(count) + " · " + format.format(rate) + "/s" : "—";
  $("#input-rate").textContent = tokens(metrics?.input_tokens, metrics?.input_per_second);
  $("#output-rate").textContent = tokens(metrics?.output_tokens, metrics?.output_per_second);
  transcript.scrollTop = transcript.scrollHeight;
  controls();
}

function select(id) {
  if (sidebar.matches(":popover-open")) sidebar.hidePopover();
  history.activeId = id;
  input.value = "";
  $("#status").textContent = "";
  save();
  render();
  input.focus();
}

async function generate(request, append, endpoint = "/api/continue", headers = undefined, think, retry) {
  const response = await fetch(endpoint, {
    method: "POST",
    headers: headers ?? { "Content-Type": "application/json" },
    body: request instanceof Blob ? request : JSON.stringify(request),
  });
  if (!response.ok) throw new Error("Falha na geração.");
  let pending = "";
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.metrics) return event;
        if (typeof event.thinking === "string") {
          think?.(event.thinking);
          continue;
        }
        if (typeof event.retry === "string") {
          retry?.(event.retry);
          continue;
        }
        if (typeof event.text !== "string") throw new Error("Resposta inválida.");
        append(event.text);
      }
    }
    throw new Error("Geração interrompida.");
  } finally {
    reader.releaseLock();
  }
}

composer.onsubmit = async (event) => {
  event.preventDefault();
  const text = input.value;
  if (!text.trim() || !model || busy) return;
  busy = true;
  const file = documentFile?.files[0];
  const previous = active();
  const chat = previous || {
    id: crypto.randomUUID?.() ?? Array.from(crypto.getRandomValues(new Uint32Array(4))).join("-"),
    title: text.trim().slice(0, 42), messages: [],
  };
  if (!previous) history.threads.unshift(chat);
  history.activeId = chat.id;
  const display = file ? `[Documento local: ${file.name}]\n${text}` : text;
  chat.messages.push({ role: "user", text: display });
  input.value = "";
  $("#status").textContent = "";
  save();
  render();
  const body = showMessage("assistant", "");
  const reply = document.createElement("span");
  reply.textContent = "Continuando…";
  body.append(reply);
  let answer = "";
  let thought = "";
  let thoughtNode = null;
  try {
    const pdf = file?.type === "application/pdf";
    const document = file && !pdf ? await file.text() : "";
    const full = chat.messages.map((message) => message.text).join("\n");
    const prefix = Array.from(full).slice(-model.context * 8).join("");
    const turns = chat.messages.map(({ role, text }) => ({ role, text }));
    const request = pdf ? file
      : file ? { document, question: text } : (model.chat ? { messages: turns } : { prefix });
    const endpoint = file ? "/api/document" : "/api/continue";
    // Header values must be ASCII, so the question travels percent-encoded.
    const headers = pdf
      ? { "Content-Type": "application/pdf", "X-Agathe-Question": encodeURIComponent(text) }
      : undefined;
    const { metrics, sources } = await generate(request, (piece) => {
      answer += piece;
      reply.textContent = answer.trimStart();
      if (thoughtNode) thoughtNode.parentElement.open = false;
      transcript.scrollTop = transcript.scrollHeight;
    }, endpoint, headers, (piece) => {
      thought += piece;
      thoughtNode ??= thoughtBox(body, "", true);
      thoughtNode.textContent = thought.trimStart();
      if (!answer) reply.textContent = "Pensando…";
      transcript.scrollTop = transcript.scrollHeight;
    }, (reason) => {
      // The answer failed the citation check: it is written again in place.
      answer = "";
      thought = "";
      thoughtNode?.parentElement.remove();
      thoughtNode = null;
      reply.textContent = "Verificando… " + reason;
    });
    chat.metrics = metrics;
    chat.messages.push({ role: "assistant", text: answer, sources, thinking: thought || undefined });
  } catch {
    chat.messages.pop();
    if (!previous) {
      history.threads = history.threads.filter((item) => item !== chat);
      history.activeId = "";
    }
    if (!input.value) input.value = text;
    $("#status").textContent = "A geração foi interrompida. Envie novamente para tentar.";
  } finally {
    busy = false;
    save();
    render();
    input.focus();
  }
};

$("#new-chat").onclick = () => select("");
$("#delete-chat").onclick = () => {
  history.threads = history.threads.filter((chat) => chat.id !== history.activeId);
  select(history.threads[0]?.id || "");
};
const researchButton = $("#research-search");
researchButton.onclick = () => {
  if (busy) return;
  if (documentFile?.files.length) return;
  if (!/^pesquisar no acervo\s*:/i.test(input.value)) {
    input.value = "Pesquisar no acervo: " + input.value;
  }
  input.focus();
  controls();
};
input.oninput = controls;
if (documentFile) documentFile.onchange = () => {
  researchButton.disabled = Boolean(documentFile.files.length);
  $("#mode-note").textContent = documentFile.files[0]
    ? "Busca local efêmera: o arquivo não é contexto nativo nem autoridade jurídica."
    : "Modelo experimental de continuação de texto.";
};
input.onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    composer.requestSubmit();
  }
};

function sizePanels() {
  for (const [panel, query] of [[sidebar, narrow], [metricsPanel, medium]]) {
    if (query.matches) panel.setAttribute("popover", "auto");
    else panel.removeAttribute("popover");
  }
}
sizePanels();
narrow.addEventListener("change", sizePanels);
medium.addEventListener("change", sizePanels);
render();
try {
  const response = await fetch("/api/model");
  if (!response.ok) throw new Error();
  model = await response.json();
  researchButton.hidden = !model.research;
  $("#checkpoint").textContent = model.name;
  $("#parameters").textContent = model.parameters == null ? "—" : format.format(model.parameters);
  $("#mode-note").textContent = model.chat ? "Consulta com fontes oficiais." : "Continuação de texto.";
  render();
} catch {
  $("#status").textContent =
    "Não foi possível carregar o modelo. Recarregue a página para tentar.";
}
