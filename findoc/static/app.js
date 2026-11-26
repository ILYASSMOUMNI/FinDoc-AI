"use strict";

const $ = (id) => document.getElementById(id);
const modes = { fast: "Rapide", balanced: "Équilibré", high: "Haute précision" };
const modeHints = {
  fast: "Privilégie un temps de traitement court.",
  balanced: "Compromis entre précision et temps de traitement.",
  high: "Demande une vérification supplémentaire lorsque les modèles sont disponibles."
};
const states = {
  queued: "En attente", processing: "En cours", review: "À vérifier",
  verified: "Vérifié", failed: "Échec"
};
const labels = {
  supplier: "Fournisseur", customer: "Client", invoice_number: "Numéro de facture",
  date: "Date du document", currency: "Devise", subtotal: "Sous-total hors taxes",
  vat: "Montant de TVA", total: "Total TTC", payment_terms: "Conditions de paiement"
};
const pageSize = 25;
let offset = 0;
let listRequest = 0;
let detailRequest = 0;
let selected = null;
let documents = [];
let history = [];
let submitting = false;
let uploading = false;
let refreshing = false;
let dirty = false;
let saving = false;
let listSignature = "";

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function action(text, className, handle) {
  const node = element("button", text, className);
  node.type = "button";
  node.addEventListener("click", handle);
  return node;
}

function notice(id, text = "", error = false) {
  const node = $(id);
  node.textContent = text;
  node.classList.toggle("error", error);
  node.hidden = !text;
}

async function api(url, options) {
  let response;
  try {
    response = await fetch(url, { cache: "no-store", ...options });
  } catch {
    throw new Error("Le service local est inaccessible. Vérifiez que FinDoc AI est en cours d’exécution.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail ?? data?.error;
    const error = new Error(typeof detail === "string" ? detail : "La requête a échoué (HTTP " + response.status + ").");
    error.status = response.status;
    throw error;
  }
  return data;
}

function setView() {
  const chat = location.hash === "#assistant";
  $("documents").hidden = chat;
  $("assistant").hidden = !chat;
  $("nav-assistant").toggleAttribute("aria-current", chat);
  $("nav-documents").toggleAttribute("aria-current", !chat);
  $(chat ? "nav-assistant" : "nav-documents").setAttribute("aria-current", "page");
  document.title = (chat ? "Assistant" : "Documents") + " · FinDoc AI";
}

function displayDate(value) {
  if (value == null) return "—";
  const numeric = typeof value === "number";
  const date = new Date(numeric && value < 1e11 ? value * 1000 : value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString("fr-MA", {
    day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit"
  });
}

function statusBadge(status) {
  const known = Object.hasOwn(states, status);
  return element("span", known ? states[status] : String(status), known ? "badge " + status : "badge");
}

function renderList(total) {
  const fragment = document.createDocumentFragment();
  for (const doc of documents) {
    const row = element("tr");
    const file = element("td");
    file.append(action(doc.name, "name-button", () => openReview(doc.id)));
    const state = element("td");
    state.append(statusBadge(doc.status));
    row.append(file, state, element("td", modes[doc.mode] ?? doc.mode), element("td", displayDate(doc.created)));
    fragment.append(row);
  }
  $("rows").replaceChildren(fragment);
  $("count").textContent = total;
  $("count").hidden = false;
  $("queue-empty").hidden = documents.length > 0;
  if (!documents.length) {
    $("queue-empty").replaceChildren(
      element("strong", "Aucun document importé"),
      element("span", "Vos pièces apparaîtront ici après leur importation.", "hint")
    );
  }
  $("pagination").hidden = total <= pageSize;
  $("previous").disabled = offset === 0;
  $("next").disabled = offset + pageSize >= total;
  $("page-label").textContent = (offset + 1) + "–" + Math.min(offset + pageSize, total) + " sur " + total;
}

async function loadList() {
  const request = ++listRequest;
  refreshing = true;
  try {
    const data = await api("/api/documents?offset=" + offset + "&limit=" + pageSize);
    if (request !== listRequest) return;
    if (!Array.isArray(data?.items) || !Number.isInteger(data.total)) throw new Error("Réponse de la file de traitement invalide.");
    const signature = JSON.stringify([offset, data.total, data.items]);
    if (signature !== listSignature) {
      documents = data.items;
      renderList(data.total);
      listSignature = signature;
    }
    notice("queue-error");
    $("connection").textContent = "Service connecté";
    $("connection").classList.add("online");
  } catch (err) {
    if (request !== listRequest) return;
    notice("queue-error", err.message, true);
    $("connection").textContent = "Service indisponible";
    $("connection").classList.remove("online");
    if (!documents.length) {
      $("queue-empty").hidden = true;
      listSignature = "";
    }
  } finally {
    if (request === listRequest) refreshing = false;
  }
}

async function upload(fileList) {
  const files = Array.from(fileList);
  if (!files.length || uploading) return;
  uploading = true;
  $("browse").disabled = true;
  const mode = $("mode").value;
  let success = 0;
  const failures = [];
  try {
    for (const [index, file] of files.entries()) {
      notice("upload-notice", "Importation " + (index + 1) + "/" + files.length + " · " + file.name);
      const query = new URLSearchParams({ name: file.name, mode });
      try {
        await api("/api/documents?" + query, {
          method: "POST", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file
        });
        success++;
      } catch (err) {
        failures.push(file.name + " · " + err.message);
      }
    }
    notice("upload-notice", [success + " fichier(s) accepté(s) sur " + files.length + ".", ...failures].join("\n"), failures.length > 0);
    if (success) offset = 0;
    await loadList();
  } finally {
    uploading = false;
    $("files").value = "";
    $("browse").disabled = false;
  }
}

function showPage(page) {
  const details = document.getElementById("evidence-" + page);
  if (details) {
    details.open = true;
    details.querySelector("summary").focus();
    details.scrollIntoView({ block: "nearest" });
  }
}

function evidencePages(pages) {
  const pane = element("section", undefined, "evidence");
  pane.append(element("h3", "Texte source"));
  if (!pages.length) pane.append(element("p", "Aucune page transcrite.", "hint"));
  for (const page of pages) {
    const details = element("details");
    details.id = "evidence-" + page.page;
    const transcript = element("pre", page.text || "Aucun texte détecté.");
    transcript.dir = "auto";
    details.append(
      element("summary", "Page " + page.page + (page.engine ? " · " + page.engine : "")),
      transcript
    );
    pane.append(details);
  }
  return pane;
}

function fieldsForm(doc) {
  const form = element("form", undefined, "fields");
  form.append(element("h3", "Champs à vérifier"));
  const values = doc.result.fields || {};
  const keys = new Set([...Object.keys(labels), ...Object.keys(values)]);
  const inputs = new Map();
  for (const [idx, key] of Array.from(keys).entries()) {
    const row = element("div", undefined, "field-row");
    const label = element("label", labels[key] ?? key);
    const input = element("input");
    input.type = "text";
    input.id = "field-" + idx;
    input.value = values[key] ?? "";
    input.dir = "auto";
    input.autocomplete = "off";
    label.htmlFor = input.id;
    inputs.set(key, input);
    row.append(label, input);
    const source = doc.result.sources?.[key];
    if (source?.page != null) {
      const link = action("Page " + source.page + (source.engine ? " · " + source.engine : ""), "source-button", () => showPage(source.page));
      row.append(link);
      if (Number.isFinite(source.confidence)) {
        const value = source.confidence.toLocaleString("fr", { style: "percent", maximumFractionDigits: 1 });
        row.append(element("small", " · Confiance " + value, "hint"));
      }
    }
    form.append(row);
  }
  const save = element("button", "Enregistrer la vérification", "button solid");
  save.type = "submit";
  form.append(save);
  form.addEventListener("input", () => { dirty = true; });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (saving) return;
    const fields = Object.fromEntries(Array.from(inputs, ([key, input]) => [key, input.value.trim()]).filter(([, value]) => value));
    saving = true;
    save.disabled = true;
    for (const input of inputs.values()) input.disabled = true;
    notice("review-notice", "Enregistrement en cours…");
    try {
      await api("/api/documents/" + encodeURIComponent(doc.id) + "/verify", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fields, version: doc.version })
      });
      dirty = false;
      await loadList();
      await openReview(doc.id, null, "Vérification enregistrée.");
    } catch (err) {
      notice("review-notice", err.status === 409 ? "Cette version a changé. Copiez vos corrections et rouvrez le document pour charger la dernière version." : err.message, true);
    } finally {
      saving = false;
      save.disabled = false;
      for (const input of inputs.values()) input.disabled = false;
    }
  });
  return form;
}

function renderReview(doc, targetPage) {
  selected = doc;
  $("review-title").textContent = doc.name;
  const content = $("review-content");
  const state = element("div", undefined, "detail-status");
  state.append(statusBadge(doc.status), element("span", (modes[doc.mode] ?? doc.mode) + " · " + displayDate(doc.created)));
  content.replaceChildren(state);
  if (!doc.result) {
    content.append(element("p", doc.error || "Les données extraites s’afficheront à la fin du traitement.", doc.error ? "notice error" : "hint"));
    return;
  }
  if (doc.result.issues?.length) {
    const issues = element("div", undefined, "issues");
    const list = element("ul");
    for (const issue of doc.result.issues) list.append(element("li", issue));
    issues.append(element("strong", "Points à vérifier"), list);
    content.append(issues);
  }
  const grid = element("div", undefined, "review-grid");
  grid.append(fieldsForm(doc), evidencePages(doc.result.pages || []));
  content.append(grid);
  if (targetPage != null) showPage(targetPage);
}

async function openReview(id, targetPage = null, success = "") {
  const request = ++detailRequest;
  if (!$("review").open) $("review").showModal();
  $("review-title").textContent = "Détail du document";
  $("review-title").focus();
  $("review-content").textContent = "Chargement…";
  notice("review-notice");
  selected = null;
  dirty = false;
  try {
    const doc = await api("/api/documents/" + encodeURIComponent(id));
    if (request !== detailRequest) return;
    renderReview(doc, targetPage);
    if (success) notice("review-notice", success);
  } catch (err) {
    if (request !== detailRequest) return;
    $("review-content").textContent = "";
    notice("review-notice", err.message, true);
  }
}

function closeReview() {
  if (saving || (dirty && !window.confirm("Fermer sans enregistrer vos corrections ?"))) return;
  ++detailRequest;
  selected = null;
  dirty = false;
  $("review").close();
}

function chatMessage(role, text, citations = []) {
  const block = element("article", undefined, "message " + role);
  block.append(element("strong", role === "user" ? "Vous" : "FinDoc AI"), element("p", text));
  if (citations.length) {
    const links = element("div", undefined, "citations");
    for (const item of citations) {
      if (item.id == null) continue;
      const label = (item.name || "Document") + (item.page != null ? " · p. " + item.page : "");
      links.append(action(label, "source-button", () => openReview(item.id, item.page)));
    }
    block.append(links);
  }
  $("messages").append(block);
  $("messages").scrollTop = $("messages").scrollHeight;
  $("new-chat").hidden = false;
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || submitting) return;
  submitting = true;
  $("send").disabled = true;
  $("new-chat").disabled = true;
  $("question").readOnly = true;
  $("ask-status").textContent = "Recherche dans vos documents…";
  try {
    const reply = await api("/api/assistant", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: history.slice(-8) })
    });
    if (typeof reply?.answer !== "string") throw new Error("La réponse reçue est invalide.");
    chatMessage("user", question);
    chatMessage("assistant", reply.answer, reply.citations || []);
    history.push({ role: "user", content: question }, { role: "assistant", content: reply.answer });
    $("question").value = "";
    $("ask-status").textContent = "";
  } catch (err) {
    $("ask-status").textContent = err.message;
  } finally {
    submitting = false;
    $("send").disabled = false;
    $("new-chat").disabled = false;
    $("question").readOnly = false;
    $("question").focus();
  }
}

$("mode").addEventListener("change", () => { $("mode-hint").textContent = modeHints[$("mode").value]; });
$("browse").addEventListener("click", () => $("files").click());
$("files").addEventListener("change", () => upload($("files").files));
for (const type of ["dragover", "drop"]) {
  $("dropzone").addEventListener(type, (event) => {
    event.preventDefault();
    $("dropzone").classList.toggle("dragging", type === "dragover");
    if (type === "drop") upload(event.dataTransfer.files);
  });
}
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragging"));
$("refresh").addEventListener("click", loadList);
$("previous").addEventListener("click", () => { offset = Math.max(0, offset - pageSize); loadList(); });
$("next").addEventListener("click", () => { offset += pageSize; loadList(); });
$("close-review").addEventListener("click", closeReview);
$("review").addEventListener("cancel", (event) => { event.preventDefault(); closeReview(); });
$("ask-form").addEventListener("submit", ask);
$("new-chat").addEventListener("click", () => {
  history = [];
  $("messages").replaceChildren();
  $("ask-status").textContent = "";
  $("new-chat").hidden = true;
  $("question").focus();
});

async function refreshActive() {
  if (document.hidden || refreshing) return;
  await loadList();
  if (selected && ["queued", "processing"].includes(selected.status) && !dirty && !saving) {
    const request = detailRequest;
    const doc = await api("/api/documents/" + encodeURIComponent(selected.id)).catch(() => null);
    if (doc && request === detailRequest && selected?.id === doc.id && doc.status !== selected.status) renderReview(doc);
  }
}
let events;
let fallback;
function startUpdates() {
  fallback = window.setInterval(refreshActive, 15000);
  if (!window.EventSource) return;
  events = new EventSource("/api/events");
  events.onmessage = refreshActive;
  events.addEventListener("progress", refreshActive);
  events.onerror = () => {
    events.close();
    window.clearInterval(fallback);
    fallback = window.setInterval(refreshActive, 5000);
  };
}
window.addEventListener("hashchange", setView);
window.addEventListener("focus", refreshActive);
setView();
loadList();
startUpdates();
