"use strict";

const $ = (id) => document.getElementById(id);
const modes = { fast: "Rapide", balanced: "Équilibré", high: "Haute précision", hybrid: "PP-OCR + LayoutLMv3", "paddle-vl": "PaddleOCR-VL 1.5 · local" };
const modeHints = {
  "paddle-vl": "Le premier scan charge le modèle. Tu peux aussi le préparer à l’avance. Les PDF avec texte lisible gardent leur texte original.",
  hybrid: "Mode expérimental pour les scans. PP-OCRv4 et LayoutLMv3 INT8 sur CPU.",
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
  if (chat) loadStatementOptions();
}

async function loadStatementOptions(preferredId) {
  const select = $("assistant-statement");
  try {
    const data = await api("/api/assistant/statements");
    const selectedId = preferredId ?? select.value;
    select.replaceChildren(new Option("Tous les documents", ""));
    for (const doc of data.items) {
      const label = doc.name + (doc.mode ? " · " + modes[doc.mode] : "")
        + (doc.status === "verified" ? " · Vérifié" : " · À vérifier");
      select.append(new Option(label, String(doc.id)));
    }
    if (Array.from(select.options).some((option) => option.value === selectedId)) select.value = selectedId;
    return select.value === selectedId;
  } catch {
    // A failed list refresh leaves conversation and existing options available.
  }
}

async function analyzeDocument(docId) {
  if (dirty || saving) {
    notice("review-notice", "Enregistrez vos corrections avant de lancer l’analyse.", true);
    return;
  }
  closeReview();
  location.hash = "#assistant";
  if (!await loadStatementOptions(String(docId))) return;
  history = [];
  $("question").value = "Résume ce document";
  $("ask-form").requestSubmit();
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
  let singleDocumentId;
  const failures = [];
  try {
    for (const [index, file] of files.entries()) {
      notice("upload-notice", "Importation " + (index + 1) + "/" + files.length + " · " + file.name);
      const query = new URLSearchParams({ name: file.name, mode });
      try {
        const receipt = await api("/api/documents?" + query, {
          method: "POST", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file
        });
        singleDocumentId = receipt.id;
        success++;
      } catch (err) {
        failures.push(file.name + " · " + err.message);
      }
    }
    notice("upload-notice", [success + " fichier(s) accepté(s) sur " + files.length + ".", ...failures].join("\n"), failures.length > 0);
    if (success) offset = 0;
    await loadList();
    if (files.length === 1 && singleDocumentId != null) await openReview(singleDocumentId);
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

function showRegion(page, box) {
  const pane = document.querySelector(".original-preview");
  if (!pane || !box) return showPage(page);
  pane.dispatchEvent(new CustomEvent("source-region", { detail: { page, box } }));
  pane.scrollIntoView({ block: "nearest" });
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
    if (page.models_run?.length) {
      details.append(element("p", "Modèles exécutés · " + page.models_run.join(", "), "hint"));
    }
    if (page.tesseract_text) {
      const original = element("pre", page.tesseract_text);
      original.dir = "auto";
      details.append(element("h4", "Lecture complémentaire · Tesseract"), original);
    }
    pane.append(details);
  }
  return pane;
}

function fieldsForm(doc) {
  const form = element("form", undefined, "fields");
  form.append(
    element("h3", "Champs de facture"),
    element("p", "Le total TTC et la devise sont requis pour vérifier une facture et l’inclure dans les calculs. Les autres champs peuvent rester vides.", "hint")
  );
  const values = doc.result.fields || {};
  const keys = new Set([...Object.keys(labels), ...Object.keys(values)]);
  const inputs = new Map();
  const suggestionNotes = new Map();
  function appendBreakdown(note, lines) {
    if (!lines?.length) return;
    const details = element("details");
    details.append(element("summary", "Détail du calcul"));
    for (const line of lines) details.append(element("p", line, "hint"));
    note.append(details);
  }
  for (const [idx, key] of Array.from(keys).entries()) {
    const row = element("div", undefined, "field-row");
    const label = element("label", labels[key] ?? key);
    const input = element("input");
    input.type = "text";
    input.id = "field-" + idx;
    input.value = values[key] ?? "";
    input.dir = "auto";
    input.autocomplete = "off";
    input.required = key === "total" || key === "currency";
    label.htmlFor = input.id;
    inputs.set(key, input);
    row.append(label, input);
    const source = doc.result.sources?.[key];
    if (source?.page != null) {
      const link = action("Page " + source.page + (source.engine ? " · " + source.engine : ""), "source-button", () => showRegion(source.page, source.box));
      if (source.box) input.addEventListener("focus", () => showRegion(source.page, source.box));
      row.append(link);
      if (Number.isFinite(source.confidence)) {
        const value = source.confidence.toLocaleString("fr", { style: "percent", maximumFractionDigits: 1 });
        row.append(element("small", " · Confiance " + value, "hint"));
      }
    }
    for (const option of doc.result.disagreements?.[key] || []) {
      if (option.value === input.value) continue;
      row.classList.add("disputed");
      let alternative = option.value;
      const choose = action("Utiliser " + option.value + " · " + option.engine, "source-button", () => {
        const previous = input.value;
        input.value = alternative;
        alternative = previous;
        choose.textContent = "Rétablir " + previous;
        input.dispatchEvent(new Event("input", { bubbles: true }));
      });
      row.append(choose);
    }
    const suggestionNote = element("div", source?.formula
      ? (source.original_value != null ? `Recalculé · valeur lue ${source.original_value} · ` : "Calculé · ") + source.formula
      : "", "hint");
    suggestionNotes.set(key, suggestionNote);
    input.addEventListener("input", () => { suggestionNote.textContent = ""; });
    row.append(suggestionNote);
    appendBreakdown(suggestionNote, source?.breakdown);
    form.append(row);
  }
  const readFields = () => Object.fromEntries(Array.from(inputs, ([key, input]) => [key, input.value.trim()]).filter(([, value]) => value));
  const tools = element("div", undefined, "completion-actions");
  const calculate = action("Calculer les montants manquants", "button secondary", () => fillMissing(false));
  const groq = action("Compléter avec Groq", "button secondary", () => fillMissing(true));
  tools.append(calculate, groq);
  form.append(tools, element("p", "Compléter avec Groq envoie des extraits du texte de ce document à Groq.", "hint"));
  const save = element("button", "Vérifier la facture", "button solid");
  save.type = "submit";
  form.append(save);

  async function fillMissing(useGroq) {
    calculate.disabled = groq.disabled = save.disabled = true;
    notice("review-notice", useGroq ? "Recherche des champs manquants…" : "Calcul en cours…");
    const fields = readFields();
    try {
      const result = await api("/api/documents/" + encodeURIComponent(doc.id) + "/complete", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fields, version: doc.version, groq: useGroq })
      });
      if (!form.isConnected || selected?.id !== doc.id) return;
      if (JSON.stringify(readFields()) !== JSON.stringify(fields)) {
        notice("review-notice", "Les champs ont changé. Relancez la recherche pour utiliser les valeurs actuelles.");
        return;
      }
      let count = 0;
      let corrected = 0;
      for (const [key, suggestion] of Object.entries(result.suggestions)) {
        inputs.get(key).value = suggestion.value;
        const note = suggestionNotes.get(key);
        if (suggestion.formula) {
          note.textContent = (suggestion.original_value != null
            ? `Recalculé · valeur précédente ${suggestion.original_value} · ` : "Calculé · ") + suggestion.formula;
          appendBreakdown(note, suggestion.breakdown);
          if (suggestion.page != null) {
            note.append(" · ", action("Page " + suggestion.page, "source-button", () => showPage(suggestion.page)));
          }
        } else {
          note.replaceChildren(action("Groq · Page " + suggestion.page, "source-button", () => showPage(suggestion.page)));
          if (suggestion.original_value != null) note.prepend(`Corrigé · valeur précédente ${suggestion.original_value} · `);
        }
        if (suggestion.original_value != null) corrected++;
        else count++;
      }
      if (count || corrected) dirty = true;
      const summary = count ? `${count} champ(s) complété(s) à vérifier.` : "";
      const fixes = corrected ? `${corrected} champ(s) corrigé(s) dans la fiche.` : "";
      notice("review-notice", [summary, fixes, result.warning, result.diagnosis].filter(Boolean).join("\n"), !count && !corrected && Boolean(result.warning));
    } catch (err) {
      if (form.isConnected && selected?.id === doc.id) notice("review-notice", err.message, true);
    } finally {
      calculate.disabled = groq.disabled = save.disabled = false;
    }
  }

  form.addEventListener("input", () => { dirty = true; });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (saving || save.disabled) return;
    const fields = readFields();
    saving = true;
    calculate.disabled = groq.disabled = save.disabled = true;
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
      calculate.disabled = groq.disabled = save.disabled = false;
      for (const input of inputs.values()) input.disabled = false;
    }
  });
  return form;
}

const statementTitles = {
  balance_sheet: "Bilan",
  income_statement: "Compte de résultat",
  cash_flow: "Flux de trésorerie"
};

function statementForm(doc) {
  const form = element("form", undefined, "statement-form");
  const tables = doc.result.tables || [];
  if (!tables.length) return form;
  const groups = [];
  const fieldset = element("fieldset", undefined, "statement-controls");
  function input(value, label, maxLength = 80) {
    const node = element("input");
    node.type = "text";
    node.autocomplete = "off";
    node.value = value ?? "";
    node.maxLength = maxLength;
    node.setAttribute("aria-label", label);
    return node;
  }
  for (const source of tables) {
    const section = element("section", undefined, "statement-section");
    const title = statementTitles[source.kind] || "État financier";
    const heading = element("div", undefined, "section-head");
    heading.append(element("h3", title),
      action("Texte p. " + source.page, "source-button", () => showPage(source.page)));
    section.append(heading);
    const currency = input(source.currency, "Devise", 3);
    const scale = element("select");
    for (const [value, label] of [[1, "Unités"], [1000, "Milliers"], [1000000, "Millions"]]) {
      const option = element("option", label);
      option.value = value;
      scale.append(option);
    }
    scale.value = String(source.scale);
    const meta = element("div", undefined, "statement-meta");
    const currencyLabel = element("label", "Devise");
    currencyLabel.append(currency);
    const scaleLabel = element("label", "Unité de présentation");
    scaleLabel.append(scale);
    meta.append(currencyLabel, scaleLabel);
    section.append(meta);
    const wrap = element("div", undefined, "statement-scroll");
    const table = element("table", undefined, "statement-table");
    const caption = element("caption", title + " · Page " + source.page, "sr-only");
    const head = element("thead");
    const headers = element("tr");
    const headingCell = (text) => {
      const cell = element("th", text);
      cell.scope = "col";
      return cell;
    };
    headers.append(headingCell("Section"), headingCell("Poste"));
    const periods = source.periods.map((p, i) => {
      const provisional = /^Colonne \d+$/.test(p);
      const period = input(provisional ? "" : p, "Période " + (i + 1));
      period.required = true;
      if (provisional) period.placeholder = p;
      const cell = headingCell();
      cell.append(period);
      headers.append(cell);
      return period;
    });
    headers.append(headingCell("Ligne"));
    head.append(headers);
    const body = element("tbody");
    const edits = [];
    function addRow(row, origin = null) {
      const line = element("tr");
      const name = input(row.label, "Libellé du poste", 250);
      const group = input(row.section, "Section", 150);
      const amounts = periods.map((period, i) => {
        const old = row.cells?.[i];
        const cell = input(old?.amount, "Montant " + (period.value || (i + 1)), 50);
        cell.inputMode = "decimal";
        if (old?.raw) {
          cell.title = "Valeur lue · " + old.raw;
          if (old.amount == null) cell.placeholder = old.raw;
        }
        return cell;
      });
      for (const value of [group, name, ...amounts]) {
        if (row.source_box) value.addEventListener("focus", () => showRegion(source.page, row.source_box));
        const td = element("td");
        td.append(value);
        line.append(td);
      }
      const control = element("td");
      const edit = { origin, name, group, amounts, line };
      edits.push(edit);
      const remove = action("Retirer", "source-button", () => {
        line.remove();
        edits.splice(edits.indexOf(edit), 1);
        dirty = true;
      });
      remove.setAttribute("aria-label", "Retirer le poste " + (row.label || "ajouté"));
      control.append(remove);
      line.append(control);
      body.append(line);
      return name;
    }
    source.rows.forEach((row, i) => addRow(row, i));
    table.append(caption, head, body);
    wrap.append(table);
    section.append(wrap, action("Ajouter un poste", "button secondary", () => {
      dirty = true;
      addRow({}).focus();
    }));
    fieldset.append(section);
    groups.push({currency, scale, periods, edits});
  }
  const actions = element("div", undefined, "statement-actions");
  const submit = element("button", "Enregistrer la vérification", "button solid");
  submit.type = "submit";
  actions.append(submit);
  const verified = doc.status === "verified";
  const link = element("a", verified ? "Télécharger le CSV" : "Télécharger le CSV provisoire", "button secondary");
  link.href = "/api/documents/" + encodeURIComponent(doc.id) + "/statement.csv" + (verified ? "" : "?provisional=1");
  actions.append(link);
  fieldset.append(actions);
  form.append(fieldset);
  form.addEventListener("input", () => { dirty = true; });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (saving) return;
    const tableEdits = groups.map(({currency, scale, periods, edits}) => ({
      currency: currency.value, scale: Number(scale.value), periods: periods.map(p => p.value),
      rows: edits.map(({origin, name, group, amounts}) => ({
        origin, label: name.value, section: group.value, amounts: amounts.map(a => a.value)
      }))
    }));
    saving = true;
    fieldset.disabled = true;
    notice("review-notice", "Enregistrement en cours…");
    try {
      await api("/api/documents/" + encodeURIComponent(doc.id) + "/verify", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ version: doc.version, tables: tableEdits })
      });
      dirty = false;
      await loadList();
      await openReview(doc.id, null, "Tableaux vérifiés.");
    } catch (err) {
      notice("review-notice", err.message, true);
    } finally {
      saving = false;
      fieldset.disabled = false;
    }
  });
  return form;
}

async function reprocessDocument(doc, event) {
  if (dirty || saving) {
    notice("review-notice", "Terminez votre vérification avant de relancer l’extraction.", true);
    return;
  }
  const button = event.currentTarget;
  button.disabled = true;
  try {
    await api("/api/documents/" + encodeURIComponent(doc.id) + "/reprocess", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ version: doc.version })
    });
    await loadList();
    if (selected?.id === doc.id) await openReview(doc.id, null, "Extraction relancée.");
  } catch (err) {
    if (selected?.id === doc.id) notice("review-notice", err.message, true);
    button.disabled = false;
  }
}

function originalPreview(doc, targetPage) {
  const pane = element("section", undefined, "original-preview");
  const header = element("div", undefined, "original-header");
  const base = "/api/documents/" + encodeURIComponent(doc.id);
  const pdf = doc.media_type === "application/pdf";
  const url = base + "/source" + (pdf && targetPage != null ? "#page=" + targetPage : "");
  const link = element("a", "Ouvrir l’original", "button secondary");
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener";
  header.append(element("h3", "Fichier original"), link);
  pane.append(header);
  const surface = element("div", undefined, "preview-surface");
  const overlay = element("canvas", undefined, "preview-region");
  overlay.width = overlay.height = 1000;
  overlay.setAttribute("aria-hidden", "true");
  const context = overlay.getContext("2d");
  function highlight(box, number) {
    context.clearRect(0, 0, 1000, 1000);
    if (!box) return;
    const source = selected?.result?.pages?.[number - 1];
    const angle = source?.engine === "tesseract" || source?.tesseract_text != null ? source.orientation || 0 : 0;
    context.save();
    context.translate(500, 500);
    context.rotate(-angle * Math.PI / 180);
    context.translate(-500, -500);
    const [left, top, right, bottom] = box;
    context.fillStyle = "rgba(255, 197, 45, .30)";
    context.strokeStyle = "#a75500";
    context.lineWidth = 3;
    context.fillRect(left, top, right-left, bottom-top);
    context.strokeRect(left, top, right-left, bottom-top);
    context.restore();
  }
  if (pdf) {
    const controls = element("div", undefined, "original-pages");
    const status = element("span");
    status.setAttribute("role", "status");
    const image = element("img", undefined, "original-image");
    image.hidden = true;
    let page = targetPage ?? 1;
    let count = 0;
    const previous = action("Précédente", "button secondary", () => loadPage(page - 1));
    const next = action("Suivante", "button secondary", () => loadPage(page + 1));
    controls.append(previous, status, next);
    surface.append(image, overlay);
    pane.append(controls, surface);
    let requestId = 0;
    pane.addEventListener("source-region", ({detail}) => {
      if (page === detail.page && !image.hidden && !image.dataset.loading) highlight(detail.box, page);
      else loadPage(detail.page, detail.box);
    });

    async function loadPage(number, box) {
      const id = ++requestId;
      image.dataset.loading = "1";
      highlight(null);
      previous.disabled = next.disabled = true;
      status.textContent = "Chargement de la page…";
      try {
        const response = await fetch(base + "/image-preview?page=" + number);
        if (!response.ok) throw new Error();
        const data = await response.blob();
        if (!pane.isConnected || id !== requestId) return;
        const src = URL.createObjectURL(data);
        try {
          image.src = src;
          await image.decode();
          if (id !== requestId) return;
          image.alt = "PDF original · Page " + number + " · " + doc.name;
          image.hidden = false;
        } finally {
          URL.revokeObjectURL(src);
        }
        page = number;
        highlight(box, number);
        count = Number(response.headers.get("X-PDF-Pages"));
        link.href = base + "/source#page=" + page;
        status.textContent = "Page " + page + " sur " + count;
      } catch {
        if (id === requestId) status.textContent = "Aperçu indisponible. Ouvrez le fichier original.";
      } finally {
        if (id === requestId) {
          delete image.dataset.loading;
          previous.disabled = page <= 1 || !count;
          next.disabled = page >= count;
        }
      }
    }

    loadPage(page);
  } else if (doc.media_type?.startsWith("image/")) {
    const image = element("img", undefined, "original-image");
    image.alt = "Original · " + doc.name;
    image.addEventListener("error", () => {
      image.replaceWith(element("p", "Aperçu indisponible. Ouvrez le fichier original.", "hint"));
    }, { once: true });
    image.src = doc.media_type === "image/tiff" ? base + "/image-preview" : url;
    surface.append(image, overlay);
    pane.append(surface);
    pane.addEventListener("source-region", ({detail}) => highlight(detail.box, 1));
  }
  return pane;
}

function renderReview(doc, targetPage) {
  const sameDocument = selected?.id === doc.id;
  selected = doc;
  $("review-title").textContent = doc.name;
  const content = $("review-content");
  const state = element("div", undefined, "detail-status");
  state.append(statusBadge(doc.status), element("span", (modes[doc.mode] ?? doc.mode) + " · " + displayDate(doc.created)));
  if (["review", "failed"].includes(doc.status)) {
    state.append(action("Relancer l’extraction", "button secondary", (event) => reprocessDocument(doc, event)));
  }
  const results = element("div", undefined, "review-results");
  if (doc.group && doc.group.status !== "failed") {
    state.append(action("Ouvrir la facture regroupée", "button solid", () => openReview(doc.group.id)));
  }
  if (sameDocument) {
    content.querySelector(".detail-status").replaceWith(state);
    content.querySelector(".review-results").replaceWith(results);
  } else {
    content.replaceChildren(state, originalPreview(doc, targetPage), results);
  }
  if (!doc.result || ["queued", "processing", "failed"].includes(doc.status)) {
    if (doc.mode === "paddle-vl" && doc.status === "processing") {
      results.append(element("p", "Lecture locale en cours. Le premier chargement de PaddleOCR-VL peut prendre quelques minutes.", "hint"));
    }
    results.append(element("p", doc.error || "Les données extraites s’afficheront à la fin du traitement.", doc.error ? "notice error" : "hint"));
    return;
  }
  const modelsRun = [...new Set((doc.result.pages || []).flatMap((page) => page.models_run || []))];
  const reused = doc.result.pages?.filter(page => page.vl_cached).length;
  if (reused) results.append(element("p", "PaddleOCR-VL · transcription locale réutilisée sur " + reused + " page(s) identique(s).", "hint"));
  if (doc.mode === "paddle-vl" && doc.result.pages?.every(page => page.engine === "pdf")) {
    results.append(element("p", "Texte du PDF lu directement. PaddleOCR-VL intervient sur les pages scannées.", "hint"));
  }
  if (modelsRun.length) results.append(element("p", "Modèles exécutés · " + modelsRun.join(", "), "hint"));
  const reviewIssues = (doc.result.issues || []).flatMap((issue) => {
    const legacy = issue.match(/^Champ manquant · (\w+)$/);
    if (!legacy) return [issue];
    if (["total", "currency"].includes(legacy[1])) {
      return [labels[legacy[1]] + " à renseigner pour vérifier la facture"];
    }
    return [];
  });
  if (reviewIssues.length) {
    const issues = element("div", undefined, "issues");
    const list = element("ul");
    for (const issue of reviewIssues) list.append(element("li", issue));
    issues.append(element("strong", "Points à vérifier"), list);
    results.append(issues);
  }
  results.append(action("Analyser dans l’assistant", "button solid", () => analyzeDocument(doc.id)));
  if (doc.group && doc.group.status !== "failed") {
    results.append(element("p", "Cette page appartient à " + doc.group.name + ". Vérifiez les montants dans la facture regroupée.", "hint"));
  } else if (doc.result.kind === "financial_statement") {
    results.append(statementForm(doc));
  } else {
    results.append(fieldsForm(doc));
  }
  results.append(evidencePages(doc.result.pages || []));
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
      body: JSON.stringify({
        question, history: history.slice(-8),
        filters: $("assistant-statement").value ? { id: Number($("assistant-statement").value) } : {}
      })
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

let preparingVL = false;
function showVLStatus(ready) {
  const active = $("mode").value === "paddle-vl";
  $("prepare-vl").hidden = !active || ready || preparingVL;
  $("vl-status").hidden = !active;
  $("vl-status").textContent = preparingVL
    ? "Préparation en cours… Tu peux déjà importer un document."
    : ready ? "PaddleOCR-VL est prêt. Libération après 10 minutes d’inactivité." : "";
}
async function refreshVL() {
  if ($("mode").value !== "paddle-vl") return showVLStatus(false);
  if (!preparingVL) showVLStatus((await api("/api/health").catch(() => ({}))).paddle_vl_ready);
}
$("mode").addEventListener("change", () => {
  $("mode-hint").textContent = modeHints[$("mode").value];
  refreshVL();
});
$("prepare-vl").addEventListener("click", async () => {
  preparingVL = true;
  showVLStatus(false);
  try {
    await api("/api/paddle-vl/prepare", {method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
    preparingVL = false;
    showVLStatus(true);
  } catch {
    preparingVL = false;
    showVLStatus(false);
    $("vl-status").textContent = "Préchargement indisponible. Un nouvel essai sera fait au prochain scan.";
  }
});
window.setInterval(() => {
  if (!document.hidden && $("mode").value === "paddle-vl") refreshVL();
}, 20000);
$("browse").addEventListener("click", () => $("files").click());
$("files").addEventListener("change", () => upload($("files").files));
async function loadDemo(event) {
  const button = event.currentTarget;
  const file = button.dataset.demo;
  button.disabled = true;
  try {
    const response = await fetch("/static/" + file);
    if (!response.ok) throw new Error("Le document exemple est indisponible.");
    const blob = await response.blob();
    await upload([new File([blob], file, { type: blob.type })]);
  } catch (err) {
    notice("upload-notice", err.message, true);
  } finally {
    button.disabled = false;
  }
}
for (const button of document.querySelectorAll("[data-demo]")) button.addEventListener("click", loadDemo);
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
for (const button of $("assistant-examples").querySelectorAll("[data-question]")) {
  button.addEventListener("click", () => {
    if (submitting) return;
    $("question").value = button.dataset.question;
    $("ask-form").requestSubmit();
  });
}
$("assistant-statement").addEventListener("change", () => { history = []; });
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
api("/api/health").then(health => {
  const option = $("mode").querySelector('[value="paddle-vl"]');
  option.disabled = !health.paddle_vl;
  if (option.disabled) option.textContent = "PaddleOCR-VL · non installé";
}).catch(() => {});
loadList();
startUpdates();
