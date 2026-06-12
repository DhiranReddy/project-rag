const state = {
  busy: false,
  toastTimer: null,
};

const els = {
  healthBadge: document.querySelector("#healthBadge"),
  uploadForm: document.querySelector("#uploadForm"),
  fileInput: document.querySelector("#fileInput"),
  fileLabel: document.querySelector("#fileLabel"),
  uploadButton: document.querySelector("#uploadButton"),
  refreshDocs: document.querySelector("#refreshDocs"),
  documentsList: document.querySelector("#documentsList"),
  queryForm: document.querySelector("#queryForm"),
  questionInput: document.querySelector("#questionInput"),
  topKInput: document.querySelector("#topKInput"),
  queryButton: document.querySelector("#queryButton"),
  clearButton: document.querySelector("#clearButton"),
  answerPanel: document.querySelector("#answerPanel"),
  answerTitle: document.querySelector("#answerTitle"),
  answerStats: document.querySelector("#answerStats"),
  answerText: document.querySelector("#answerText"),
  sources: document.querySelector("#sources"),
  toast: document.querySelector("#toast"),
};

function setBusy(isBusy, target) {
  state.busy = isBusy;
  if (target) {
    target.disabled = isBusy;
  }
}

function showToast(message, type = "info") {
  clearTimeout(state.toastTimer);
  els.toast.textContent = message;
  els.toast.className = `toast ${type === "error" ? "error" : ""}`.trim();
  els.toast.hidden = false;
  state.toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, 4200);
}

async function request(path, options = {}) {
  const response = await fetch(path, options);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await response.json() : await response.text();

  if (!response.ok) {
    const detail = typeof data === "object" ? data.detail || JSON.stringify(data) : data;
    throw new Error(detail || `Request failed with ${response.status}`);
  }

  return data;
}

async function checkHealth() {
  try {
    const data = await request("/health");
    els.healthBadge.textContent = data.provider || "Healthy";
    els.healthBadge.className = "badge ok";
  } catch (error) {
    els.healthBadge.textContent = "Offline";
    els.healthBadge.className = "badge fail";
  }
}

function renderDocuments(data) {
  const docs = data.documents || [];
  els.documentsList.innerHTML = "";

  if (!docs.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No documents indexed.";
    els.documentsList.appendChild(empty);
    return;
  }

  for (const doc of docs) {
    const row = document.createElement("article");
    row.className = "doc-row";

    const info = document.createElement("div");
    const name = document.createElement("div");
    name.className = "doc-name";
    name.textContent = doc.filename;

    const meta = document.createElement("div");
    meta.className = "doc-meta";
    meta.textContent = `${doc.chunks} ${doc.chunks === 1 ? "chunk" : "chunks"}`;

    const button = document.createElement("button");
    button.className = "delete-button";
    button.type = "button";
    button.title = `Delete ${doc.filename}`;
    button.setAttribute("aria-label", `Delete ${doc.filename}`);
    button.textContent = "X";
    button.addEventListener("click", () => deleteDocument(doc.filename, button));

    info.append(name, meta);
    row.append(info, button);
    els.documentsList.appendChild(row);
  }
}

async function loadDocuments() {
  els.refreshDocs.disabled = true;
  try {
    const data = await request("/documents/list");
    renderDocuments(data);
  } catch (error) {
    els.documentsList.innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
  } finally {
    els.refreshDocs.disabled = false;
  }
}

async function uploadDocument(event) {
  event.preventDefault();
  const file = els.fileInput.files[0];
  if (!file) {
    showToast("Choose a document first.", "error");
    return;
  }

  const body = new FormData();
  body.append("file", file);

  setBusy(true, els.uploadButton);
  els.uploadButton.textContent = "Uploading";

  try {
    const data = await request("/documents/upload", {
      method: "POST",
      body,
    });
    showToast(`${data.filename} indexed with ${data.chunks_created} chunks.`);
    els.uploadForm.reset();
    els.fileLabel.textContent = "Choose file";
    await loadDocuments();
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    els.uploadButton.textContent = "Upload";
    setBusy(false, els.uploadButton);
  }
}

async function deleteDocument(filename, button) {
  button.disabled = true;
  try {
    const data = await request(`/documents/${encodeURIComponent(filename)}`, {
      method: "DELETE",
    });
    showToast(data.message);
    await loadDocuments();
  } catch (error) {
    showToast(error.message, "error");
    button.disabled = false;
  }
}

async function queryDocuments(event) {
  event.preventDefault();
  const question = els.questionInput.value.trim();
  const topK = Number.parseInt(els.topKInput.value, 10);

  if (!question) {
    showToast("Enter a question.", "error");
    return;
  }

  setBusy(true, els.queryButton);
  els.queryButton.textContent = "Asking";
  els.answerPanel.classList.remove("empty");
  els.answerTitle.textContent = "Working";
  els.answerText.textContent = "Searching documents and generating an answer...";
  els.answerStats.innerHTML = "";
  els.sources.innerHTML = "";

  try {
    const data = await request("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK }),
    });
    renderAnswer(data);
  } catch (error) {
    els.answerTitle.textContent = "Error";
    els.answerText.textContent = error.message;
    showToast(error.message, "error");
  } finally {
    els.queryButton.textContent = "Ask";
    setBusy(false, els.queryButton);
  }
}

function renderAnswer(data) {
  els.answerTitle.textContent = data.status === "success" ? "Response" : "Result";
  els.answerText.textContent = data.answer || "No answer returned.";
  els.answerStats.innerHTML = "";
  els.sources.innerHTML = "";

  const stats = [
    `Confidence ${Math.round((data.confidence || 0) * 100)}%`,
    `${data.sources_used || 0} sources`,
    `${data.chunks_total || 0} chunks`,
    `${data.processing_time || 0}s`,
  ];

  for (const item of stats) {
    const stat = document.createElement("span");
    stat.className = "stat";
    stat.textContent = item;
    els.answerStats.appendChild(stat);
  }

  for (const source of data.source_files || []) {
    const chip = document.createElement("span");
    chip.className = "source-chip";
    chip.textContent = source;
    els.sources.appendChild(chip);
  }
}

function clearAnswer() {
  els.questionInput.value = "";
  els.answerPanel.classList.add("empty");
  els.answerTitle.textContent = "Ready";
  els.answerStats.innerHTML = "";
  els.answerText.textContent = "Upload documents, then ask a question.";
  els.sources.innerHTML = "";
  els.questionInput.focus();
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files[0];
  els.fileLabel.textContent = file ? file.name : "Choose file";
});

els.uploadForm.addEventListener("submit", uploadDocument);
els.queryForm.addEventListener("submit", queryDocuments);
els.refreshDocs.addEventListener("click", loadDocuments);
els.clearButton.addEventListener("click", clearAnswer);

checkHealth();
loadDocuments();
