import "./style.css";
import { createJob, getJob, getModel } from "./api.js";
import { Uploader } from "./upload.js";
import { trackJob, warningText, STEP_LABELS } from "./progress.js";
import { Viewer } from "./viewer.js";
import { VIEWS } from "./views.js";
import { ToolPanel } from "./tools.js";
import { History, isZero } from "./history.js";
import { exportGlb, exportChanges } from "./exporter.js";
import { fmtSeconds } from "./format.js";
import { SLOT_TITLE } from "./upload.js";

const $ = (id) => document.getElementById(id);
const screens = ["screen-upload", "screen-progress", "screen-viewer"];
function show(id) {
  for (const s of screens) $(s).classList.toggle("hidden", s !== id);
  $("btn-new").classList.toggle("hidden", id === "screen-upload");
}

const state = { jobId: null, glb: null, toolsJson: null, report: null, panel: null, history: null, viewer: null };

// ---------------------------------------------------------------- 1. yükleme
const uploader = new Uploader({
  requiredEl: $("slots-required"),
  optionalEl: $("slots-optional"),
  submitBtn: $("btn-submit"),
  hintEl: $("submit-hint"),
  errorsEl: $("upload-errors"),
  onSubmit: start,
});

async function start(files) {
  const t0 = performance.now(); // jüri süreyi yüklemeden itibaren ölçer
  $("btn-submit").disabled = true;
  $("progress-error").classList.add("hidden");
  $("btn-retry").classList.add("hidden");
  $("progress-steps").innerHTML = "";
  $("progress-fill").style.width = "0%";
  show("screen-progress");
  try {
    const { job_id } = await createJob(files);
    state.jobId = job_id;
    history.replaceState(null, "", `?job=${job_id}`);
    const job = await trackJob(job_id, t0, {
      timerEl: $("progress-timer"), fillEl: $("progress-fill"),
      stepsEl: $("progress-steps"), warnEl: $("progress-warnings"),
    });
    await openModel(job_id, job, t0);
  } catch (err) {
    if (err.fields || err.status === 400) {
      show("screen-upload");
      uploader.refresh();
      uploader.showServerErrors(err);
      return;
    }
    $("progress-error").textContent = err.message;
    $("progress-error").classList.remove("hidden");
    $("btn-retry").classList.remove("hidden");
  } finally {
    $("btn-submit").disabled = !uploader.canSubmit();
  }
}

$("btn-retry").addEventListener("click", () => { history.replaceState(null, "", location.pathname); show("screen-upload"); });
$("btn-new").addEventListener("click", () => { location.href = location.pathname; });

// ---------------------------------------------------------------- 2. görüntüleyici
async function openModel(jobId, job, t0) {
  const { glb, tools, report } = await getModel(jobId);
  Object.assign(state, { jobId, glb, toolsJson: tools, report });
  show("screen-viewer");
  if (!state.viewer) state.viewer = new Viewer($("viewport"));
  const viewer = state.viewer;
  const info = await viewer.load(glb, tools);

  state.history = new History(Object.fromEntries(tools.tools.map((t) => [t.id, 0])));
  state.panel = new ToolPanel($("tool-list"), viewer, tools, {
    onCommit: (values) => { state.history.push(values); refreshButtons(); },
    onChange: () => refreshButtons(),
  });
  buildPresets(tools.presets || []);

  // F18: yüklemeden düzenlenebilir modele süre (ilk kare çizildikten sonra)
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const total = t0 != null ? (performance.now() - t0) / 1000 : null;
    renderInfo(job, info, total);
  }));
  refreshButtons();
}

function renderInfo(job, info, totalS) {
  const badge = $("timer-badge");
  if (totalS != null) {
    badge.textContent = `Model ${fmtSeconds(totalS)}'de hazır`;
    badge.classList.remove("hidden");
  } else badge.classList.add("hidden");

  const rows = [];
  if (totalS != null) rows.push(["Yüklemeden modele", fmtSeconds(totalS)]);
  if (job?.elapsed_s) rows.push(["Sunucu süresi", fmtSeconds(job.elapsed_s)]);
  for (const [k, v] of Object.entries(job?.timings || {})) rows.push([`· ${STEP_LABELS[k] || k}`, fmtSeconds(v)]);
  rows.push(["Vertex sayısı", info.vertexCount.toLocaleString("tr-TR")]);
  const mock = state.toolsJson?.mock || state.report?.mock || (job?.pipeline || "").includes("mock");
  $("model-info").innerHTML =
    (mock ? `<div class="mock-flag">SAHTE MODEL (geliştirme)</div>` : "") +
    `<table>${rows.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("")}</table>`;

  const ws = job?.warnings || [];
  const wEl = $("viewer-warnings");
  wEl.classList.toggle("hidden", ws.length === 0);
  wEl.innerHTML = ws.map((w) => {
    const view = typeof w === "object" && w.view ? `<b>${SLOT_TITLE[w.view] || w.view}:</b> ` : "";
    return `<div>⚠ ${view}${warningText(w)}</div>`;
  }).join("");
}

// ---------------------------------------------------------------- görünümler ve modlar
const viewBtns = $("view-buttons");
viewBtns.innerHTML = VIEWS.map((v) => `<button type="button" data-view="${v.id}" title="Kısayol: ${v.key}">${v.label}</button>`).join("");
viewBtns.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-view]");
  if (b && state.viewer) state.viewer.goTo(b.dataset.view);
});

const modeBtns = $("mode-buttons");
modeBtns.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-mode]");
  if (b) setMode(b.dataset.mode);
});

function setMode(mode) {
  if (!state.viewer) return;
  state.viewer.setMode(mode);
  for (const b of modeBtns.querySelectorAll("button")) b.classList.toggle("active", b.dataset.mode === mode);
  const cmp = mode !== "single";
  $("label-left").classList.toggle("hidden", !cmp);
  $("label-right").classList.toggle("hidden", !cmp);
  $("curtain-handle").classList.toggle("hidden", mode !== "curtain");
  $("viewport").classList.toggle("side", mode === "side");
  positionCurtain();
  refreshButtons();
}

// Işık: Fotoğraf (ışıksız, fotoğrafa en yakın) / Şekil (gölgeli, araçların etkisi net görünür)
$("light-buttons").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-light]");
  if (!b || !state.viewer) return;
  state.viewer.setShaded(b.dataset.light === "shape");
  for (const x of $("light-buttons").querySelectorAll("button")) x.classList.toggle("active", x === b);
});

// Perde: sürüklenebilir dikey çizgi
const handle = $("curtain-handle");
function positionCurtain() {
  handle.style.left = `${(state.viewer?.curtain ?? 0.5) * 100}%`;
}
handle.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  handle.setPointerCapture(e.pointerId);
  const move = (ev) => {
    const r = $("viewport").getBoundingClientRect();
    state.viewer.setCurtain((ev.clientX - r.left) / r.width);
    positionCurtain();
  };
  const up = () => { handle.removeEventListener("pointermove", move); handle.removeEventListener("pointerup", up); };
  handle.addEventListener("pointermove", move);
  handle.addEventListener("pointerup", up);
});

// ---------------------------------------------------------------- geri al / sıfırla / şablonlar
function refreshButtons() {
  if (!state.panel) return;
  const values = state.panel.getValues();
  $("btn-undo").disabled = !state.history?.canUndo;
  $("btn-reset").disabled = isZero(values);
  const single = $("label-single");
  const showSingle = state.viewer?.mode === "single" && !isZero(values);
  single.textContent = "SONRASI";
  single.classList.toggle("hidden", !showSingle);
}

function undo() {
  const prev = state.history?.undo();
  if (prev) { state.panel.setValues(prev); refreshButtons(); }
}
$("btn-undo").addEventListener("click", undo);
$("btn-reset").addEventListener("click", async () => {
  await state.panel.animateTo({}, 250);
  state.history.push(state.panel.getValues());
  refreshButtons();
});

function buildPresets(presets) {
  $("presets-section").classList.toggle("hidden", presets.length === 0);
  const box = $("presets");
  box.innerHTML = presets.map((p) => `<button type="button" data-preset="${p.id}">${p.label}</button>`).join("");
  box.onclick = async (e) => {
    const b = e.target.closest("button[data-preset]");
    const p = presets.find((x) => x.id === b?.dataset.preset);
    if (!p) return;
    await state.panel.animateTo(p.values);
    state.history.push(state.panel.getValues());
    refreshButtons();
  };
}

// ---------------------------------------------------------------- dışa aktar
$("btn-export-glb").addEventListener("click", () => state.glb && exportGlb(state.glb, state.jobId));
$("btn-export-json").addEventListener("click", () =>
  state.toolsJson && exportChanges(state.toolsJson, state.panel.getValues(), state.jobId));

// ---------------------------------------------------------------- klavye
window.addEventListener("keydown", (e) => {
  if ($("screen-viewer").classList.contains("hidden")) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
  if (e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey || e.altKey) return;
  const v = VIEWS.find((x) => x.key === e.key);
  if (v) state.viewer?.goTo(v.id);
});

// ---------------------------------------------------------------- ?job=<id>: biten işi doğrudan aç
const params = new URLSearchParams(location.search);
if (params.get("job")) {
  const id = params.get("job");
  show("screen-progress");
  getJob(id)
    .then((job) => {
      if (job.status === "done") return openModel(id, job, null);
      if (job.status === "failed") throw new Error(job.error || "Model üretilemedi.");
      return trackJob(id, performance.now(), {
        timerEl: $("progress-timer"), fillEl: $("progress-fill"),
        stepsEl: $("progress-steps"), warnEl: $("progress-warnings"),
      }).then((j) => openModel(id, j, null));
    })
    .catch((err) => {
      $("progress-error").textContent = err.message.includes("bulunamadı") ? "Bu model artık sunucuda yok." : err.message;
      $("progress-error").classList.remove("hidden");
      $("btn-retry").classList.remove("hidden");
    });
}
