import "./style.css";
import { createJob, getJob, getModel } from "./api.js";
import { Uploader } from "./upload.js";
import { trackJob, warningText, STEP_LABELS } from "./progress.js";
import { Viewer } from "./viewer.js";
import { VIEWS } from "./views.js";
import { ToolPanel } from "./tools.js";
import { History, isZero } from "./history.js";
import { exportGlb, exportChanges } from "./exporter.js";
import { SLOT_TITLE } from "./upload.js";
import { computeMetrics, metricDefs, inRange } from "./metrics.js";
import { verifyTools } from "./verify.js";
import { showPhoneDialog, JobWatcher, isTouchDevice } from "./phone.js";
import { buildPafta, downloadPafta, printPafta } from "./pafta.js";
import { fmtNumber, fmtValue, fmtSeconds } from "./format.js";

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
  watcher.stop();
  $("btn-submit").disabled = true;
  try {
    showProgress();
    const { job_id } = await createJob(files);
    await follow(job_id, t0);
  } catch (err) {
    if (err.fields || err.status === 400) {
      show("screen-upload");
      uploader.refresh();
      uploader.showServerErrors(err);
      startWatcher();
      return;
    }
    showProgressError(err);
  } finally {
    $("btn-submit").disabled = !uploader.canSubmit();
  }
}

function showProgress() {
  $("progress-error").classList.add("hidden");
  $("btn-retry").classList.add("hidden");
  $("progress-steps").innerHTML = "";
  $("progress-fill").style.width = "0%";
  show("screen-progress");
}

function showProgressError(err) {
  $("progress-error").textContent = err.message;
  $("progress-error").classList.remove("hidden");
  $("btn-retry").classList.remove("hidden");
}

// İşi takip et ve bitince modeli aç (kendi yüklememiz ya da telefondan gelen iş)
async function follow(jobId, t0) {
  state.jobId = jobId;
  history.replaceState(null, "", `?job=${jobId}`);
  const job = await trackJob(jobId, t0, {
    timerEl: $("progress-timer"), fillEl: $("progress-fill"),
    stepsEl: $("progress-steps"), warnEl: $("progress-warnings"),
  });
  await openModel(jobId, job, t0);
}

// 10.6: bilgisayar ekranı yükleme sayfasındayken telefondan başlatılan işi yakalar
const watcher = new JobWatcher(async (jobId, ageS) => {
  $("phone-dialog").close();
  const t0 = performance.now() - ageS * 1000;
  showProgress();
  try { await follow(jobId, t0); } catch (err) { showProgressError(err); }
});
function startWatcher() {
  if (!isTouchDevice()) watcher.start();
}
if (isTouchDevice()) $("btn-phone").classList.add("hidden");
$("btn-phone").addEventListener("click", () => showPhoneDialog($("phone-dialog")));

$("btn-retry").addEventListener("click", () => { history.replaceState(null, "", location.pathname); show("screen-upload"); startWatcher(); });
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
    onChange: () => { refreshButtons(); refreshMetrics(); },
  });
  buildPresets(tools.presets || []);
  state.metricsBefore = computeMetrics(viewer.basePositions, tools.ref_vertex);
  refreshMetrics();
  renderVerification();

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

// ---------------------------------------------------------------- klinik ölçümler (10.1) + çizgiler (F15)
function fmtMetric(v, unit) {
  if (v == null || Number.isNaN(v)) return "—";
  return unit === "" ? fmtNumber(v, 2) : `${fmtNumber(v, 1)}${unit === "°" ? "°" : " " + unit}`;
}

function refreshMetrics() {
  if (!state.viewer?.editedMesh) return;
  const after = computeMetrics(state.viewer.positions(), state.toolsJson.ref_vertex);
  const before = state.metricsBefore || {};
  state.metricsAfter = after;
  state.viewer.updateMeasure(after, before);
  const defs = metricDefs(state.toolsJson).filter((d) => after[d.id] != null);
  $("metrics-section").classList.toggle("hidden", defs.length === 0);
  $("metrics-table").innerHTML = defs.map((d) => {
    const a = after[d.id], b = before[d.id];
    const changed = Math.abs(a - b) > (d.unit === "" ? 0.005 : 0.05);
    const st = inRange(a, d.normal);
    const cls = st == null ? "" : st ? "in" : "out";
    const range = d.normal ? `<span class="range">Tipik: ${fmtMetric(d.normal[0], d.unit)} – ${fmtMetric(d.normal[1], d.unit)}</span>` : "";
    return `<tr><td>${d.label}${range}</td><td class="num">` +
      (changed ? `<span class="before">${fmtMetric(b, d.unit)} →</span> ` : "") +
      `<span class="${cls}">${fmtMetric(a, d.unit)}</span></td></tr>`;
  }).join("");
}

function renderVerification() {
  const rows = verifyTools(state.viewer.basePositions, state.panel.tools, state.toolsJson);
  const bad = rows.filter((r) => !r.ok);
  if (bad.length) console.warn("Ölçek doğrulaması: kaydırıcı ile modeldeki hareket uyuşmuyor", bad);
  $("verify-table").innerHTML = rows.map((r) => {
    const m = r.measured == null ? "—" : fmtValue(+r.measured.toFixed(2), r.unit);
    return `<tr><td>${r.label}<span class="range">${r.note || "en yüksek ağırlık " + fmtNumber(r.maxW, 2)}</span></td>` +
      `<td class="num">${fmtValue(r.value, r.unit)} → <span class="${r.ok ? "in" : "bad"}">${m} ${r.ok ? "✓" : "✗"}</span></td></tr>`;
  }).join("");
  $("verify-section").open = bad.length > 0;   // sorun varsa kendiliğinden açılır
}

function toggle(btn, on) { btn.setAttribute("aria-pressed", String(on)); }
$("btn-measure").addEventListener("click", () => {
  const on = $("btn-measure").getAttribute("aria-pressed") !== "true";
  toggle($("btn-measure"), on);
  state.viewer?.setMeasure(on);
  if (on && state.viewer) state.viewer.focusNose("right90");   // çizgiler profilde anlamlı
});
$("btn-heat").addEventListener("click", () => {
  const on = $("btn-heat").getAttribute("aria-pressed") !== "true";
  toggle($("btn-heat"), on);
  state.viewer?.setHeatmap(on);
  $("heat-legend").classList.toggle("hidden", !on);
});

// ---------------------------------------------------------------- dışa aktar
$("btn-export-glb").addEventListener("click", () => state.glb && exportGlb(state.glb, state.jobId));
$("btn-export-json").addEventListener("click", () =>
  state.toolsJson && exportChanges(state.toolsJson, state.panel.getValues(), state.jobId,
    { metricsBefore: state.metricsBefore, metricsAfter: state.metricsAfter }));

// ---------------------------------------------------------------- pafta (F17)
function makePafta() {
  if (!state.viewer?.editedMesh) return null;
  return buildPafta(state.viewer, state.toolsJson, state.panel.getValues(),
    state.metricsBefore, state.metricsAfter, state.jobId);
}
$("btn-pafta-png").addEventListener("click", () => { const c = makePafta(); if (c) downloadPafta(c, state.jobId); });
$("btn-pafta-print").addEventListener("click", () => { const c = makePafta(); if (c) printPafta(c); });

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
if (!params.get("job")) startWatcher();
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
