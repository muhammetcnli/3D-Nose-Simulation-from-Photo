import "@fontsource-variable/schibsted-grotesk";
import "./style.css";
import { createJob, getJob, getModel } from "./api.js";
import { Uploader } from "./upload.js";
import { trackJob, warningText, STEP_LABELS } from "./progress.js";
import { Viewer } from "./viewer.js";
import { VIEWS } from "./views.js";
import { ToolPanel } from "./tools.js";
import { History, isZero } from "./history.js";
import { exportGlb, exportChanges, fileName } from "./exporter.js";
import { SLOT_TITLE } from "./upload.js";
import { computeMetrics, metricDefs, inRange } from "./metrics.js";
import { verifyTools } from "./verify.js";
import { showPhoneDialog, JobWatcher, isTouchDevice } from "./phone.js";
import { buildPafta, downloadPafta, printPafta } from "./pafta.js";
import { ProofController } from "./proof.js";
import { fmtNumber, fmtValue, fmtSeconds, normUnit } from "./format.js";

const $ = (id) => document.getElementById(id);
const screens = ["screen-upload", "screen-progress", "screen-viewer"];
function show(id) {
  for (const s of screens) $(s).classList.toggle("hidden", s !== id);
  document.body.dataset.screen = id;
  $("btn-new").classList.toggle("hidden", id === "screen-upload");
}

const state = { jobId: null, glb: null, toolsJson: null, report: null, panel: null, history: null, viewer: null };

// ---------------------------------------------------------------- 1. yükleme
const uploader = new Uploader({
  requiredEl: $("slots-required"),
  optionalEl: $("slots-optional"),
  videoEl: $("slots-video"),
  modeBtns: document.querySelectorAll(".mode-pick [data-mode]"),
  modeSections: document.querySelectorAll("[data-upmode]"),
  leadEl: $("upload-lead"),
  submitBtn: $("btn-submit"),
  hintEl: $("submit-hint"),
  errorsEl: $("upload-errors"),
  onSubmit: start,
});

async function start(files, mode) {
  const t0 = performance.now(); // jüri süreyi yüklemeden itibaren ölçer
  watcher.stop();
  $("btn-submit").disabled = true;
  try {
    showProgress();
    const { job_id } = await createJob(files, mode);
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

// ---------------------------------------------------------------- toplu seçim
function bulkAssign(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  const { assigned, unmatched } = uploader.assignMany(files);
  const box = $("bulk-report");
  box.classList.toggle("hidden", unmatched.length === 0);
  box.innerHTML = unmatched.length
    ? `<b>${assigned.length} dosya yerleşti.</b> Adından alanı anlaşılamayanlar (elle ilgili alana bırakın): ` +
      unmatched.map((n) => `<code>${n.replace(/</g, "&lt;")}</code>`).join(", ")
    : "";
}
$("btn-bulk").addEventListener("click", () => $("bulk-input").click());
$("bulk-input").addEventListener("change", (e) => { bulkAssign(e.target.files); e.target.value = ""; });
const upScreen = $("screen-upload");
upScreen.addEventListener("dragover", (e) => { e.preventDefault(); upScreen.classList.add("drag-over"); });
upScreen.addEventListener("dragleave", (e) => { if (!upScreen.contains(e.relatedTarget)) upScreen.classList.remove("drag-over"); });
upScreen.addEventListener("drop", (e) => {
  e.preventDefault(); upScreen.classList.remove("drag-over");
  bulkAssign(e.dataTransfer.files);
});

// ---------------------------------------------------------------- sistem durumu (sahte pipeline / ısınma)
async function pollHealth() {
  let h;
  try { h = await (await fetch("/api/health", { cache: "no-store" })).json(); }
  catch { setTimeout(pollHealth, 3000); return; }
  // Sahte pipeline kritik: büyük şerit. Isınma durumu yalnız üst çubukta küçük nokta (geliştirici bilgisi).
  const box = $("sys-status"), dot = $("sys-dot");
  box.className = "msg-box error";
  box.textContent = h.mock ? "⚠ SAHTE PIPELINE çalışıyor: gerçek model üretilmez. " +
    (h.missing_assets?.length ? `Eksik dosyalar: ${h.missing_assets.join(", ")}.` : "Sunucu NOSE_MOCK=1 ile başlatılmış.") : "";
  box.classList.toggle("hidden", !h.mock);
  const st = h.mock ? null : h.warm === "running" || h.warm === "idle" ? ["warming", "Hazırlanıyor…", "Modeller belleğe yükleniyor"]
    : h.warm === "ready" ? ["", "Hazır", `Isınma ${String(h.warm_s).replace(".", ",")} sn`]
    : h.warm === "failed" ? ["failed", "Hazır", "Isınma başarısız oldu; ilk model biraz yavaş olabilir"] : null;
  dot.classList.toggle("hidden", !st);
  if (st) { dot.className = `sys-dot ${st[0]}`; dot.textContent = st[1]; dot.title = st[2]; }
  if (!h.mock && (h.warm === "running" || h.warm === "idle")) setTimeout(pollHealth, 2000);
}
pollHealth();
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
  viewer.onTurntableStop = () => $("btn-turntable").setAttribute("aria-pressed", "false");
  // ipucu: ilk sürükleme / yakınlaştırmada kaybolur
  $("vp-hint").classList.remove("gone");
  viewer.onInteract = () => $("vp-hint").classList.add("gone");
  $("btn-turntable").setAttribute("aria-pressed", "false");
  viewer.reveal();

  state.history = new History(Object.fromEntries(tools.tools.map((t) => [t.id, 0])));
  if (!state.proof) {
    state.proof = new ProofController({
      viewer,
      els: { bar: $("proof-bar"), views: $("proof-views"), opacity: $("proof-opacity"), after: $("btn-proof-after"),
             acc: $("proof-acc"), status: $("proof-status"), button: $("btn-proof-mode") },
      getValues: () => state.panel.getValues(),
      setCurtainVisible: () => setMode("proof"),
    });
  }
  if (viewer.mode === "proof") setMode("single");
  await state.proof.setJob(jobId, report);

  state.panel = new ToolPanel($("tool-list"), viewer, tools, {
    onCommit: (values) => { state.history.push(values); refreshButtons(); state.proof?.onValuesChanged(); },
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

// Rozet: süre + doğruluk (benzerliğin kanıtı). Profil siluet sapması varsa o, yoksa ortalama izdüşüm hatası.
function accuracyText(report) {
  const a = report?.accuracy || {};
  if (a.silhouette_err_mm != null) return [`Profil sapması ${fmtNumber(a.silhouette_err_mm, 2)} mm`,
    "Burun profilinin yan fotoğraflardaki siluetten ortalama uzaklığı (nasion → burun altı)"];
  if (a.reproj_px_mean != null) return [`İzdüşüm hatası ${fmtNumber(a.reproj_px_mean, 1)} px`,
    "Yüz noktalarının fotoğraflardaki yerlerinden ortalama uzaklığı"];
  return null;
}
function sourcesText(report) {
  const photos = (report?.views || []).filter((v) => !String(v.name).startsWith("video")).length;
  const vid = (report?.video?.selected || []).length;
  if (report?.video?.mode === "video") return `Video (${photos + vid} kare)`;
  return photos ? `${photos} fotoğraf${vid ? ` + video (${vid} kare)` : ""}` : null;
}

function renderInfo(job, info, totalS) {
  const badge = $("timer-badge");
  const time = totalS != null ? `Model ${fmtSeconds(totalS)}'de hazır`
    : job?.elapsed_s ? `Sunucuda ${fmtSeconds(job.elapsed_s)}'de üretildi` : null;   // yenilendi: sunucu süresi
  const acc = accuracyText(state.report), src = sourcesText(state.report);
  const parts = [time && `<span>${time}</span>`, acc && `<span class="acc" title="${acc[1]}">${acc[0]}</span>`,
    src && `<span class="src">${src}</span>`].filter(Boolean);
  badge.innerHTML = parts.join("");
  badge.classList.toggle("hidden", parts.length === 0);

  const rows = [];
  if (totalS != null) rows.push(["Yüklemeden modele", fmtSeconds(totalS)]);
  if (job?.elapsed_s) rows.push(["Sunucu süresi", fmtSeconds(job.elapsed_s)]);
  for (const [k, v] of Object.entries(job?.timings || {})) rows.push([`· ${STEP_LABELS[k] || k}`, fmtSeconds(v)]);
  rows.push(["Vertex sayısı", info.vertexCount.toLocaleString("tr-TR")]);
  // F13: videodan şekle katılan kareler (doku yalnız fotoğraflardan)
  const vsel = state.report?.video?.selected || [];
  if (vsel.length) rows.push(["Videodan kare", `${vsel.length} (${vsel.map((s) => s.label.replace(/^Video /, "")).join(", ")})`]);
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
  if (!b || !state.viewer) return;
  if (state.viewer.mode === "proof") setMode("single");
  state.viewer.goTo(b.dataset.view);
});

const modeBtns = $("mode-buttons");
modeBtns.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-mode]");
  if (b) setMode(b.dataset.mode);
});

async function setMode(mode) {
  if (!state.viewer) return;
  if (mode === "proof") {
    if (!(await state.proof?.enter())) mode = "single";
  } else state.proof?.leave();
  state.viewer.setMode(mode);
  for (const b of modeBtns.querySelectorAll("button")) b.classList.toggle("active", b.dataset.mode === mode);
  const proofAfter = mode === "proof" && !!state.proof?.state?.showAfter;
  const cmp = mode === "side" || mode === "curtain" || proofAfter;
  $("label-left").classList.toggle("hidden", !cmp);
  $("label-right").classList.toggle("hidden", !cmp);
  $("curtain-handle").classList.toggle("hidden", !(mode === "curtain" || proofAfter));
  $("viewport").classList.toggle("side", mode === "side");
  $("viewport").classList.toggle("curtain", mode === "curtain" || proofAfter);
  // yan yana 2×2: alt satır sabit profil; satır ayracı ve etiketi yalnız yükseklik yetiyorsa (Viewer ile aynı ölçüt)
  const vp = $("viewport"), grid = mode === "side" && vp.clientHeight >= 520 && vp.clientWidth / 2 >= 300;
  vp.classList.toggle("grid", grid);
  vp.style.setProperty("--split", `${Math.round(state.viewer.sideSplit() * 100)}%`);
  $("label-profile").classList.toggle("hidden", !grid);
  $("vp-hint").classList.toggle("hidden", mode !== "single");   // karşılaştırmada alt panellerin üstüne biniyordu
  positionCurtain();
  refreshButtons();
}

$("btn-turntable").addEventListener("click", () => {
  if (!state.viewer) return;
  const on = $("btn-turntable").getAttribute("aria-pressed") !== "true";
  if (on && state.viewer.mode === "proof") setMode("single");
  state.viewer.setTurntable(on);
  $("btn-turntable").setAttribute("aria-pressed", String(on));
});
if (isTouchDevice()) $("vp-hint").textContent = "Parmakla döndürün, iki parmakla yakınlaştırın";

// Işık: Fotoğraf (ışıksız, fotoğrafa en yakın) / Şekil (gölgeli, araçların etkisi net görünür)
$("light-buttons").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-light]");
  if (!b || !state.viewer) return;
  state.viewer.setShaded(b.dataset.light === "shape");
  for (const x of $("light-buttons").querySelectorAll("button")) x.classList.toggle("active", x === b);
});

// Perde: sürüklenebilir dikey çizgi
const handle = $("curtain-handle");
// Kanıt modunda perde fotoğrafın dikdörtgenine göre, diğer modlarda tüm viewport'a göre
function curtainSpan() {
  const v = state.viewer;
  if (v?.mode === "proof" && v.proof) { const R = v.proofRect(); return { x: R.x, w: R.w }; }
  return { x: 0, w: $("viewport").clientWidth };
}
function positionCurtain() {
  const { x, w } = curtainSpan();
  const hx = x + (state.viewer?.curtain ?? 0.5) * w;
  handle.style.left = `${hx}px`;
  // perdede etiketler tutamaçla birlikte gider: öncesi solunda, sonrası sağında
  const L = $("label-left"), R = $("label-right");
  if ($("viewport").classList.contains("curtain")) {
    const vw = $("viewport").clientWidth;
    L.style.left = `${Math.max(12, hx - L.offsetWidth - 34)}px`;
    R.style.left = `${Math.min(vw - R.offsetWidth - 12, hx + 34)}px`;
    R.style.right = "auto";
  } else {
    L.style.left = ""; R.style.left = ""; R.style.right = "";
  }
}
window.addEventListener("resize", () => {
  positionCurtain();
  if (state.viewer?.mode === "side") setMode("side");   // 2×2 / 1×2 geçişi
});
handle.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  handle.setPointerCapture(e.pointerId);
  const move = (ev) => {
    const r = $("viewport").getBoundingClientRect(), { x, w } = curtainSpan();
    state.viewer.setCurtain((ev.clientX - r.left - x) / w);
    positionCurtain();
  };
  const up = () => { handle.removeEventListener("pointermove", move); handle.removeEventListener("pointerup", up); };
  handle.addEventListener("pointermove", move);
  handle.addEventListener("pointerup", up);
});

// ---------------------------------------------------------------- geri al / sıfırla / şablonlar
// Değişiklik özeti: hangi araç ne kadar (çipe tıklayınca araç görünür)
const TOOL_SHORT = {
  dorsal_hump: "Sırt kemeri", tip_projection: "Uç çıkıklığı", tip_rotation: "Uç kalkıklığı",
  tip_width: "Uç genişliği", alar_base: "Kanat tabanı", dorsum_width: "Sırt genişliği",
};
function renderSummary(values) {
  const el = $("change-summary"), tools = state.toolsJson?.tools || [];
  const ch = tools.filter((t) => Math.abs(values[t.id] || 0) > 1e-9);
  if (!ch.length) {
    el.innerHTML = `<span class="cs-empty">Değişiklik yok. Araçları kaydırın ya da bir şablon seçin.</span>`;
    return;
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  el.innerHTML = `<span class="cs-count">${ch.length} değişiklik</span>` + ch.map((t) =>
    `<button type="button" class="cs-chip" data-tool="${esc(t.id)}" title="${esc(t.label)}">`
    + `${esc(TOOL_SHORT[t.id] || t.label)} <b>${fmtValue(values[t.id], normUnit(t.unit))}</b></button>`).join("");
}
$("change-summary").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-tool]");
  if (!b || !state.panel) return;
  selectTab("tools");
  state.panel.focus(b.dataset.tool);
});

// Panel sekmeleri
function selectTab(id) {
  for (const b of $("panel-tabs").querySelectorAll("button[data-tab]")) b.setAttribute("aria-selected", String(b.dataset.tab === id));
  for (const p of document.querySelectorAll(".tab-pane")) p.classList.toggle("hidden", p.dataset.pane !== id);
}
$("panel-tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-tab]");
  if (b) selectTab(b.dataset.tab);
});

function refreshButtons() {
  if (!state.panel) return;
  const values = state.panel.getValues();
  renderSummary(values);
  $("btn-undo").disabled = !state.history?.canUndo;
  $("btn-reset").disabled = isZero(values);
  const single = $("label-single");
  const showSingle = state.viewer?.mode === "single" && !isZero(values);
  single.textContent = "Sonrası";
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
  // disabled / title: kişiye göre (ör. sırt zaten düzse "Düz sırt" kapalı ve nedeni üzerinde)
  const attr = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  box.innerHTML = presets.map((p) => `<button type="button" data-preset="${attr(p.id)}"`
    + `${p.title ? ` title="${attr(p.title)}"` : ""}${p.disabled ? " disabled" : ""}>${attr(p.label)}</button>`).join("");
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
  $("metrics-empty").classList.toggle("hidden", defs.length > 0);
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
const prefix = () => $("export-prefix").value;
$("btn-export-glb").addEventListener("click", () => state.glb && exportGlb(state.glb, state.jobId, prefix()));
$("btn-export-json").addEventListener("click", () =>
  state.toolsJson && exportChanges(state.toolsJson, state.panel.getValues(), state.jobId,
    { metricsBefore: state.metricsBefore, metricsAfter: state.metricsAfter }, prefix()));

// ---------------------------------------------------------------- pafta (F17)
function makePafta() {
  if (!state.viewer?.editedMesh) return null;
  return buildPafta(state.viewer, state.toolsJson, state.panel.getValues(),
    state.metricsBefore, state.metricsAfter, state.jobId);
}
$("btn-pafta-png").addEventListener("click", () => {
  const c = makePafta();
  if (c) downloadPafta(c, state.jobId, fileName(prefix(), "pafta", state.jobId, "png"));
});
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
