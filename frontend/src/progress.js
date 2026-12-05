// İlerleme ekranı: 500 ms'de bir iş durumu, canlı sayaç, adım süreleri (F18).
import { getJob } from "./api.js";
import { fmtSeconds } from "./format.js";

export const STEP_LABELS = {
  queued: "Sırada bekliyor",
  preprocess: "Fotoğraflar hazırlanıyor",
  fit: "Yüz oturtuluyor",
  nose: "Burun inceleniyor",
  texture: "Doku oluşturuluyor",
  tools: "Araçlar hazırlanıyor",
  export: "Model kaydediliyor",
};
const ORDER = ["preprocess", "fit", "nose", "texture", "tools", "export"];

export function warningText(w) {
  if (typeof w === "string") return w;
  return w?.message || JSON.stringify(w);
}

export function trackJob(jobId, t0, { timerEl, fillEl, stepsEl, warnEl }) {
  let stopped = false;
  const tick = () => {
    if (stopped) return;
    timerEl.textContent = fmtSeconds((performance.now() - t0) / 1000);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);

  const renderSteps = (job) => {
    const known = [...ORDER];
    for (const k of Object.keys(job.timings || {})) if (!known.includes(k)) known.push(k);
    if (job.step && !known.includes(job.step) && !["queued", "done"].includes(job.step)) known.push(job.step);
    const cur = known.indexOf(job.step);
    stepsEl.innerHTML = known.map((id, i) => {
      const t = job.timings?.[id];
      const state = job.status === "done" || (t != null && id !== job.step) ? "done"
        : id === job.step ? "active" : cur >= 0 && i < cur ? "done" : "";
      return `<li class="${state}"><span>${STEP_LABELS[id] || id}</span>` +
        `<span class="t">${t != null ? fmtSeconds(t) : state === "active" ? "…" : ""}</span></li>`;
    }).join("");
    fillEl.style.width = `${Math.round((job.status === "done" ? 1 : job.progress || 0) * 100)}%`;
    const ws = job.warnings || [];
    warnEl.classList.toggle("hidden", ws.length === 0);
    warnEl.innerHTML = ws.map((w) => `<div>⚠ ${warningText(w)}</div>`).join("");
  };

  return new Promise((resolve, reject) => {
    let fails = 0;
    const poll = async () => {
      try {
        const job = await getJob(jobId);
        fails = 0;
        renderSteps(job);
        if (job.status === "done") { stopped = true; return resolve(job); }
        if (job.status === "failed") {
          stopped = true;
          const e = new Error(job.error || "Model üretilemedi.");
          e.job = job;
          return reject(e);
        }
      } catch (e) {
        if (++fails >= 10) { stopped = true; return reject(new Error("Sunucuyla bağlantı koptu.")); }
      }
      setTimeout(poll, 500);
    };
    poll();
  });
}
