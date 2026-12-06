// 10.3 Kanıt modu: model, fit'in bulduğu kamerayla orijinal fotoğrafın üstünde (kişiye özgülük kanıtı).
// 10.2 Fotoğrafta sonrası: araç değerleri fotoğrafa uygulanır (sunucu: photo_warp), perdeyle karşılaştırılır.
import * as THREE from "three";
import { fmtNumber } from "./format.js";
import { SLOT_SHORT, SLOT_TITLE } from "./upload.js";

const loader = new THREE.TextureLoader();
function loadTex(url) {
  return new Promise((res, rej) => loader.load(url, (t) => { t.colorSpace = THREE.SRGBColorSpace; res(t); }, undefined, rej));
}

export class ProofController {
  constructor({ viewer, els, getValues, setCurtainVisible }) {
    this.viewer = viewer;
    this.els = els;          // {bar, views, opacity, after, acc, status, button}
    this.getValues = getValues;
    this.setCurtainVisible = setCurtainVisible;
    this.cache = {};
    this.state = null;
    this.warpAvailable = false;
    this.warpTimer = null;
    this.warpSeq = 0;
    els.opacity.addEventListener("input", () => {
      if (this.state) this.state.opacity = els.opacity.value / 100;
    });
    els.after.addEventListener("click", () => this.toggleAfter());
  }

  // Yeni model açıldığında
  async setJob(jobId, report) {
    this.jobId = jobId;
    this.views = (report?.views || []).filter((v) => v.K && v.R && v.t);
    this.accuracy = report?.accuracy || null;
    this.cache = {};
    this.state = null;
    const usable = this.views.length > 0;
    this.els.button.disabled = !usable;
    this.els.button.title = usable ? "Modeli fotoğrafın üstünde gör" : "Bu modelde kamera bilgisi yok";
    // video kareleri (video_r22 …): rapordaki etiket ("Video sağ 21°"), düğmede kısa hali ("V sağ 21°")
    const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
    this.els.views.innerHTML = this.views.map((v) => {
      const title = v.label || SLOT_TITLE[v.name] || v.name;
      const short = v.label ? v.label.replace(/^Video /, "V ") : SLOT_SHORT[v.name] || v.name;
      return `<button type="button" data-proof-view="${esc(v.name)}" title="${esc(title)}">${esc(short)}</button>`;
    }).join("");
    this.els.views.onclick = (e) => {
      const b = e.target.closest("button[data-proof-view]");
      if (b) this.show(b.dataset.proofView);
    };
    const acc = this.accuracy;
    this.els.acc.textContent = acc
      ? [acc.reproj_px_mean != null ? `Ortalama sapma: ${fmtNumber(acc.reproj_px_mean, 1)} px` : null,
         acc.silhouette_err_mm != null ? `Profil silüeti: ${fmtNumber(acc.silhouette_err_mm, 1)} mm` : null,
         acc.intercanthal_mm != null ? `Göz arası: ${fmtNumber(acc.intercanthal_mm, 1)} mm` : null]
        .filter(Boolean).join(" · ")
      : "";
    try {
      const h = await (await fetch("/api/health", { cache: "no-store" })).json();
      this.warpAvailable = !!h.photo_warp;
    } catch { this.warpAvailable = false; }
    this.els.after.classList.toggle("hidden", !this.warpAvailable);
  }

  async enter() {
    if (!this.views.length) return false;
    this.els.bar.classList.remove("hidden");
    const first = this.state?.view || (this.views.find((v) => v.name === "front") || this.views[0]).name;
    await this.show(first);
    return true;
  }

  leave() {
    this.els.bar.classList.add("hidden");
    this.viewer.setProof(null);
  }

  async show(name) {
    const v = this.views.find((x) => x.name === name);
    if (!v) return;
    for (const b of this.els.views.querySelectorAll("button"))
      b.classList.toggle("active", b.dataset.proofView === name);
    if (!this.cache[name]) {
      this.els.status.textContent = "Fotoğraf yükleniyor…";
      this.cache[name] = await loadTex(`/api/jobs/${this.jobId}/views/${name}.jpg`);
      this.els.status.textContent = "";
    }
    const prev = this.state;
    this.state = {
      view: name, photoTex: this.cache[name], afterTex: null, K: v.K, R: v.R, t: v.t,
      width: v.width, height: v.height, opacity: this.els.opacity.value / 100,
      showAfter: prev?.showAfter && this.warpAvailable,
    };
    this.viewer.setProof(this.state);
    if (this.state.showAfter) this.requestWarp(0);
  }

  toggleAfter() {
    if (!this.state) return;
    this.state.showAfter = !this.state.showAfter;
    this.els.after.setAttribute("aria-pressed", String(this.state.showAfter));
    this.setCurtainVisible(this.state.showAfter);
    if (this.state.showAfter) this.requestWarp(0);
  }

  // Araç değerleri değişince (kaydırıcı bırakılınca) 300 ms sonra fotoğrafı yeniden hesapla
  onValuesChanged() {
    if (this.state?.showAfter) this.requestWarp(300);
  }

  requestWarp(delay) {
    clearTimeout(this.warpTimer);
    this.warpTimer = setTimeout(async () => {
      const st = this.state;
      if (!st?.showAfter) return;
      const seq = ++this.warpSeq;
      this.els.status.textContent = "Fotoğraf hesaplanıyor…";
      try {
        const res = await fetch(`/api/jobs/${this.jobId}/photo_after`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ view: st.view, values: this.getValues() }),
        });
        if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `Hata ${res.status}`);
        const url = URL.createObjectURL(await res.blob());
        const tex = await loadTex(url);
        URL.revokeObjectURL(url);
        if (seq !== this.warpSeq || this.state !== st) { tex.dispose(); return; } // eski yanıt
        st.afterTex?.dispose();
        st.afterTex = tex;
        this.els.status.textContent = "";
      } catch (e) {
        this.els.status.textContent = `Fotoğrafta sonrası alınamadı: ${e.message}`;
      }
    }, delay);
  }
}
