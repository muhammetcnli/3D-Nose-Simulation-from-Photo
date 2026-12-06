import { checkPhoto } from "./api.js";
// F1 + F2 (istemci tarafı): etiketli yükleme alanları, sürükle-bırak, önizleme, anlaşılır uyarılar.
export const SLOTS = [
  { id: "front", title: "Ön", short: "Ön", mode: "photo", required: true, angle: 0, hint: "Yüz kameraya dönük, nötr ifade." },
  { id: "right45", title: "Sağ 45°", short: "Sağ 45°", mode: "photo", required: true, angle: 45, hint: "Başınızı kendi sağınıza yaklaşık 45° çevirin." },
  { id: "left45", title: "Sol 45°", short: "Sol 45°", mode: "photo", required: true, angle: -45, hint: "Başınızı kendi solunuza yaklaşık 45° çevirin." },
  { id: "right90", title: "Sağ 90° (profil)", short: "Sağ 90°", mode: "photo", required: false, angle: 90, hint: "Başınızı tamamen sağa çevirin." },
  { id: "left90", title: "Sol 90° (profil)", short: "Sol 90°", mode: "photo", required: false, angle: -90, hint: "Başınızı tamamen sola çevirin." },
  { id: "alt", title: "Alttan (burun altı)", short: "Alttan", mode: "photo", required: false, basal: true, hint: "Telefonu çenenizin altına indirip yukarı doğru çekin; burun delikleri görünsün." },
  { id: "video", title: "Video (5–10 sn)", short: "Video", mode: "video", required: true, video: true, hint: "Baş bir yanda profilden öbür yanda profile kadar yavaşça dönsün." },
];
export const SLOT_TITLE = Object.fromEntries(SLOTS.map((s) => [s.id, s.title]));
// Dar yerler (kanıt modu düğmeleri) için kısa etiket.
export const SLOT_SHORT = Object.fromEntries(SLOTS.map((s) => [s.id, s.short || s.title]));

// "Kisi1_Sag_45.JPG", "right90.jpg", "ön.heic", "IMG_1234.MOV" → alan kimliği ya da null
export function guessSlot(name) {
  const n = name.toLocaleLowerCase("tr-TR")
    .replace(/ğ/g, "g").replace(/ü/g, "u").replace(/ş/g, "s").replace(/ı/g, "i").replace(/ö/g, "o").replace(/ç/g, "c");
  if (VIDEO_RE.test(n)) return "video";
  if (!PHOTO_RE.test(n)) return null;
  const base = n.replace(/\.[a-z0-9]+$/, "");
  const t = base.split(/[^a-z0-9]+/).filter(Boolean);
  const has = (...w) => t.some((x) => w.includes(x));
  const joined = t.join("");
  const starts = (...w) => t.some((x) => w.some((p) => x.startsWith(p)));   // "sagcapraz", "solprofil"
  const right = has("sag", "right", "r") || starts("sag", "right") || /(sag|right)(45|90|profil)/.test(joined) || /^r(45|90)$/.test(t.at(-1) || "");
  const left = has("sol", "left", "l") || starts("sol", "left") || /(sol|left)(45|90|profil)/.test(joined) || /^l(45|90)$/.test(t.at(-1) || "");
  const ninety = has("90", "profil", "profile", "yan", "side") || /(90|profil)/.test(joined);
  if (right && !left) return ninety ? "right90" : "right45";
  if (left && !right) return ninety ? "left90" : "left45";
  if (has("alt", "alttan", "bottom", "basal", "burunalti")) return "alt";
  if (has("on", "onden", "front", "frontal", "0") || /(front|onden)/.test(joined)) return "front";
  return null;
}

const MAX_PHOTO_MB = 60, MAX_VIDEO_MB = 200;
const PHOTO_RE = /\.(jpe?g|png|heic|heif|webp)$/i, VIDEO_RE = /\.(mp4|mov|m4v|webm)$/i;

// Poz çizimleri: fotoğrafta görünecek pozun sade 2B portresi. Kişinin sağı izleyicinin solundadır: "sağa dön"
// pozlarında yüz izleyicinin SOLUNA bakar (right90.jpg ile aynı yön). Sol pozlar sağların aynası.
const SHOULDERS = `<path class="shirt" d="M12 80 C13 67 25 62 40 62 C55 62 67 67 68 80 Z"/>`;
const svg = (body, flip = false) => `<svg viewBox="0 0 80 80" class="pose" aria-hidden="true">
  <g${flip ? ' transform="translate(80 0) scale(-1 1)"' : ""}>${SHOULDERS}${body}</g></svg>`;

// Ön: karşıdan
const FRONT = `
  <path class="skin" d="M34 50 L34 63 L46 63 L46 50 Z"/>
  <ellipse class="skin" cx="25.6" cy="36" rx="2.6" ry="4.6"/><ellipse class="skin" cx="54.4" cy="36" rx="2.6" ry="4.6"/>
  <ellipse class="skin" cx="40" cy="35" rx="14" ry="17.5"/>
  <path class="hair" d="M25.8 33 C24.5 19 33 13.5 40 13.5 C47 13.5 55.5 19 54.2 33 C52.5 25.5 47.5 22.5 40 22.5 C32.5 22.5 27.5 25.5 25.8 33 Z"/>
  <path class="feat" d="M32.5 30.6 Q35 29.4 37.5 30.6 M42.5 30.6 Q45 29.4 47.5 30.6"/>
  <circle class="eye" cx="35" cy="34.2" r="1.25"/><circle class="eye" cx="45" cy="34.2" r="1.25"/>
  <path class="feat" d="M40 35.5 L38.4 41.6 Q40 42.6 41.6 41.6"/>
  <path class="feat" d="M36.2 46 Q40 48 43.8 46"/>`;

// Üç çeyrek: yüz izleyicinin soluna dönük (sağ 45°)
const THREE_Q = `
  <path class="skin" d="M35 50 L35 63 L48 63 L48 49 Z"/>
  <path class="skin" d="M33 18.5 C40 15.5 51 16.5 54.5 26 C56.5 32 55.5 41 51.5 47 C48.5 51 43 53.2 38 52.8
    C33.5 52.4 30 49.5 28.6 46 C27.8 44 27.9 42.6 28.2 41.6 L25.6 40.4 C24.8 39.9 24.9 39.1 25.4 38.6
    L28.4 33.5 C27.9 29 28.6 22 33 18.5 Z"/>
  <path class="hair" d="M27.4 30.5 C27 18.5 35 13.8 42.5 14 C51 14.3 57 20.5 56 30 C55.6 33 54.8 35 54 36.5
    L53 33 C51.4 27 46.8 23.4 40.4 23 C34 22.6 29.6 25.5 27.4 30.5 Z"/>
  <ellipse class="skin" cx="51.2" cy="37.4" rx="2.8" ry="4.8"/><path class="feat" d="M50.6 35.4 Q52.2 37.2 50.8 39.4"/>
  <path class="feat" d="M30 30.8 Q32 29.8 34 30.6 M38.6 30.4 Q41.2 29.4 43.8 30.6"/>
  <circle class="eye" cx="32.4" cy="34.4" r="1.1"/><circle class="eye" cx="41.4" cy="34.4" r="1.25"/>
  <path class="feat" d="M34.6 35.6 L30 40.6 Q31.6 42 34 41.4"/>
  <path class="feat" d="M31.6 46.2 Q34.6 47.8 38.2 46.4"/>`;

// Profil: yüz izleyicinin soluna (sağ 90°)
const PROFILE = `
  <path class="skin" d="M37 49 L37 63 L50 63 L50.5 47 Z"/>
  <path class="skin" d="M31.5 19.5 C35 15 43.5 13 50 15 C56.5 17.5 59.5 25.5 58.6 34 C57.8 41.5 53.8 46.5 48 49.6
    L44.5 51.6 C40.5 53.2 35 53.4 31.6 51.6 C30 50.6 29.2 49.2 29.4 47.8 L28.6 47.2 C28.1 46.4 28.4 45.6 28.8 45
    L28.2 44.2 C27.7 43.4 28.1 42.4 28.9 41.9 L26.8 41.1 C25.2 40.5 24.6 39.4 25.2 38.4 L28.4 31.6
    C28.6 29.4 28.9 27.2 29.2 25.2 C29.6 23 30.3 21.1 31.5 19.5 Z"/>
  <path class="hair" d="M29.4 25.6 C29.2 16.5 38.5 12 47.5 13 C56 14 61 22 60.4 31 C60.2 34.5 59.4 37.5 58.2 40
    L55.6 35 C54 29 48 24.6 40.6 23.6 C35.6 23 31.6 24 29.4 25.6 Z"/>
  <ellipse class="skin" cx="47" cy="36" rx="3.4" ry="5.2"/><path class="feat" d="M46.2 33.6 Q48.4 35.8 46.4 38.4"/>
  <path class="feat" d="M29.8 30.2 Q32.2 29.4 34.6 30.2"/>
  <path class="feat" d="M30.6 33.6 Q32 32.7 33.4 33.6"/><circle class="eye" cx="32" cy="34" r="0.9"/>
  <path class="feat" d="M28.6 46.2 L31.6 46.4"/>`;

// Alttan: çene kalkık, burun delikleri görünür; kamera aşağıda, yukarı bakıyor
const BASAL = `
  <path class="skin" d="M33.5 51 L33.5 63 L46.5 63 L46.5 51 Z"/>
  <ellipse class="skin" cx="25.8" cy="31" rx="2.4" ry="4.2"/><ellipse class="skin" cx="54.2" cy="31" rx="2.4" ry="4.2"/>
  <ellipse class="skin" cx="40" cy="33" rx="14" ry="17.5"/>
  <path class="hair" d="M26.2 27 C25.6 17 33.5 14.6 40 14.6 C46.5 14.6 54.4 17 53.8 27 C51.8 22.8 47 21 40 21 C33 21 28.2 22.8 26.2 27 Z"/>
  <path class="feat" d="M33 25.4 Q35.2 24.6 37.4 25.4 M42.6 25.4 Q44.8 24.6 47 25.4"/>
  <circle class="eye" cx="35.2" cy="28" r="1.1"/><circle class="eye" cx="44.8" cy="28" r="1.1"/>
  <path class="feat" d="M36.4 37.4 Q40 34.4 43.6 37.4"/>
  <ellipse class="eye" cx="38.4" cy="38.4" rx="1.05" ry="0.65"/><ellipse class="eye" cx="41.6" cy="38.4" rx="1.05" ry="0.65"/>
  <path class="feat" d="M36 43.6 Q40 45.2 44 43.6"/>`;
const BASAL_CAM = `<path class="arrow" d="M64 70 L64 52"/><polygon class="tip" points="64,47 60,54 68,54"/>
  <rect class="cam" x="57" y="70" width="14" height="8" rx="2"/><circle class="lens" cx="64" cy="74" r="2.1"/>`;
const VIDEO_ARROW = `<path class="arrow" d="M14 30 A27 22 0 0 1 66 30"/><polygon class="tip" points="68,24 70,33 61.5,30.5"/>`;

function poseIcon(angle) {
  if (angle === 0) return svg(FRONT);
  const body = Math.abs(angle) >= 80 ? PROFILE : THREE_Q;
  return svg(body, angle < 0);     // sol pozlar: ayna (yüz izleyicinin sağına)
}
const basalIcon = `<svg viewBox="0 0 80 80" class="pose" aria-hidden="true">${SHOULDERS}${BASAL}${BASAL_CAM}</svg>`;
const videoIcon = svg(FRONT + VIDEO_ARROW);

const LEAD = {
  photo: "Ön ve iki çapraz fotoğraftan kişiye özel 3D model. Eşit ışık, nötr ifade, gözlüksüz; yüz kadrajı doldursun.",
  video: "Başın bir yandan öbür yana döndüğü tek bir videodan kişiye özel 3D model; fotoğraf gerekmez.",
};
const MODE_KEY = "upload-mode";
const CHECK_TIMEOUT_MS = 10000;   // sunucu meşgulse (ısınma, iş) kontrol beklenmez: yükleme engellenmez

// Yükleme: "Fotoğraf" ya da "Video" (iki ayrı iş). Fotoğraf seçilince sunucu ön kontrolü (/api/check_photo):
// yüz yoksa ya da fotoğraf açıkça başka alanınsa reddedilir (gönder kapalı); ait göründüğü alan boşsa oraya taşınır.
export class Uploader {
  constructor({ requiredEl, optionalEl, videoEl, modeBtns, modeSections, leadEl, submitBtn, hintEl, errorsEl, onSubmit }) {
    this.files = {};
    this.els = {};
    this.rejected = {};               // id → {msg, suggest}
    this.pending = new Set();         // kontrolü süren alanlar
    this.submitBtn = submitBtn;
    this.hintEl = hintEl;
    this.errorsEl = errorsEl;
    this.modeBtns = [...(modeBtns || [])];
    this.modeSections = [...(modeSections || [])];
    this.leadEl = leadEl;
    for (const s of SLOTS) (s.video ? videoEl : s.required ? requiredEl : optionalEl).appendChild(this.makeSlot(s));
    for (const b of this.modeBtns) b.addEventListener("click", () => this.setMode(b.dataset.mode));
    submitBtn.addEventListener("click", () => this.canSubmit() && onSubmit(this.payload(), this.mode));
    let saved = null;
    try { saved = localStorage.getItem(MODE_KEY); } catch { /* gizli sekme */ }
    this.setMode(saved === "video" ? "video" : "photo");
  }

  setMode(mode) {
    this.mode = mode === "video" ? "video" : "photo";
    try { localStorage.setItem(MODE_KEY, this.mode); } catch { /* gizli sekme */ }
    for (const b of this.modeBtns) b.setAttribute("aria-checked", String(b.dataset.mode === this.mode));
    for (const el of this.modeSections) el.classList.toggle("hidden", el.dataset.upmode !== this.mode);
    if (this.leadEl) this.leadEl.textContent = LEAD[this.mode];
    this.refresh();
  }

  slotsOfMode() { return SLOTS.filter((s) => s.mode === this.mode); }

  payload() {
    const out = {};
    for (const s of this.slotsOfMode()) if (this.files[s.id]) out[s.id] = this.files[s.id];
    return out;
  }

  makeSlot(s) {
    const el = document.createElement("div");
    el.className = "slot" + (s.required ? " required" : "") + (s.video ? " is-video" : "");
    el.dataset.field = s.id;
    el.innerHTML = `
      <div class="slot-head"><span class="slot-title">${s.title}</span>
        <span class="tag">${s.required ? "Zorunlu" : "İsteğe bağlı"}</span></div>
      <div class="drop" tabindex="0" role="button" aria-label="${s.title} dosyası seç">
        <div class="drop-empty">${s.video ? videoIcon : s.basal ? basalIcon : poseIcon(s.angle)}
          <span>Sürükleyip bırakın<br/>ya da tıklayın</span></div>
        <div class="drop-full hidden"><img alt="${s.title} önizleme"/>${s.video ? `<video muted playsinline loop preload="metadata" class="hidden"></video>` : ""}<div class="file-name"></div>
          <button type="button" class="remove" title="Kaldır" aria-label="Kaldır">✕</button></div>
      </div>
      <div class="slot-checks hidden" aria-live="polite"></div>
      <p class="slot-hint">${s.hint}</p>
      <p class="slot-error hidden"></p>
      <input type="file" hidden accept="${s.video ? "video/*,.mov,.mp4" : "image/*,.heic,.heif"}"/>`;
    const drop = el.querySelector(".drop"), input = el.querySelector("input");
    drop.addEventListener("click", (e) => { if (!e.target.closest(".remove")) input.click(); });
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    input.addEventListener("change", () => { if (input.files[0]) this.setFile(s, input.files[0]); input.value = ""; });
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault(); e.stopPropagation(); drop.classList.remove("over");
      if (e.dataTransfer.files[0]) this.setFile(s, e.dataTransfer.files[0]);
    });
    el.querySelector(".remove").addEventListener("click", () => this.clearFile(s.id));
    this.els[s.id] = el;
    return el;
  }

  // Toplu seçim: dosya adından alan tahmini. Eşleşmeyenler elle bırakılır (yanlış alana koymaktansa).
  // Yalnız video seçildiyse Video moduna, yalnız fotoğraf seçildiyse Fotoğraf moduna geçer.
  assignMany(files) {
    const assigned = [], unmatched = [], used = new Set();
    for (const f of files) {
      const id = guessSlot(f.name);
      if (!id || used.has(id)) { unmatched.push(f.name); continue; }
      used.add(id);
      this.setFile(SLOTS.find((s) => s.id === id), f);
      assigned.push(`${SLOT_TITLE[id]} ← ${f.name}`);
    }
    const vid = used.has("video"), photo = [...used].some((id) => id !== "video");
    if (vid && !photo) this.setMode("video");
    else if (photo && !vid) this.setMode("photo");
    return { assigned, unmatched };
  }

  setFile(s, file) {
    const okType = s.video ? VIDEO_RE.test(file.name) || file.type.startsWith("video/")
                           : PHOTO_RE.test(file.name) || file.type.startsWith("image/");
    const limit = s.video ? MAX_VIDEO_MB : MAX_PHOTO_MB;
    if (!okType) return this.setError(s.id, s.video ? "Bu bir video dosyası değil (MP4 ya da MOV yükleyin)." : "Bu bir fotoğraf değil (JPG, PNG ya da HEIC yükleyin).");
    if (file.size > limit * 1024 * 1024) return this.setError(s.id, `Dosya çok büyük (en fazla ${limit} MB).`);
    this.files[s.id] = file;
    delete this.rejected[s.id];
    this.setError(s.id, null);
    const el = this.els[s.id];
    el.querySelector(".drop-empty").classList.add("hidden");
    el.querySelector(".drop-full").classList.remove("hidden");
    const img = el.querySelector("img"), name = el.querySelector(".file-name");
    name.textContent = `${file.name} · ${(file.size / 1048576).toFixed(1).replace(".", ",")} MB`;
    if (img.src) URL.revokeObjectURL(img.src);
    if (s.video) {
      img.classList.add("hidden");
      this.previewVideo(s.id, file);
    } else {
      img.classList.remove("hidden");
      img.onerror = () => img.classList.add("hidden"); // HEIC tarayıcıda açılmayabilir: dosya adı yeter
      img.src = URL.createObjectURL(file);
    }
    el.classList.add("filled");
    if (!s.video) this.runCheck(s.id, file);
    this.refresh();
  }

  // Video: tarayıcı çözebiliyorsa önizleme ve süre (HEVC .mov Windows'ta açılmayabilir: yalnız ad kalır)
  previewVideo(id, file) {
    const el = this.els[id], v = el.querySelector("video"), box = el.querySelector(".slot-checks");
    if (!v) return;
    if (v.src) URL.revokeObjectURL(v.src);
    box.innerHTML = ""; box.classList.add("hidden");
    v.classList.add("hidden");
    v.onloadedmetadata = () => {
      if (this.files[id] !== file) return;
      v.classList.remove("hidden");
      v.play().catch(() => {});
      const d = v.duration;
      if (!Number.isFinite(d)) return;
      const chips = [`<span class="chk ${d >= 3 ? "ok" : "bad"}">${d >= 3 ? "✓" : "⚠"} ${d.toFixed(1).replace(".", ",")} sn</span>`];
      if (d < 3) chips.push(`<span class="chk bad">Çok kısa: baş iki yana dönmeli</span>`);
      if (d > 20) chips.push(`<span class="chk bad">Yalnız ilk 20 sn kullanılır</span>`);
      box.innerHTML = chips.join("");
      box.classList.remove("hidden");
    };
    v.onerror = () => v.classList.add("hidden");
    v.src = URL.createObjectURL(file);
  }

  // Sunucuda ön kontrol: rozetler (✓ / ⚠), pipeline'ın vereceği uyarılar ve red (yüz yok, açı başka alanın).
  async runCheck(id, file) {
    const box = this.els[id].querySelector(".slot-checks");
    this.checkAbort?.[id]?.abort();
    const ctl = new AbortController();
    (this.checkAbort ||= {})[id] = ctl;
    const timer = setTimeout(() => ctl.abort(), CHECK_TIMEOUT_MS);
    this.pending.add(id);
    this.refresh();
    box.innerHTML = `<span class="chk wait">Kontrol ediliyor…</span>`;
    box.classList.remove("hidden");
    const r = await checkPhoto(id, file, ctl.signal);
    clearTimeout(timer);
    if (this.files[id] !== file) return;                 // bu arada değişti / kaldırıldı
    this.pending.delete(id);
    if (!r) { box.classList.add("hidden"); box.innerHTML = ""; this.refresh(); return; }
    if (r.reject && this.relocate(id, file, r)) return;
    const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
    box.innerHTML = r.checks.map((c) => `<span class="chk ${c.ok ? "ok" : "bad"}">${c.ok ? "✓" : "⚠"} ${esc(c.label)}</span>`).join("")
      + (r.warnings.length ? `<ul class="chk-warn">${r.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : "");
    if (r.reject) {
      this.rejected[id] = { msg: r.reject, suggest: r.suggest };
      const where = r.suggest && r.suggest !== id ? ` ${SLOT_TITLE[r.suggest]} alanına koyun.` : " Başka bir fotoğraf seçin.";
      this.setError(id, `Reddedildi: ${r.reject}${where}`);
    }
    this.refresh();
  }

  // Reddedilen fotoğraf başka alana aitse: o alan boşsa oraya taşı; o alandaki fotoğraf da buraya aitse yer değiştir.
  relocate(id, file, r) {
    const to = r.suggest;
    if (!to || to === id || !this.els[to]) return false;
    const toSlot = SLOTS.find((s) => s.id === to), fromSlot = SLOTS.find((s) => s.id === id);
    const other = this.files[to];
    if (!other) {
      this.clearFile(id);
      this.setFile(toSlot, file);
      this.setNote(to, `${SLOT_TITLE[id]} alanından buraya taşındı.`);
      return true;
    }
    if (this.rejected[to]?.suggest === id) {
      this.clearFile(id); this.clearFile(to);
      this.setFile(toSlot, file); this.setFile(fromSlot, other);
      this.setNote(to, `${SLOT_TITLE[id]} ile yer değiştirdi.`);
      this.setNote(id, `${SLOT_TITLE[to]} ile yer değiştirdi.`);
      return true;
    }
    return false;
  }

  setNote(id, msg) {
    const p = this.els[id]?.querySelector(".slot-hint");
    if (p) { p.textContent = msg; p.classList.add("note"); }
  }

  clearFile(id) {
    delete this.files[id];
    delete this.rejected[id];
    this.pending.delete(id);
    this.checkAbort?.[id]?.abort();
    const el = this.els[id];
    el.querySelector(".slot-checks").classList.add("hidden");
    el.querySelector(".slot-checks").innerHTML = "";
    el.querySelector(".drop-empty").classList.remove("hidden");
    el.querySelector(".drop-full").classList.add("hidden");
    const v = el.querySelector("video");
    if (v) { v.pause(); v.removeAttribute("src"); v.load(); v.classList.add("hidden"); }
    const hint = el.querySelector(".slot-hint");
    hint.textContent = SLOTS.find((s) => s.id === id).hint; hint.classList.remove("note");
    el.classList.remove("filled");
    this.setError(id, null);
    this.refresh();
  }

  setError(id, msg) {
    const p = this.els[id]?.querySelector(".slot-error");
    if (!p) return;
    p.textContent = msg || "";
    p.classList.toggle("hidden", !msg);
    this.els[id].classList.toggle("has-error", !!msg);
  }

  showServerErrors(err) {
    if (err.fields) for (const [id, msg] of Object.entries(err.fields)) this.setError(id, msg);
    this.errorsEl.textContent = err.message;
    this.errorsEl.classList.remove("hidden");
  }

  missing() {
    return this.slotsOfMode().filter((s) => s.required && !this.files[s.id]).map((s) => s.title);
  }

  bad() {
    return this.slotsOfMode().filter((s) => this.files[s.id] && this.rejected[s.id]).map((s) => s.title);
  }

  checking() { return this.slotsOfMode().some((s) => this.files[s.id] && this.pending.has(s.id)); }

  canSubmit() { return this.missing().length === 0 && this.bad().length === 0 && !this.checking(); }

  refresh() {
    const m = this.missing(), b = this.bad();
    this.submitBtn.disabled = !this.canSubmit();
    this.hintEl.textContent = b.length ? `Uygun olmayan fotoğraf: ${b.join(", ")}`
      : m.length ? (this.mode === "video" ? "Bir video ekleyin." : `Eksik: ${m.join(", ")}`)
      : this.checking() ? "Fotoğraflar kontrol ediliyor…" : "Hazır.";
    this.errorsEl.classList.add("hidden");
  }
}
