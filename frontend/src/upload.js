// F1 + F2 (istemci tarafı): etiketli yükleme alanları, sürükle-bırak, önizleme, anlaşılır uyarılar.
export const SLOTS = [
  { id: "front", title: "Ön", short: "Ön", required: true, angle: 0, hint: "Yüz kameraya dönük, nötr ifade." },
  { id: "right45", title: "Sağ 45°", short: "Sağ 45°", required: true, angle: 45, hint: "Başınızı kendi sağınıza yaklaşık 45° çevirin." },
  { id: "left45", title: "Sol 45°", short: "Sol 45°", required: true, angle: -45, hint: "Başınızı kendi solunuza yaklaşık 45° çevirin." },
  { id: "right90", title: "Sağ 90° (profil)", short: "Sağ 90°", required: false, angle: 90, hint: "Başınızı tamamen sağa çevirin." },
  { id: "left90", title: "Sol 90° (profil)", short: "Sol 90°", required: false, angle: -90, hint: "Başınızı tamamen sola çevirin." },
  { id: "alt", title: "Alttan (burun altı)", short: "Alttan", required: false, basal: true, hint: "Telefonu çenenizin altına indirip yukarı doğru çekin; burun delikleri görünsün." },
  { id: "video", title: "Video (5–10 sn)", short: "Video", required: false, video: true, hint: "Başınızı sağdan sola yavaşça çevirin." },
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

// Üstten bakış: kamera altta. Kişinin sağı izleyicinin solundadır;
// "sağa dön" → burun izleyicinin soluna döner.
function poseIcon(angle) {
  const a = (angle * Math.PI) / 180;
  const dx = -Math.sin(a), dy = Math.cos(a);
  const cx = 32, cy = 26, R = 13;
  const tip = [cx + dx * (R + 7), cy + dy * (R + 7)];
  const px = -dy, py = dx;
  const b1 = [cx + dx * (R - 1) + px * 4, cy + dy * (R - 1) + py * 4];
  const b2 = [cx + dx * (R - 1) - px * 4, cy + dy * (R - 1) - py * 4];
  const ear1 = [cx + px * R, cy + py * R], ear2 = [cx - px * R, cy - py * R];
  return `<svg viewBox="0 0 64 64" class="pose" aria-hidden="true">
    <circle cx="${cx}" cy="${cy}" r="${R}" class="head"/>
    <circle cx="${ear1[0]}" cy="${ear1[1]}" r="2.6" class="head"/>
    <circle cx="${ear2[0]}" cy="${ear2[1]}" r="2.6" class="head"/>
    <polygon points="${tip} ${b1} ${b2}" class="nose"/>
    <rect x="25" y="53" width="14" height="8" rx="2" class="cam"/><circle cx="32" cy="57" r="2.2" class="lens"/>
  </svg>`;
}
// Yandan bakış: kamera çenenin altında, yukarı (burun altına) bakıyor.
const basalIcon = `<svg viewBox="0 0 64 64" class="pose" aria-hidden="true">
  <circle cx="28" cy="24" r="13" class="head"/>
  <polygon points="41,21 48,29 40,30" class="nose"/>
  <path d="M41 49 L45 35" class="arrow"/>
  <g transform="rotate(-25 40 55)"><rect x="33" y="51" width="14" height="8" rx="2" class="cam"/><circle cx="40" cy="55" r="2.2" class="lens"/></g></svg>`;
const videoIcon = `<svg viewBox="0 0 64 64" class="pose" aria-hidden="true">
  <circle cx="32" cy="28" r="13" class="head"/>
  <path d="M12 28 A20 20 0 0 1 52 28" class="arrow"/><polygon points="52,22 56,30 48,30" class="nose"/>
  <rect x="25" y="53" width="14" height="8" rx="2" class="cam"/><circle cx="32" cy="57" r="2.2" class="lens"/></svg>`;

export class Uploader {
  constructor({ requiredEl, optionalEl, submitBtn, hintEl, errorsEl, onSubmit }) {
    this.files = {};
    this.els = {};
    this.submitBtn = submitBtn;
    this.hintEl = hintEl;
    this.errorsEl = errorsEl;
    for (const s of SLOTS) (s.required ? requiredEl : optionalEl).appendChild(this.makeSlot(s));
    submitBtn.addEventListener("click", () => this.canSubmit() && onSubmit({ ...this.files }));
    this.refresh();
  }

  makeSlot(s) {
    const el = document.createElement("div");
    el.className = "slot" + (s.required ? " required" : "");
    el.dataset.field = s.id;
    el.innerHTML = `
      <div class="slot-head"><span class="slot-title">${s.title}</span>
        <span class="tag">${s.required ? "Zorunlu" : "İsteğe bağlı"}</span></div>
      <div class="drop" tabindex="0" role="button" aria-label="${s.title} dosyası seç">
        <div class="drop-empty">${s.video ? videoIcon : s.basal ? basalIcon : poseIcon(s.angle)}
          <span>Sürükleyip bırakın<br/>ya da tıklayın</span></div>
        <div class="drop-full hidden"><img alt="${s.title} önizleme"/><div class="file-name"></div>
          <button type="button" class="remove" title="Kaldır" aria-label="Kaldır">✕</button></div>
      </div>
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
  assignMany(files) {
    const assigned = [], unmatched = [], used = new Set();
    for (const f of files) {
      const id = guessSlot(f.name);
      if (!id || used.has(id)) { unmatched.push(f.name); continue; }
      used.add(id);
      this.setFile(SLOTS.find((s) => s.id === id), f);
      assigned.push(`${SLOT_TITLE[id]} ← ${f.name}`);
    }
    return { assigned, unmatched };
  }

  setFile(s, file) {
    const okType = s.video ? VIDEO_RE.test(file.name) || file.type.startsWith("video/")
                           : PHOTO_RE.test(file.name) || file.type.startsWith("image/");
    const limit = s.video ? MAX_VIDEO_MB : MAX_PHOTO_MB;
    if (!okType) return this.setError(s.id, s.video ? "Bu bir video dosyası değil (MP4 ya da MOV yükleyin)." : "Bu bir fotoğraf değil (JPG, PNG ya da HEIC yükleyin).");
    if (file.size > limit * 1024 * 1024) return this.setError(s.id, `Dosya çok büyük (en fazla ${limit} MB).`);
    this.files[s.id] = file;
    this.setError(s.id, null);
    const el = this.els[s.id];
    el.querySelector(".drop-empty").classList.add("hidden");
    el.querySelector(".drop-full").classList.remove("hidden");
    const img = el.querySelector("img"), name = el.querySelector(".file-name");
    name.textContent = `${file.name} · ${(file.size / 1048576).toFixed(1).replace(".", ",")} MB`;
    if (img.src) URL.revokeObjectURL(img.src);
    if (s.video) { img.classList.add("hidden"); }
    else {
      img.classList.remove("hidden");
      img.onerror = () => img.classList.add("hidden"); // HEIC tarayıcıda açılmayabilir: dosya adı yeter
      img.src = URL.createObjectURL(file);
    }
    el.classList.add("filled");
    this.refresh();
  }

  clearFile(id) {
    delete this.files[id];
    const el = this.els[id];
    el.querySelector(".drop-empty").classList.remove("hidden");
    el.querySelector(".drop-full").classList.add("hidden");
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
    return SLOTS.filter((s) => s.required && !this.files[s.id]).map((s) => s.title);
  }

  canSubmit() { return this.missing().length === 0; }

  refresh() {
    const m = this.missing();
    this.submitBtn.disabled = m.length > 0;
    this.hintEl.textContent = m.length ? `Eksik: ${m.join(", ")}` : "Hazır.";
    this.errorsEl.classList.add("hidden");
  }
}
