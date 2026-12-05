// 10.6 Telefonla canlı yükleme: QR kod (bilgisayarın yerel ağ adresi) + bilgisayar ekranının
// telefondan başlatılan işi otomatik yakalaması (/api/jobs/latest).
import QRCode from "qrcode";

export const isTouchDevice = () => window.matchMedia("(pointer: coarse)").matches;

async function lanUrl() {
  const res = await fetch("/api/lan_url", { cache: "no-store" });
  const { url } = await res.json();
  const u = new URL(url);
  // Geliştirmede sayfa Vite'tan (5173) gelir; telefon da aynı porta gitmeli.
  if (location.port) u.port = location.port;
  return { url: u.toString(), offline: u.hostname === "127.0.0.1" };
}

export async function showPhoneDialog(dialog) {
  const canvas = dialog.querySelector("canvas");
  const urlEl = dialog.querySelector(".qr-url");
  const warnEl = dialog.querySelector(".qr-warn");
  dialog.showModal();
  try {
    const { url, offline } = await lanUrl();
    await QRCode.toCanvas(canvas, url, { width: 280, margin: 1, color: { dark: "#1d2733", light: "#ffffff" } });
    urlEl.textContent = url;
    warnEl.classList.toggle("hidden", !offline);
  } catch {
    urlEl.textContent = "Adres alınamadı. Sunucu çalışıyor mu?";
  }
}

// Bilgisayar ekranı yükleme sayfasındayken yeni işleri dinler.
export class JobWatcher {
  constructor(onNewJob) {
    this.onNewJob = onNewJob;
    this.since = null;
    this.timer = null;
  }
  async start() {
    this.stop();
    try {
      const r = await (await fetch("/api/jobs/latest?since=1e12", { cache: "no-store" })).json();
      this.since = r.server_time;          // bundan önceki işler yok sayılır
    } catch { this.since = Date.now() / 1000; }
    const poll = async () => {
      try {
        const r = await (await fetch(`/api/jobs/latest?since=${this.since}`, { cache: "no-store" })).json();
        if (r.job_id) {
          this.stop();
          const ageS = Math.max(0, r.server_time - r.created_at);
          return this.onNewJob(r.job_id, ageS);
        }
      } catch { /* sunucu geçici yok: sessizce dene */ }
      this.timer = setTimeout(poll, 1000);
    };
    this.timer = setTimeout(poll, 1000);
  }
  stop() {
    clearTimeout(this.timer);
    this.timer = null;
  }
}
