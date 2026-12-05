// F17: 6 standart görünümün öncesi / sonrası tek sayfada (PNG indir ya da yazdır → PDF).
import { VIEWS } from "./views.js";
import { fmtNumber, fmtValue, normUnit } from "./format.js";
import { metricDefs } from "./metrics.js";

const TILE_W = 360, TILE_H = 440, SCALE = 1.5;    // döşemeler 1,5x render edilip küçültülür
const M = 60, LABEL_W = 130, W = M * 2 + LABEL_W + TILE_W * 6;

function fmtMetric(v, unit) {
  if (v == null || Number.isNaN(v)) return "—";
  return unit === "" ? fmtNumber(v, 2) : `${fmtNumber(v, 1)}${unit === "°" ? "°" : " " + unit}`;
}

export function buildPafta(viewer, toolsJson, values, metricsBefore, metricsAfter, jobId) {
  const tiles = viewer.renderTiles(VIEWS.map((v) => v.id), TILE_W * SCALE, TILE_H * SCALE);
  const applied = toolsJson.tools.filter((t) => values[t.id]);
  const defs = metricDefs(toolsJson).filter((d) => metricsAfter?.[d.id] != null);
  const rowsH = Math.max(applied.length || 1, defs.length) * 42;
  const gridTop = 200, rowH = TILE_H + 12;
  const bottomTop = gridTop + rowH * 2 + 40;
  const H = bottomTop + 70 + rowsH + 90;

  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
  const font = (w, px) => `${w} ${px}px "Schibsted Grotesk Variable", system-ui, "Segoe UI", sans-serif`;

  ctx.fillStyle = "#17212b"; ctx.font = font(700, 46);
  ctx.fillText("3D Burun Simülasyonu · Öncesi / Sonrası", M, 82);
  ctx.fillStyle = "#66727e"; ctx.font = font(400, 26);
  ctx.fillText(`${new Date().toLocaleString("tr-TR")}  ·  Model: ${jobId || "—"}`, M, 124);

  // sütun başlıkları
  ctx.font = font(600, 28); ctx.fillStyle = "#17212b"; ctx.textAlign = "center";
  VIEWS.forEach((v, i) => ctx.fillText(v.label, M + LABEL_W + TILE_W * i + TILE_W / 2, gridTop - 18));
  ctx.textAlign = "left";

  // satırlar: öncesi / sonrası
  [["Öncesi", "before", "#ffffff", "#5e6975"], ["Sonrası", "after", "#3341c2", "#ffffff"]].forEach(([label, key, bg, fg], r) => {
    const y = gridTop + r * rowH;
    ctx.save();
    ctx.translate(M + 44, y + TILE_H / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = bg; ctx.strokeStyle = key === "before" ? "#c9d0d6" : "#3341c2"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.roundRect(-110, -28, 220, 56, 10); ctx.fill(); ctx.stroke();
    ctx.fillStyle = fg; ctx.font = font(800, 28); ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(label, 0, 2);
    ctx.restore();
    VIEWS.forEach((v, i) => {
      const x = M + LABEL_W + TILE_W * i;
      ctx.fillStyle = "#eef1f3";                       // tuval saydam: döşemeye stüdyo zemini
      ctx.beginPath(); ctx.roundRect(x + 4, y, TILE_W - 8, TILE_H, 14); ctx.fill();
      ctx.drawImage(tiles[v.id][key], x + 4, y, TILE_W - 8, TILE_H);
    });
  });

  // değişiklikler ve ölçümler
  const colW = (W - 2 * M - 60) / 2;
  ctx.fillStyle = "#17212b"; ctx.font = font(700, 30);
  ctx.fillText("Uygulanan değişiklikler", M, bottomTop + 30);
  ctx.fillText("Klinik ölçümler (öncesi → sonrası)", M + colW + 60, bottomTop + 30);
  ctx.font = font(400, 26);
  const y0 = bottomTop + 80;
  if (!applied.length) { ctx.fillStyle = "#66727e"; ctx.fillText("Değişiklik yok.", M, y0); }
  applied.forEach((t, k) => {
    ctx.fillStyle = "#17212b"; ctx.fillText(t.label, M, y0 + k * 42);
    ctx.fillStyle = "#3341c2"; ctx.textAlign = "right";
    ctx.fillText(fmtValue(values[t.id], normUnit(t.unit)), M + colW, y0 + k * 42); ctx.textAlign = "left";
  });
  defs.forEach((d, k) => {
    const x = M + colW + 60, y = y0 + k * 42;
    ctx.fillStyle = "#17212b"; ctx.fillText(d.label, x, y);
    ctx.textAlign = "right";
    ctx.fillStyle = "#66727e";
    ctx.fillText(`${fmtMetric(metricsBefore?.[d.id], d.unit)} → `, x + colW - 150, y);
    ctx.fillStyle = "#3341c2";
    ctx.fillText(fmtMetric(metricsAfter[d.id], d.unit), x + colW, y);
    ctx.textAlign = "left";
  });

  ctx.fillStyle = "#66727e"; ctx.font = font(400, 22);
  ctx.fillText("Bilgilendirme amaçlı simülasyondur; tıbbi tavsiye ya da cerrahi sonuç garantisi değildir. Ölçüm aralıkları kişiye göre değişir.",
    M, H - 40);
  return c;
}

export function downloadPafta(canvas, jobId, name) {
  canvas.toBlob((blob) => {
    const url = URL.createObjectURL(blob);
    const a = Object.assign(document.createElement("a"), { href: url, download: name || `pafta_${jobId}.png` });
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }, "image/png");
}

export function printPafta(canvas) {
  const w = window.open("", "_blank");
  if (!w) { alert("Yazdırma penceresi açılamadı (açılır pencere engellendi)."); return; }
  w.document.write(`<!doctype html><html lang="tr"><head><title>Pafta</title>
    <style>@page{size:A4 landscape;margin:8mm}html,body{margin:0}img{width:100%;display:block}</style></head>
    <body><img src="${canvas.toDataURL("image/png")}" onload="setTimeout(()=>{window.print()},100)"></body></html>`);
  w.document.close();
}
