// F12: düzenlenmemiş model (sunucudan gelen GLB baytları, dokulu) + değişiklik listesi (JSON).
import { normUnit } from "./format.js";

export function download(name, blob) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// Dosya adı: önek verildiyse "kisi1_model.glb", yoksa "model_<iş>.glb". Yalnız harf, rakam, - ve _.
export function fileName(prefix, base, jobId, ext) {
  const p = (prefix || "").trim().toLocaleLowerCase("tr-TR")
    .replace(/ğ/g, "g").replace(/ü/g, "u").replace(/ş/g, "s").replace(/ı/g, "i").replace(/ö/g, "o").replace(/ç/g, "c")
    .replace(/[^a-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
  return p ? `${p}_${base}.${ext}` : `${base}_${jobId}.${ext}`;
}

export function exportGlb(glbBuffer, jobId, prefix) {
  download(fileName(prefix, "model", jobId, "glb"), new Blob([glbBuffer], { type: "model/gltf-binary" }));
}

export function buildChanges(toolsJson, values, jobId, extra = {}) {
  const tools = toolsJson.tools;
  return {
    version: 1,
    created_at: new Date().toISOString(),
    job_id: jobId,
    units: Object.fromEntries(tools.map((t) => [t.id, normUnit(t.unit) === "°" ? "deg" : t.unit])),
    tools: Object.fromEntries(tools.map((t) => [t.id, values[t.id] || 0])),
    applied: tools
      .filter((t) => values[t.id])
      .map((t) => ({ id: t.id, label: t.label, value: values[t.id], unit: normUnit(t.unit) })),
    metrics_before: extra.metricsBefore ?? null,
    metrics_after: extra.metricsAfter ?? null,
  };
}

export function exportChanges(toolsJson, values, jobId, extra, prefix) {
  const data = buildChanges(toolsJson, values, jobId, extra);
  download(fileName(prefix, "degisiklikler", jobId, "json"),
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
}
