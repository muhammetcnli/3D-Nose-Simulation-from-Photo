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

export function exportGlb(glbBuffer, jobId) {
  download(`model_${jobId}.glb`, new Blob([glbBuffer], { type: "model/gltf-binary" }));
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

export function exportChanges(toolsJson, values, jobId, extra) {
  const data = buildChanges(toolsJson, values, jobId, extra);
  download(`degisiklikler_${jobId}.json`,
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
}
