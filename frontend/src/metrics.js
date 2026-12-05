// Canlı klinik ölçümler: docs/ARCHITECTURE.md bölüm 10.1.
// Python referansı: backend/tools.py → compute_metrics() (Eren). Aynı mesh için 0.1 birim içinde aynı olmalı.
// Ölçümler DEFORME EDİLMİŞ konumlardan (tools.json → ref_vertex) hesaplanır.

export const DEFAULT_METRICS = [
  { id: "nasofrontal_deg", label: "Alın–burun açısı", unit: "°", normal: [115, 135] },
  { id: "nasolabial_deg", label: "Burun–dudak açısı", unit: "°", normal: [90, 110] },
  { id: "goode_ratio", label: "Uç çıkıklığı oranı (Goode)", unit: "", normal: [0.55, 0.6] },
  { id: "nasal_length_mm", label: "Burun uzunluğu", unit: "mm", normal: null },
  { id: "tip_projection_mm", label: "Uç çıkıklığı", unit: "mm", normal: null },
  { id: "alar_width_mm", label: "Kanat genişliği", unit: "mm", normal: null },
  { id: "alar_intercanthal_ratio", label: "Kanat / göz arası oranı", unit: "", normal: [0.9, 1.1] },
];

export function metricDefs(toolsJson) {
  return toolsJson?.metrics?.length ? toolsJson.metrics : DEFAULT_METRICS;
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const mean = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

// Profil açıları YZ düzleminde (x yok sayılır).
function angleYZ(at, p, q) {
  const u = [p[1] - at[1], p[2] - at[2]], v = [q[1] - at[1], q[2] - at[2]];
  const c = (u[0] * v[0] + u[1] * v[1]) / (Math.hypot(...u) * Math.hypot(...v) || 1);
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
}

export function refGetter(pos, refVertex) {
  return (name) => {
    const i = refVertex?.[name];
    if (i == null) return null;
    return [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
  };
}

export function computeMetrics(pos, refVertex) {
  const g = refGetter(pos, refVertex);
  const P = {};
  for (const k of ["glabella", "nasion", "pronasale", "subnasale", "columella", "labrale_sup",
    "alar_l", "alar_r", "alar_crease_l", "alar_crease_r", "en_l", "en_r"]) P[k] = g(k);
  const has = (...ks) => ks.every((k) => P[k]);
  const m = {};
  if (has("glabella", "nasion", "pronasale")) m.nasofrontal_deg = angleYZ(P.nasion, P.glabella, P.pronasale);
  if (has("columella", "subnasale", "labrale_sup")) m.nasolabial_deg = angleYZ(P.subnasale, P.columella, P.labrale_sup);
  if (has("pronasale", "nasion")) m.nasal_length_mm = norm(sub(P.pronasale, P.nasion)) * 1000;
  if (has("pronasale", "alar_crease_l", "alar_crease_r")) {
    const ac = mean(P.alar_crease_l, P.alar_crease_r);
    m.tip_projection_mm = (P.pronasale[2] - ac[2]) * 1000;
    if (m.nasal_length_mm) m.goode_ratio = m.tip_projection_mm / m.nasal_length_mm;
  }
  if (has("alar_l", "alar_r")) {
    m.alar_width_mm = norm(sub(P.alar_l, P.alar_r)) * 1000;
    if (has("en_l", "en_r")) m.alar_intercanthal_ratio = m.alar_width_mm / (norm(sub(P.en_l, P.en_r)) * 1000);
  }
  return m;
}

export function inRange(v, normal) {
  if (!normal || v == null) return null;
  return v >= normal[0] && v <= normal[1];
}
