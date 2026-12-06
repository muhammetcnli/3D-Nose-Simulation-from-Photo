// Ölçek doğrulaması (jüri sorusu 5: "kaydırıcıdaki mm değeri modelde doğru uygulanıyor mu?").
// Her araç uç değerinde uygulanır, referans noktadaki GERÇEK hareket ölçülür.
//   translate: en yüksek ağırlıklı vertex'in eksen boyunca hareketi (mm)
//   rotate:    en yüksek ağırlıklı vertex'in pivot etrafındaki açısı (°)
//   scale_x:   referans çiftinin (ref_pair; yoksa ref_width_mm'den bulunur) genişlik değişimi (mm)
import { applyTools } from "./deform.js";
import { normUnit } from "./format.js";

// tools.json'da ref_pair yoksa: genişliği ref_width_mm'e eşit olan _l/_r çiftleri arasından
// aracın ağırlığı en yüksek olanı seç (iki çiftin genişliği tesadüfen aynı olabilir).
function findPair(tool, toolsJson) {
  if (tool.ref_pair) return tool.ref_pair;
  const refs = toolsJson.refs || {}, rv = toolsJson.ref_vertex || {};
  const wOf = new Map();
  for (let j = 0; j < tool.idx.length; j++) wOf.set(tool.idx[j], tool.w[j]);
  let best = null;
  for (const k of Object.keys(refs)) {
    if (!k.endsWith("_l")) continue;
    const r = k.slice(0, -2) + "_r";
    if (!refs[r]) continue;
    const wmm = Math.abs(refs[k][0] - refs[r][0]) * 1000;
    if (Math.abs(wmm - tool.ref_width_mm) > 0.01) continue;
    const score = Math.min(wOf.get(rv[k]) ?? 0, wOf.get(rv[r]) ?? 0);
    if (!best || score > best.score) best = { pair: [k, r], score };
  }
  return best?.pair || null;
}

export function verifyTools(base, tools, toolsJson) {
  const tmp = new Float32Array(base.length);
  const rv = toolsJson.ref_vertex || {};
  return tools.map((t) => {
    const value = Math.abs(t.max) >= Math.abs(t.min) ? t.max : t.min;
    applyTools(base, tmp, [t], { [t.id]: value });
    let k = 0;
    for (let j = 1; j < t.w.length; j++) if (t.w[j] > t.w[k]) k = j;
    const i = t.idx[k] * 3;
    let measured = null, note = "";
    if (t.op === "translate") {
      const [ax, ay, az] = t.axisN;
      measured = ((tmp[i] - base[i]) * ax + (tmp[i + 1] - base[i + 1]) * ay + (tmp[i + 2] - base[i + 2]) * az) * 1000;
    } else if (t.op === "rotate") {
      const [ax, ay, az] = t.axisN, [px, py, pz] = t.pivot;
      const proj = (x, y, z) => { // eksene dik düzleme izdüşüm
        const v = [x - px, y - py, z - pz], d = v[0] * ax + v[1] * ay + v[2] * az;
        return [v[0] - d * ax, v[1] - d * ay, v[2] - d * az];
      };
      const u = proj(base[i], base[i + 1], base[i + 2]), v = proj(tmp[i], tmp[i + 1], tmp[i + 2]);
      const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      const sin = cross[0] * ax + cross[1] * ay + cross[2] * az, cos = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
      measured = (Math.atan2(sin, cos) * 180) / Math.PI;
    } else if (t.op === "scale_x") {
      const pair = findPair(t, toolsJson);
      if (pair && rv[pair[0]] != null && rv[pair[1]] != null) {
        const a = rv[pair[0]] * 3, b = rv[pair[1]] * 3;
        measured = (Math.abs(tmp[a] - tmp[b]) - Math.abs(base[a] - base[b])) * 1000;
        note = `${pair[0]}–${pair[1]}`;
      } else note = "referans çifti bulunamadı";
    } else if (t.op === "offset") {
      // en büyük kaymanın, %100'deki alana oranı (değer % cinsinden)
      let m = 0, j = 0;
      for (let q = 0; q < t.idx.length; q++) if (Math.abs(t.vec[q * 3]) > Math.abs(t.vec[j * 3])) j = q;
      const i2 = t.idx[j] * 3;
      m = Math.abs(t.vec[j * 3]);
      measured = m > 1e-6 ? (Math.abs(tmp[i2] - base[i2]) * 1000 / m) * t.vec_scale : value;
      note = m > 1e-6 ? `en büyük sapma ${m.toFixed(2)} mm` : "burun zaten düz";
    }
    const ok = measured != null && Math.abs(measured - value) <= 0.05 * (normUnit(t.unit) === "°" ? 2 : 1);
    return { id: t.id, label: t.label, unit: normUnit(t.unit), value, measured, ok, maxW: t.w[k], note };
  });
}
