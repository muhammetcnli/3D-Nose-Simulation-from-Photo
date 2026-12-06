// Burun araçlarının matematiği: docs/ARCHITECTURE.md bölüm 4.
// Python referansı (tools.py → apply_tools) ile BİREBİR aynı olmalı.
//   v' = v0 + Σ_k d_k(v0, value_k)   (her araç ORİJİNAL konumlardan, sonuçlar toplanır)
//   translate: w · (value/1000) · axis
//   rotate:    Rot(axis, w·value°)·(v0 − pivot) + pivot − v0
//   scale_x:   (w · value / ref_width_mm) · (v0.x, 0, 0)
//   offset:    (value / vec_scale) · vec / 1000      (vec: vertex başına önceden hesaplanmış alan, mm)

export function prepareTools(toolsJson) {
  return toolsJson.tools.map((t) => {
    const out = { ...t, idx: Int32Array.from(t.idx), w: Float32Array.from(t.w) };
    if (t.vec) out.vec = Float32Array.from(t.vec.flat());
    if (t.axis) {
      const [x, y, z] = t.axis;
      const n = Math.hypot(x, y, z) || 1;
      out.axisN = [x / n, y / n, z / n];
    }
    return out;
  });
}

export function applyTools(base, pos, tools, values) {
  pos.set(base);
  for (const t of tools) {
    const val = values[t.id] || 0;
    if (!val) continue;
    const { idx, w } = t;
    const n = idx.length;
    if (t.op === "translate") {
      const s = val / 1000;
      const [ax, ay, az] = t.axisN;
      for (let k = 0; k < n; k++) {
        const i = idx[k] * 3, f = w[k] * s;
        pos[i] += f * ax; pos[i + 1] += f * ay; pos[i + 2] += f * az;
      }
    } else if (t.op === "rotate") {
      const [ax, ay, az] = t.axisN;
      const [px, py, pz] = t.pivot;
      const rad = (val * Math.PI) / 180;
      for (let k = 0; k < n; k++) {
        const i = idx[k] * 3;
        const a = w[k] * rad, c = Math.cos(a), s = Math.sin(a);
        const vx = base[i] - px, vy = base[i + 1] - py, vz = base[i + 2] - pz;
        const dot = ax * vx + ay * vy + az * vz;
        // Rodrigues: v cos + (a × v) sin + a (a·v)(1 − cos)
        const rx = vx * c + (ay * vz - az * vy) * s + ax * dot * (1 - c);
        const ry = vy * c + (az * vx - ax * vz) * s + ay * dot * (1 - c);
        const rz = vz * c + (ax * vy - ay * vx) * s + az * dot * (1 - c);
        pos[i] += rx - vx; pos[i + 1] += ry - vy; pos[i + 2] += rz - vz;
      }
    } else if (t.op === "scale_x") {
      const k0 = val / t.ref_width_mm;
      for (let k = 0; k < n; k++) {
        const i = idx[k] * 3;
        pos[i] += w[k] * k0 * base[i];
      }
    } else if (t.op === "offset") {
      const s = val / t.vec_scale / 1000, vec = t.vec;
      for (let k = 0; k < n; k++) {
        const i = idx[k] * 3, j = k * 3;
        pos[i] += s * vec[j]; pos[i + 1] += s * vec[j + 1]; pos[i + 2] += s * vec[j + 2];
      }
    }
  }
  return pos;
}

// Vertex başına yer değiştirme (mm) — fark haritası için.
export function displacementMm(base, pos, out) {
  const n = base.length / 3;
  out = out || new Float32Array(n);
  for (let v = 0; v < n; v++) {
    const i = v * 3;
    out[v] = Math.hypot(pos[i] - base[i], pos[i + 1] - base[i + 1], pos[i + 2] - base[i + 2]) * 1000;
  }
  return out;
}
