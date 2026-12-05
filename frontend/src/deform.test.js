// node src/deform.test.js — araç matematiğinin birim ölçek testleri (sentetik mesh).
import { prepareTools, applyTools } from "./deform.js";

let fail = 0;
const ok = (cond, msg) => { console.log(`${cond ? "✓" : "✗"} ${msg}`); if (!cond) fail++; };
const near = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

// 4 vertex: (±5 mm, 0, 0), uç (0, 0, 20 mm), arka (0, 0, -50 mm)
const base = Float32Array.from([0.005, 0, 0.1, -0.005, 0, 0.1, 0, 0.01, 0.12, 0, 0, -0.05]);
const tj = {
  tools: [
    { id: "tr", op: "translate", axis: [0, 0, 1], idx: [2], w: [1] },
    { id: "rot", op: "rotate", axis: [-1, 0, 0], pivot: [0, 0, 0.1], idx: [2], w: [1] },
    { id: "sx", op: "scale_x", ref_width_mm: 10, idx: [0, 1], w: [1, 1] },
    { id: "half", op: "translate", axis: [0, 0, 2], idx: [2], w: [0.5] },
  ],
};
const tools = prepareTools(tj);
const pos = new Float32Array(base.length);

applyTools(base, pos, tools, { tr: 3 });
ok(near(pos[8] - base[8], 0.003), "translate: w=1 vertex tam 3 mm ilerler");
ok(near(pos[11], base[11]), "translate: araç dışı vertex sabit");

applyTools(base, pos, tools, { half: 4 });
ok(near(pos[8] - base[8], 0.002), "translate: w=0.5 → yarısı; eksen normalize");

applyTools(base, pos, tools, { sx: -2 });
const width = (pos[0] - pos[3]) * 1000;
ok(near(width, 8, 1e-4), `scale_x: 10 mm genişlik −2 → ${width.toFixed(4)} mm`);
ok(near(pos[0], -pos[3]), "scale_x: simetrik");

applyTools(base, pos, tools, { rot: 10 });
const before = Math.atan2(base[7] - 0, base[8] - 0.1), after = Math.atan2(pos[7], pos[8] - 0.1);
ok(near((after - before) * 180 / Math.PI, 10, 1e-3), "rotate: eksen −X, +10° → uç 10° yukarı");
ok(pos[7] > base[7], "rotate: + değer ucu yukarı kaldırır");

applyTools(base, pos, tools, { tr: 3, sx: -2 });
const p1 = Float32Array.from(pos);
applyTools(base, pos, tools, { sx: -2, tr: 3 });
ok(p1.every((v, i) => v === pos[i]), "sıra bağımsız (toplamsal)");

applyTools(base, pos, tools, {});
ok(pos.every((v, i) => v === base[i]), "değerler 0 → orijinal");

if (fail) { console.error(`${fail} test başarısız`); process.exit(1); }
console.log("Tüm testler geçti.");
