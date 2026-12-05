// F15: ölçüm çizgileri (profil). Etiketler sprite: yan yana / perde viewport'larında doğru yerde kalır
// (HTML/CSS2D etiketleri tek viewport varsayar).
import * as THREE from "three";
import { refGetter } from "./metrics.js";
import { fmtNumber } from "./format.js";

const COLOR = 0x3341c2;

function makeLabel() {
  const canvas = document.createElement("canvas");
  canvas.width = 440; canvas.height = 72;
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true, sizeAttenuation: false });
  const s = new THREE.Sprite(mat);
  s.scale.set(0.138, 0.0226, 1);   // ekran yüksekliğine oranla: profili örtmeyecek kadar küçük
  s.renderOrder = 1001;
  s.userData = { canvas, tex, text: "" };
  return s;
}

function setLabel(sprite, text) {
  if (sprite.userData.text === text) return;
  sprite.userData.text = text;
  const { canvas, tex } = sprite.userData;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = "650 36px \"Schibsted Grotesk Variable\", system-ui, Segoe UI, sans-serif";
  const w = Math.min(canvas.width - 4, ctx.measureText(text).width + 28);
  const x = (canvas.width - w) / 2;
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.strokeStyle = "#3341c2"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.roundRect(x, 6, w, 60, 14); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#2a36a3"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(text, canvas.width / 2, 38);
  tex.needsUpdate = true;
}

export class MeasureOverlay {
  constructor(refVertex) {
    this.refVertex = refVertex;
    this.group = new THREE.Group();
    this.group.renderOrder = 1000;
    const mat = new THREE.LineBasicMaterial({ color: COLOR, depthTest: false, transparent: true });
    this.lineGeom = new THREE.BufferGeometry();
    this.lineGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(7 * 2 * 3), 3));
    this.lines = new THREE.LineSegments(this.lineGeom, mat);
    this.lines.renderOrder = 1000;
    this.lines.frustumCulled = false;
    this.ptGeom = new THREE.BufferGeometry();
    this.ptGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(8 * 3), 3));
    this.points = new THREE.Points(this.ptGeom, new THREE.PointsMaterial({
      color: 0x17212b, size: 7, sizeAttenuation: false, depthTest: false, transparent: true }));
    this.points.renderOrder = 1001;
    this.points.frustumCulled = false;
    this.labels = { nf: makeLabel(), nl: makeLabel(), len: makeLabel(), proj: makeLabel() };
    this.group.add(this.lines, this.points, ...Object.values(this.labels));
    this.ok = ["glabella", "nasion", "pronasale", "subnasale", "columella", "labrale_sup", "alar_crease_l", "alar_crease_r"]
      .every((k) => refVertex?.[k] != null);
    this.group.visible = false;
  }

  update(pos, metrics) {
    if (!this.ok) return;
    const g = refGetter(pos, this.refVertex);
    const gl = g("glabella"), na = g("nasion"), pr = g("pronasale"), sn = g("subnasale");
    const co = g("columella"), ls = g("labrale_sup"), cl = g("alar_crease_l"), cr = g("alar_crease_r");
    const acz = (cl[2] + cr[2]) / 2;
    const proj0 = [pr[0], pr[1], acz];            // uç yüksekliğinde, kanat kökü derinliğinde
    // nasofrontal kolları, nasolabial kolları, uzunluk, çıkıklık (yatay) + kanat kökünden dikey yardımcı
    const segs = [na, gl, na, pr, sn, co, sn, ls, proj0, pr, cl, proj0, na, na];
    const a = this.lineGeom.attributes.position.array;
    segs.forEach((p, i) => { a[i * 3] = p[0]; a[i * 3 + 1] = p[1]; a[i * 3 + 2] = p[2]; });
    this.lineGeom.attributes.position.needsUpdate = true;
    const pts = [gl, na, pr, sn, co, ls, cl, proj0];
    const b = this.ptGeom.attributes.position.array;
    pts.forEach((p, i) => { b[i * 3] = p[0]; b[i * 3 + 1] = p[1]; b[i * 3 + 2] = p[2]; });
    this.ptGeom.attributes.position.needsUpdate = true;

    const L = this.labels, f = (v) => fmtNumber(v, 1);
    // etiketler yüzün önünde (+z), çizgilerin yanında: profili örtmesin
    L.nf.position.set(na[0], na[1] + 0.008, na[2] + 0.03);
    setLabel(L.nf, `Alın–burun ${f(metrics.nasofrontal_deg ?? 0)}°`);
    L.nl.position.set(sn[0], sn[1] - 0.012, sn[2] + 0.03);
    setLabel(L.nl, `Burun–dudak ${f(metrics.nasolabial_deg ?? 0)}°`);
    L.len.position.set((na[0] + pr[0]) / 2, (na[1] + pr[1]) / 2 + 0.006, Math.max(na[2], pr[2]) + 0.024);
    setLabel(L.len, `Uzunluk ${f(metrics.nasal_length_mm ?? 0)} mm`);
    L.proj.position.set(pr[0], pr[1] - 0.009, pr[2] + 0.022);
    setLabel(L.proj, `Çıkıklık ${f(metrics.tip_projection_mm ?? 0)} mm`);
  }
}
