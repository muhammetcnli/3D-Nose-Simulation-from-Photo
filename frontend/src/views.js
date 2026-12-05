// Standart görünümler: docs/ARCHITECTURE.md bölüm 3.7.
// +X kişinin SOLU; "right" görünümleri kamerayı +X tarafına koyar
// (kişi başını kendi sağına çevirmiş gibi görünür; right90.jpg ile aynı taraf).
import * as THREE from "three";

export const VIEW_DISTANCE = 0.45;
const r = (deg) => (deg * Math.PI) / 180;

export const VIEWS = [
  { id: "front", label: "Ön", key: "1", dir: [0, 0, 1] },
  { id: "right45", label: "Sağ 45°", key: "2", dir: [Math.sin(r(45)), 0, Math.cos(r(45))] },
  { id: "left45", label: "Sol 45°", key: "3", dir: [-Math.sin(r(45)), 0, Math.cos(r(45))] },
  { id: "right90", label: "Sağ 90°", key: "4", dir: [1, 0, 0] },
  { id: "left90", label: "Sol 90°", key: "5", dir: [-1, 0, 0] },
  { id: "bottom", label: "Alt", key: "6", dir: [0, -Math.sin(r(55)), Math.cos(r(55))] },
];

export function viewOffset(id, d = VIEW_DISTANCE) {
  const v = VIEWS.find((x) => x.id === id) || VIEWS[0];
  return new THREE.Vector3(...v.dir).multiplyScalar(d);
}

// Hedef etrafında küresel enterpolasyon: düz lerp sağ 90°'den sol 90°'ye geçerken
// kamerayı başın İÇİNDEN geçirirdi.
export class ViewAnimator {
  constructor(camera, controls) {
    this.camera = camera;
    this.controls = controls;
    this.anim = null;
    // Görünüme göre bakış hedefi ve uzaklık. Alt görünüm (bazal) burun ucuna odaklanır:
    // baş merkezine bakarsa burun kadrajın üstüne kayar, çene burun tabanını kapatabilir.
    this.targets = { default: controls.target.clone() };
    this.distances = { bottom: 0.24 };
    this.defaultDistance = VIEW_DISTANCE;   // model yüklenince başın boyuna göre ayarlanır (Viewer.load)
  }

  setTargets(headCenter, noseTip) {
    this.targets = { default: headCenter.clone() };
    if (noseTip) this.targets.bottom = noseTip.clone();
  }

  // opts.target / opts.distance: standart görünüm yönünde ama farklı odak (ör. ölçüm modunda burna yakın)
  goTo(id, ms = 400, d = null, opts = {}) {
    const fromTarget = this.controls.target.clone();
    const toTarget = (opts.target || this.targets[id] || this.targets.default).clone();
    if (opts.distance) d = opts.distance;
    const from = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(fromTarget));
    const to = new THREE.Spherical().setFromVector3(viewOffset(id, d ?? this.distances[id] ?? this.defaultDistance));
    let dTheta = to.theta - from.theta;
    if (dTheta > Math.PI) dTheta -= 2 * Math.PI;
    if (dTheta < -Math.PI) dTheta += 2 * Math.PI;
    this.anim = { from, dTheta, to, fromTarget, toTarget, t0: performance.now(), ms: Math.max(1, ms) };
    if (ms <= 0) this.tick(performance.now() + 1);
  }

  tick(now) {
    if (!this.anim) return false;
    const { from, to, dTheta, fromTarget, toTarget, t0, ms } = this.anim;
    const t = Math.min(1, (now - t0) / ms);
    const e = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; // easeInOutQuad
    this.controls.target.lerpVectors(fromTarget, toTarget, e);
    const s = new THREE.Spherical(
      from.radius + (to.radius - from.radius) * e,
      from.phi + (to.phi - from.phi) * e,
      from.theta + dTheta * e,
    );
    this.camera.position.copy(new THREE.Vector3().setFromSpherical(s).add(this.controls.target));
    this.camera.lookAt(this.controls.target);
    if (t >= 1) this.anim = null;
    return true;
  }
}
