import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { ViewAnimator, VIEW_DISTANCE, viewOffset } from "./views.js";
import { MeasureOverlay } from "./measure.js";

export const HEAT_MAX_MM = 4;
// Boynun alt ucu (mesh'in sınırı) düz bir levha gibi kesiliyordu: alttan bu kadar yukarıya (m) yumuşakça saydamlaşır.
const NECK_FADE_M = 0.055;
// Kadraj: baş (tepe → boynun solan kısmının üstü) görüntü yüksekliğinin bu kadarını kaplar.
const HEAD_FILL = 0.8;
// Yan yana 2×2: alt satırın sabit profil yakın çekimi (burun kökü – burun altı ortası, öne kaydırılmış)
const PROFILE_DIST = 0.34;

// Malzemeye boyun solması ekler (dokunun alfası etkilenmez; yalnız mesh'in alt kenarı).
function addNeckFade(mat, uni) {
  mat.transparent = true;
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.uFadeLo = uni.lo;
    sh.uniforms.uFadeHi = uni.hi;
    sh.vertexShader = "varying float vFadeY;\n" + sh.vertexShader.replace(
      "#include <begin_vertex>", "#include <begin_vertex>\n  vFadeY = position.y;");
    sh.fragmentShader = "uniform float uFadeLo;\nuniform float uFadeHi;\nvarying float vFadeY;\n" + sh.fragmentShader.replace(
      "#include <opaque_fragment>", "#include <opaque_fragment>\n  gl_FragColor.a *= smoothstep(uFadeLo, uFadeHi, vFadeY);");
  };
  mat.customProgramCacheKey = () => "neck-fade";
  return mat;
}

// 0 mm: beyaz (doku olduğu gibi) → sarı → koyu kırmızı (HEAT_MAX_MM ve üstü)
export function heatColor(t, out, o) {
  t = Math.min(1, Math.max(0, t));
  let r, g, b;
  if (t < 0.4) { const k = t / 0.4; r = 1; g = 1 - 0.15 * k; b = 1 - 0.8 * k; }
  else { const k = (t - 0.4) / 0.6; r = 1 - 0.2 * k; g = 0.85 - 0.75 * k; b = 0.2 - 0.12 * k; }
  out[o] = r; out[o + 1] = g; out[o + 2] = b;
}

// Tuval saydam: arkadaki stüdyo fonu (CSS) görünür.

export class Viewer {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.autoClear = false;
    container.prepend(this.renderer.domElement);

    this.scene = new THREE.Scene();
    // "Şekil" modu için ışık: kameraya bağlı yönlü ışık + ortam. "Fotoğraf" modunda etkisiz (MeshBasic).
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.62));
    this.headLight = new THREE.DirectionalLight(0xffffff, 1.35);
    this.shaded = false;
    // birim metre: near küçük olmalı
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.01, 10);
    this.camera.add(this.headLight);
    this.headLight.position.set(0.25, 0.35, 1);
    this.scene.add(this.camera);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 0.15;
    this.controls.maxDistance = 1.5;
    this.controls.enablePan = true;
    this.animator = new ViewAnimator(this.camera, this.controls);
    this.controls.autoRotateSpeed = 1.4;
    this.onTurntableStop = null;
    this.onInteract = null;   // ilk kullanıcı etkileşimi (ipucunu gizlemek için)
    this.controls.addEventListener("start", () => {
      this.onInteract?.();
      this.animator.anim = null;
      if (this.controls.autoRotate) { this.controls.autoRotate = false; this.onTurntableStop?.(); }
    });

    this.mode = "single"; // single | side | curtain
    // Yan yana modun alt satırı: sabit profil kamerası (burun profili her zaman görünsün)
    this.profileCam = new THREE.PerspectiveCamera(30, 1, 0.01, 10);
    this.profileLight = this.headLight.clone();
    this.profileLight.visible = false;
    this.profileCam.add(this.profileLight);
    this.scene.add(this.profileCam);
    this.sideGrid = false;  // 2×2 düzen etkin mi (yükseklik yeterliyse)
    this.curtain = 0.5;   // 0–1, perdenin x konumu
    this.editedMesh = null;
    this.baseMesh = null;
    this.onFrame = null;  // her karede çağrılır (etiket güncellemeleri vb.)

    // Kanıt modu (10.3): fotoğraf arka planı (tam ekran dörtgen) + OpenCV kamerasıyla mesh
    this.bgScene = new THREE.Scene();
    this.bgCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.bgMat = new THREE.MeshBasicMaterial({ depthTest: false, depthWrite: false });
    this.bgScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.bgMat));
    this.proofCam = new THREE.PerspectiveCamera();
    this.proofCam.matrixAutoUpdate = false;
    this.proof = null;

    this._resize = this._resize.bind(this);
    new ResizeObserver(this._resize).observe(container);
    this._resize();
    this.renderer.setAnimationLoop(() => this._loop());
  }

  async load(glbBuffer, toolsJson) {
    const gltf = await new GLTFLoader().parseAsync(glbBuffer, "");
    let src = null;
    gltf.scene.updateMatrixWorld(true);
    gltf.scene.traverse((o) => { if (!src && o.isMesh) src = o; });
    if (!src) throw new Error("GLB içinde mesh bulunamadı.");

    const geom = src.geometry.clone();
    geom.applyMatrix4(src.matrixWorld); // düğüm dönüşümünü göm, mesh kanonik uzayda kalsın
    const n = geom.attributes.position.count;
    if (toolsJson?.vertex_count && toolsJson.vertex_count !== n) {
      throw new Error(`GLB vertex sayısı (${n}) tools.json ile uyuşmuyor (${toolsJson.vertex_count}).`);
    }

    const srcMat = Array.isArray(src.material) ? src.material[0] : src.material;
    const map = srcMat?.map || null;
    if (map) {
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      map.needsUpdate = true;
    }
    // Işık fotoğraflardan dokuya gömülü: aydınlatmasız malzeme fotoğrafa en yakın görünür.
    geom.computeBoundingBox();
    const bb = geom.boundingBox;
    this.fade = { lo: { value: bb.min.y + 0.004 }, hi: { value: bb.min.y + NECK_FADE_M } };
    this.material = addNeckFade(new THREE.MeshBasicMaterial({ map, color: map ? 0xffffff : 0xc8a08a, vertexColors: true }), this.fade);
    // "Şekil": dokusuz kil. Doku açıkken gölge fotoğraftaki ışığa karışıyor, form seçilmiyordu.
    this.shadedMaterial = addNeckFade(new THREE.MeshStandardMaterial({
      color: 0xd2b9a8, roughness: 0.78, metalness: 0, vertexColors: true }), this.fade);
    this.flameIndex = toolsJson?.flame_index || null;

    this.clear();
    this.editedMesh = new THREE.Mesh(geom, this.material);
    const baseGeom = geom.clone();
    this.baseMesh = new THREE.Mesh(baseGeom, this.material);
    this.scene.add(this.editedMesh, this.baseMesh);
    this.basePositions = Float32Array.from(geom.attributes.position.array);
    // vertex rengi: fark haritası kapalıyken beyaz (doku değişmez)
    for (const g of [geom, baseGeom]) {
      g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(n * 3).fill(1), 3));
    }
    // ölçüm çizgileri: düzenlenmiş ve orijinal için ayrı (yan yana / perde)
    for (const o of [this.measureEdited, this.measureBase]) if (o) this.scene.remove(o.group);
    this.measureEdited = new MeasureOverlay(toolsJson?.ref_vertex);
    this.measureBase = new MeasureOverlay(toolsJson?.ref_vertex);
    this.scene.add(this.measureEdited.group, this.measureBase.group);
    this._normals(baseGeom);
    this._normals(geom);
    this.setShaded(this.shaded);

    const c = toolsJson?.head_center;
    geom.computeBoundingSphere();
    const center = c ? new THREE.Vector3(c[0], c[1], c[2]) : geom.boundingSphere.center.clone();
    // Kadraj: tepe ile boynun solan kısmının üstü arası görüntünün HEAD_FILL'ini kaplar; hedef bu aralığın ortası
    // (biraz yukarı: üst düğme şeridinin altında baş ortada dursun).
    const yTop = bb.max.y, yBot = bb.min.y + NECK_FADE_M * 0.6;
    center.y = (yTop + yBot) / 2 + 0.03 * (yTop - yBot);
    const tan = Math.tan((30 * Math.PI) / 360);
    this.animator.defaultDistance = ((yTop - yBot) / 2) / tan / HEAD_FILL + (bb.max.z - center.z) * 0.5;
    const tip = toolsJson?.refs?.pronasale;
    this.refs = toolsJson?.refs || {};
    this.controls.target.copy(center);
    this.animator.setTargets(center, tip ? new THREE.Vector3(tip[0], tip[1], tip[2]) : null);
    this.animator.goTo("front", 0);
    this._placeProfileCam();
    this.controls.update();
    return { vertexCount: n, hasTexture: !!map };
  }

  // Yan yana alt satır: sağ profil, burun kökü – burun altı ortasına (biraz önüne) odaklı
  _placeProfileCam() {
    const r = this.refs || {};
    let t;
    if (r.nasion && r.subnasale) {
      t = new THREE.Vector3(...r.nasion).add(new THREE.Vector3(...r.subnasale)).multiplyScalar(0.5);
      t.z += 0.01; t.y -= 0.022;   // çene de kadrajda
    } else t = this.controls.target.clone();
    this.profileCam.position.copy(t).add(new THREE.Vector3(PROFILE_DIST, 0, 0));
    this.profileCam.lookAt(t);
    this.profileCam.updateMatrixWorld();
  }

  clear() {
    for (const m of [this.editedMesh, this.baseMesh]) {
      if (m) { this.scene.remove(m); m.geometry.dispose(); }
    }
    this.editedMesh = this.baseMesh = null;
  }

  positions() {
    return this.editedMesh.geometry.attributes.position.array;
  }

  setHeatmap(on) {
    this.heat = on;
    this._updateHeat();
  }

  _updateHeat() {
    const g = this.editedMesh?.geometry;
    if (!g) return;
    const col = g.attributes.color.array, pos = g.attributes.position.array, base = this.basePositions;
    if (!this.heat) col.fill(1);
    else {
      for (let v = 0, n = pos.length / 3; v < n; v++) {
        const i = v * 3;
        const d = Math.hypot(pos[i] - base[i], pos[i + 1] - base[i + 1], pos[i + 2] - base[i + 2]) * 1000;
        heatColor(d / HEAT_MAX_MM, col, i);
      }
    }
    g.attributes.color.needsUpdate = true;
  }

  setMeasure(on) { this.showMeasure = on; }

  updateMeasure(metricsEdited, metricsBase) {
    this.measureEdited?.update(this.positions(), metricsEdited);
    this.measureBase?.update(this.basePositions, metricsBase);
  }

  markDirty() {
    const g = this.editedMesh.geometry;
    g.attributes.position.needsUpdate = true;
    g.computeBoundingSphere();
    if (this.heat) this._updateHeat();
    if (this.shaded) this._normals(g);
    else this._normalsStale = true;
  }

  // UV dikişlerinde bölünmüş vertex'ler aynı FLAME vertex'ine ait: normaller ortalanmazsa
  // "Şekil" modunda dikiş çizgileri görünür.
  _normals(g) {
    g.computeVertexNormals();
    const fi = this.flameIndex;
    const n = g.attributes.normal.array;
    if (!fi || fi.length !== g.attributes.position.count) return;
    let maxIdx = 0;
    for (let i = 0; i < fi.length; i++) if (fi[i] > maxIdx) maxIdx = fi[i];
    if (maxIdx === fi.length - 1) return; // bölünme yok (sahte model)
    const acc = new Float32Array((maxIdx + 1) * 3);
    for (let i = 0; i < fi.length; i++) {
      const j = fi[i] * 3, k = i * 3;
      acc[j] += n[k]; acc[j + 1] += n[k + 1]; acc[j + 2] += n[k + 2];
    }
    for (let i = 0; i < fi.length; i++) {
      const j = fi[i] * 3, k = i * 3;
      const l = Math.hypot(acc[j], acc[j + 1], acc[j + 2]) || 1;
      n[k] = acc[j] / l; n[k + 1] = acc[j + 1] / l; n[k + 2] = acc[j + 2] / l;
    }
    g.attributes.normal.needsUpdate = true;
  }

  setShaded(on) {
    this.shaded = on;
    if (!this.editedMesh) return;
    if (on && this._normalsStale) { this._normals(this.editedMesh.geometry); this._normalsStale = false; }
    const m = on ? this.shadedMaterial : this.material;
    this.editedMesh.material = m;
    this.baseMesh.material = m;
  }

  setMode(mode) {
    this.mode = mode;
    this.controls.enabled = mode !== "proof";   // kanıt modunda kamera fotoğrafın kamerasıdır
  }
  setCurtain(x) { this.curtain = Math.min(1, Math.max(0, x)); }
  // Araca göre görünüm uygun mu: fotoğraf modunda değil ve kullanıcı yakınlaştırmamış (varsayılan uzaklığın %85'i)
  wantsToolView() {
    if (this.mode === "proof") return false;
    const d = this.camera.position.distanceTo(this.controls.target);
    return d >= 0.85 * this.animator.defaultDistance;
  }

  goTo(viewId, ms = 400) {
    if (this.controls.autoRotate) { this.controls.autoRotate = false; this.onTurntableStop?.(); }
    this.animator.goTo(viewId, ms);
  }

  // "Sergile": model kendi etrafında yavaşça döner; kullanıcı dokununca durur.
  setTurntable(on) {
    // önce başın tamamı kadrajda (ölçüm yakın çekiminden çıkılır); dönüş, geçiş bitince başlar
    if (on) this.animator.goTo("front", 600, this.animator.defaultDistance * 1.05);
    this.controls.autoRotate = on;
  }

  // Model açılırken tek sahnelenmiş an: 45°'den öne yumuşak dönüş.
  reveal() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    this.animator.goTo("right45", 0);
    requestAnimationFrame(() => this.animator.goTo("front", 1600));
  }

  // Profilde burna yakın odak: ölçüm çizgileri ve etiketleri kadraja sığar.
  focusNose(viewId = "right90", ms = 450) {
    const r = this.refs || {};
    if (!r.nasion || !r.subnasale) return this.goTo(viewId, ms);
    const t = new THREE.Vector3(...r.nasion).add(new THREE.Vector3(...r.subnasale)).multiplyScalar(0.5);
    t.z += 0.008;
    this.animator.goTo(viewId, ms, null, { target: t, distance: 0.27 });
  }

  _resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = w + "px";
    this.renderer.domElement.style.height = h + "px";
    this.size = { w, h };
  }

  // Dar (dikey) viewport'ta yatay görüş alanı FOV 30°'nin altına düşmesin:
  // yan yana modda ve telefonda baş kırpılmaz.
  _setAspect(a, cam = this.camera) {
    const base = 30;
    cam.aspect = a;
    cam.fov = a >= 1 ? base
      : (2 * Math.atan(Math.tan((base * Math.PI) / 360) / a) * 180) / Math.PI;
    cam.updateProjectionMatrix();
  }

  // viewport (x,y,w,h) çizim alanı; scissor verilirse yalnız o dikdörtgen boyanır (perde)
  _draw(mesh, x, y, w, h, cam = this.camera, sc = null) {
    this.editedMesh.visible = mesh === this.editedMesh;
    this.baseMesh.visible = mesh === this.baseMesh;
    if (this.measureEdited) this.measureEdited.group.visible = !!this.showMeasure && mesh === this.editedMesh;
    if (this.measureBase) this.measureBase.group.visible = !!this.showMeasure && mesh === this.baseMesh;
    this.headLight.visible = cam !== this.profileCam;      // kil malzemede ışık çizen kameradan gelsin
    this.profileLight.visible = cam === this.profileCam;
    this.renderer.setViewport(x, y, w, h);
    if (sc) this.renderer.setScissor(sc[0], sc[1], sc[2], sc[3]);
    else this.renderer.setScissor(x, y, w, h);
    this.renderer.setScissorTest(true);
    this.renderer.clear();
    this.renderer.render(this.scene, cam);
  }

  _loop() {
    if (!this.size) return;
    const now = performance.now();
    if (!this.animator.tick(now)) this.controls.update();
    const { w, h } = this.size;
    const r = this.renderer;
    if (!this.editedMesh) {
      r.setScissorTest(false); r.setViewport(0, 0, w, h); r.clear();
      return;
    }
    if (this.mode === "proof" && this.proof) {
      this._drawProof();
      this.onFrame?.();
      return;
    }
    if (this.mode === "side") {
      const hw = Math.floor(w / 2);
      // Yeterince yüksekse 2×2: üst satır serbest görünüm, alt satır sabit profil yakın çekimi
      this.sideGrid = h >= 520 && hw >= 300;
      const top = this.sideGrid ? Math.round(h * this.sideSplit()) : h, bot = h - top;
      this._setAspect(hw / top);
      this._draw(this.baseMesh, 0, bot, hw, top);            // sol: öncesi
      this._draw(this.editedMesh, hw, bot, w - hw, top);     // sağ: sonrası
      if (this.sideGrid) {
        this._setAspect(hw / bot, this.profileCam);
        this._draw(this.baseMesh, 0, 0, hw, bot, this.profileCam);
        this._draw(this.editedMesh, hw, 0, w - hw, bot, this.profileCam);
      }
    } else {
      this.sideGrid = false;
      this._setAspect(w / h);
      if (this.mode === "curtain") {
        // İki taraf aynı kamera ve aynı tam ekran viewport: öncesi yalnız perdenin soluna kırpılır (hizalı)
        const cx = Math.round(w * this.curtain);
        this._draw(this.editedMesh, 0, 0, w, h);
        if (cx > 0) this._draw(this.baseMesh, 0, 0, w, h, this.camera, [0, 0, cx, h]);
      } else {
        this._draw(this.editedMesh, 0, 0, w, h);
      }
    }
    r.setScissorTest(false);
    this.onFrame?.();
  }

  // 2×2 yan yana: üst satırın yükseklik oranı
  sideSplit() { return 0.56; }

  // p: {photoTex, afterTex, K, R, t, width, height, opacity, showAfter} ya da null
  setProof(p) {
    this.proof = p;
    if (!p) return;
    if (this.bgMat.map !== p.photoTex) { this.bgMat.map = p.photoTex; this.bgMat.needsUpdate = true; }
    const { K, R, t, width: w, height: h } = p;
    const fx = K[0][0], fy = K[1][1], cx = K[0][2], cy = K[1][2], n = 0.01, f = 10;
    // OpenCV (x sağ, y aşağı, z ileri) → OpenGL kırpma uzayı
    this.proofCam.projectionMatrix.set(
      (2 * fx) / w, 0, 1 - (2 * cx) / w, 0,
      0, (2 * fy) / h, (2 * cy) / h - 1, 0,
      0, 0, -(f + n) / (f - n), (-2 * f * n) / (f - n),
      0, 0, -1, 0);
    this.proofCam.projectionMatrixInverse.copy(this.proofCam.projectionMatrix).invert();
    // görüş matrisi V = diag(1,−1,−1)·[R|t]; kamera pozu = V⁻¹
    const V = new THREE.Matrix4().set(
      R[0][0], R[0][1], R[0][2], t[0],
      -R[1][0], -R[1][1], -R[1][2], -t[1],
      -R[2][0], -R[2][1], -R[2][2], -t[2],
      0, 0, 0, 1);
    this.proofCam.matrix.copy(V).invert();
    this.proofCam.updateMatrixWorld(true);
    if (!this.proofMat || this.proofMat.map !== this.material.map) {
      this.proofMat = new THREE.MeshBasicMaterial({
        map: this.material.map, vertexColors: true, transparent: true, depthWrite: true });
    }
  }

  // Fotoğrafın en-boy oranında, ortalanmış viewport (siyah bant yok, arka plan rengi kalır)
  proofRect() {
    const { w, h } = this.size, p = this.proof;
    const s = Math.min(w / p.width, h / p.height);
    const vw = Math.round(p.width * s), vh = Math.round(p.height * s);
    return { x: Math.floor((w - vw) / 2), y: Math.floor((h - vh) / 2), w: vw, h: vh };
  }

  _drawProof() {
    const r = this.renderer, p = this.proof, { w, h } = this.size;
    r.setScissorTest(true);
    r.setViewport(0, 0, w, h); r.setScissor(0, 0, w, h); r.clear();
    const R = this.proofRect();
    r.setViewport(R.x, R.y, R.w, R.h); r.setScissor(R.x, R.y, R.w, R.h);
    const after = p.showAfter && p.afterTex;
    this.bgMat.map = after ? p.afterTex : p.photoTex;   // iki doku da dolu: yeniden derleme gerekmez
    r.render(this.bgScene, this.bgCam);
    if (after) { // perdenin solu: orijinal fotoğraf
      const cx = R.x + Math.round(R.w * this.curtain);
      r.setScissor(R.x, R.y, Math.max(0, cx - R.x), R.h);
      this.bgMat.map = p.photoTex;
      r.render(this.bgScene, this.bgCam);
      r.setScissor(R.x, R.y, R.w, R.h);
    }
    if (p.opacity > 0) {
      r.clearDepth();
      const mesh = after ? this.editedMesh : this.baseMesh;
      const keep = mesh.material;
      this.proofMat.opacity = p.opacity;
      mesh.material = this.proofMat;
      this.editedMesh.visible = mesh === this.editedMesh;
      this.baseMesh.visible = mesh === this.baseMesh;
      if (this.measureEdited) this.measureEdited.group.visible = false;
      if (this.measureBase) this.measureBase.group.visible = false;
      r.render(this.scene, this.proofCam);
      mesh.material = keep;
    }
    r.setScissorTest(false);
  }

  // Pafta (F17): her standart görünüm için öncesi ve sonrası ayrı görüntü. Senkron çalışır,
  // animasyon döngüsü araya girmez; kamera ve boyut sonunda geri yüklenir.
  renderTiles(viewIds, w, h) {
    w = Math.round(w); h = Math.round(h);
    const r = this.renderer, cam = this.camera;
    const saved = {
      pos: cam.position.clone(), target: this.controls.target.clone(), ratio: r.getPixelRatio(),
      heat: this.heat, measure: this.showMeasure, anim: this.animator.anim,
    };
    this.animator.anim = null;
    if (saved.heat) this.setHeatmap(false);
    this.showMeasure = false;
    r.setPixelRatio(1);
    r.setSize(w, h, false);
    this._setAspect(w / h);
    // Dar döşemede baş kadraja sığsın: derinlikte başın gerçek ortası (head_center yüzün önünde kalabilir),
    // kamera biraz daha uzakta. Alt görünüm yine burun ucuna bakar.
    const bb = new THREE.Box3().setFromBufferAttribute(this.baseMesh.geometry.attributes.position);
    const hc = this.animator.targets.default;
    const tileTarget = new THREE.Vector3(hc.x, hc.y, (bb.min.z + bb.max.z) / 2);
    const out = {};
    for (const id of viewIds) {
      const target = id === "bottom" ? (this.animator.targets.bottom || tileTarget) : tileTarget;
      const d = id === "bottom" ? (this.animator.distances.bottom ?? VIEW_DISTANCE) : VIEW_DISTANCE * 1.15;
      cam.position.copy(target).add(viewOffset(id, d));
      cam.lookAt(target);
      cam.updateMatrixWorld();
      out[id] = {};
      for (const [key, mesh] of [["before", this.baseMesh], ["after", this.editedMesh]]) {
        this._draw(mesh, 0, 0, w, h);
        const c = document.createElement("canvas");
        c.width = w; c.height = h;
        c.getContext("2d").drawImage(r.domElement, 0, 0, w, h, 0, 0, w, h);
        out[id][key] = c;
      }
    }
    r.setScissorTest(false);
    r.setPixelRatio(saved.ratio);
    cam.position.copy(saved.pos);
    this.controls.target.copy(saved.target);
    cam.lookAt(saved.target);
    this.showMeasure = saved.measure;
    if (saved.heat) this.setHeatmap(true);
    this.animator.anim = saved.anim;
    this._resize();
    return out;
  }

  // Ekran görüntüsü (pafta vb. için)
  snapshot() {
    return this.renderer.domElement.toDataURL("image/png");
  }
}
