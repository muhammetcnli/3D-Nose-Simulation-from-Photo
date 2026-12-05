import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { ViewAnimator, VIEW_DISTANCE } from "./views.js";

const BG = 0xe9edf1;

export class Viewer {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(BG, 1);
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
    this.controls.addEventListener("start", () => (this.animator.anim = null));

    this.mode = "single"; // single | side | curtain
    this.curtain = 0.5;   // 0–1, perdenin x konumu
    this.editedMesh = null;
    this.baseMesh = null;
    this.onFrame = null;  // her karede çağrılır (etiket güncellemeleri vb.)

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
    this.material = new THREE.MeshBasicMaterial({ map, color: map ? 0xffffff : 0xc8a08a });
    this.shadedMaterial = new THREE.MeshLambertMaterial({ map, color: map ? 0xffffff : 0xc8a08a });
    this.flameIndex = toolsJson?.flame_index || null;

    this.clear();
    this.editedMesh = new THREE.Mesh(geom, this.material);
    const baseGeom = geom.clone();
    this.baseMesh = new THREE.Mesh(baseGeom, this.material);
    this.scene.add(this.editedMesh, this.baseMesh);
    this.basePositions = Float32Array.from(geom.attributes.position.array);
    this._normals(baseGeom);
    this._normals(geom);
    this.setShaded(this.shaded);

    const c = toolsJson?.head_center;
    geom.computeBoundingSphere();
    const center = c ? new THREE.Vector3(c[0], c[1], c[2]) : geom.boundingSphere.center.clone();
    const tip = toolsJson?.refs?.pronasale;
    this.controls.target.copy(center);
    this.animator.setTargets(center, tip ? new THREE.Vector3(tip[0], tip[1], tip[2]) : null);
    this.animator.goTo("front", 0, VIEW_DISTANCE);
    this.controls.update();
    return { vertexCount: n, hasTexture: !!map };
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

  markDirty() {
    const g = this.editedMesh.geometry;
    g.attributes.position.needsUpdate = true;
    g.computeBoundingSphere();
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

  setMode(mode) { this.mode = mode; }
  setCurtain(x) { this.curtain = Math.min(1, Math.max(0, x)); }
  goTo(viewId, ms = 400) { this.animator.goTo(viewId, ms); }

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
  _setAspect(a) {
    const base = 30;
    this.camera.aspect = a;
    this.camera.fov = a >= 1 ? base
      : (2 * Math.atan(Math.tan((base * Math.PI) / 360) / a) * 180) / Math.PI;
    this.camera.updateProjectionMatrix();
  }

  _draw(mesh, x, y, w, h) {
    this.editedMesh.visible = mesh === this.editedMesh;
    this.baseMesh.visible = mesh === this.baseMesh;
    this.renderer.setViewport(x, y, w, h);
    this.renderer.setScissor(x, y, w, h);
    this.renderer.setScissorTest(true);
    this.renderer.clear();
    this.renderer.render(this.scene, this.camera);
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
    if (this.mode === "side") {
      const hw = Math.floor(w / 2);
      this._setAspect(hw / h);
      this._draw(this.baseMesh, 0, 0, hw, h);           // sol: öncesi
      this._draw(this.editedMesh, hw, 0, w - hw, h);    // sağ: sonrası
    } else {
      this._setAspect(w / h);
      if (this.mode === "curtain") {
        const cx = Math.round(w * this.curtain);
        this._draw(this.editedMesh, 0, 0, w, h);        // tam ekran: sonrası
        if (cx > 0) this._draw(this.baseMesh, 0, 0, cx, h); // perdenin solu: öncesi
      } else {
        this._draw(this.editedMesh, 0, 0, w, h);
      }
    }
    r.setScissorTest(false);
    this.onFrame?.();
  }

  // Ekran görüntüsü (pafta vb. için)
  snapshot() {
    return this.renderer.domElement.toDataURL("image/png");
  }
}
